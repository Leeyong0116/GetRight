"""Tests for src/indexing/store.py.

Row mapping is tested without a database. The database tests (marker `db`)
need `docker compose up -d` and are skipped when PostgreSQL is not running.
"""
import pytest

from src.indexing import store

CHUNK = {
    "chunk_id": "EA1955_s59_1", "doc_id": "employment_act_1955", "statute": "Employment Act 1955",
    "jurisdiction": "Peninsular Malaysia and Labuan", "section": "59", "chunk_type": "provision",
    "status": "in_force", "citation": "Employment Act 1955, s. 59(1)",
    "content": "Every employee shall be allowed in each week a rest day", "source_page": 53,
}


AWARD = {
    "chunk_id": "ICA2025_1806_p17", "doc_id": "ICA2025_1806", "doc_type": "award", "chunk_type": "award_paragraph",
    "statute": "Industrial Court Award No. 1806 of 2025", "citation": "Award No. 1806 of 2025, para 17",
    "section": None, "jurisdiction": "Malaysia", "status": "in_force", "content": "The dismissal was without just cause.",
    "statutes_applied": ["Industrial Relations Act 1967"],
}


class TestChunkRow:
    def test_filter_columns_and_full_metadata(self):
        row = store.chunk_row(CHUNK, [0.1] * 4, {"12": 0.3}, "v1")
        assert row["chunk_id"] == "EA1955_s59_1"
        assert row["jurisdiction"] == "Peninsular Malaysia and Labuan"
        assert row["content"] == CHUNK["content"]
        assert row["metadata"]["source_page"] == 53
        assert row["index_version"] == "v1"

    def test_embedding_is_a_plain_list_of_floats(self):
        row = store.chunk_row(CHUNK, (0.5, 0.25), {}, "v1")
        assert row["embedding"] == [0.5, 0.25]

    def test_statute_chunks_get_doc_type_statute(self):
        # Statute chunks carry no doc_type field; the registry's principal / subsidiary stays there.
        assert store.chunk_row(CHUNK, [0.1], {}, "v1")["doc_type"] == "statute"
        assert store.chunk_row(dict(CHUNK, doc_type="subsidiary"), [0.1], {}, "v1")["doc_type"] == "statute"

    def test_award_chunks_get_doc_type_award(self):
        assert store.chunk_row(AWARD, [0.1], {}, "v1")["doc_type"] == "award"


@pytest.fixture
def db():
    import yaml

    config = yaml.safe_load(open("config/config.yaml", encoding="utf-8"))
    try:
        conn = store.connect(config)
    except Exception as error:  # noqa: BLE001 - any connection failure means "skip"
        pytest.skip(f"PostgreSQL not available: {error}")
    chunk_store = store.ChunkStore(conn, dim=4, table="chunks_test")
    chunk_store.ensure_schema()
    yield chunk_store
    conn.execute("DROP TABLE IF EXISTS chunks_test")
    conn.commit()
    conn.close()


def _rows(version):
    sabah = dict(CHUNK, chunk_id="SBH67_s104B_1", jurisdiction="Sabah", doc_id="labour_ordinance_sabah")
    ira = dict(CHUNK, chunk_id="IRA1967_s5_1", jurisdiction="Malaysia", doc_id="industrial_relations_act_1967")
    return [
        store.chunk_row(dict(CHUNK, parse_rule="subsection"), [1, 0, 0, 0], {}, version),
        store.chunk_row(dict(sabah, parse_rule="placeholder"), [0.9, 0.1, 0, 0], {}, version),
        store.chunk_row(dict(ira, parse_rule="subsection"), [0, 1, 0, 0], {}, version),
    ]


@pytest.mark.db
class TestChunkStore:
    def test_upsert_and_count(self, db):
        db.upsert(_rows("v1"))
        assert db.count("v1") == 3

    def test_upsert_is_idempotent(self, db):
        db.upsert(_rows("v1"))
        db.upsert(_rows("v1"))
        assert db.count("v1") == 3

    def test_dense_search_orders_by_similarity(self, db):
        db.upsert(_rows("v1"))
        hits = db.dense_search([1, 0, 0, 0], k=3, index_version="v1")
        assert [h[0] for h in hits] == ["EA1955_s59_1", "SBH67_s104B_1", "IRA1967_s5_1"]
        assert hits[0][1] == pytest.approx(1.0)

    def test_jurisdiction_filter_is_applied_in_sql(self, db):
        db.upsert(_rows("v1"))
        hits = db.dense_search([1, 0, 0, 0], k=3, jurisdictions=["Sabah", "Malaysia"], index_version="v1")
        assert [h[0] for h in hits] == ["SBH67_s104B_1", "IRA1967_s5_1"]

    def test_stale_versions_are_removed(self, db):
        db.upsert(_rows("v1"))
        db.upsert([dict(r, index_version="v2") for r in _rows("v2")[:1]])
        removed = db.delete_other_versions("v2")
        assert removed == 2 and db.count("v2") == 1

    def test_placeholders_can_be_excluded_in_sql(self, db):
        db.upsert(_rows("v1"))
        hits = db.dense_search([1, 0, 0, 0], k=3, index_version="v1", exclude_parse_rules=["placeholder"])
        assert [h[0] for h in hits] == ["EA1955_s59_1", "IRA1967_s5_1"]

    def test_similarities_for_named_chunks(self, db):
        db.upsert(_rows("v1"))
        sims = db.similarities([1, 0, 0, 0], ["IRA1967_s5_1", "EA1955_s59_1", "missing"], index_version="v1")
        assert sims == {"EA1955_s59_1": pytest.approx(1.0), "IRA1967_s5_1": pytest.approx(0.0)}

    def test_a_default_search_never_returns_awards(self, db):
        # An award has the IRA's jurisdiction ("Malaysia"), so only doc_type keeps it out of the statute lane.
        db.upsert(_rows("v1") + _award_rows("v1"))
        hits = db.dense_search([0, 0, 1, 0], k=10, index_version="v1")
        assert {h[0] for h in hits} == {"EA1955_s59_1", "SBH67_s104B_1", "IRA1967_s5_1"}

    def test_an_award_search_returns_only_awards(self, db):
        db.upsert(_rows("v1") + _award_rows("v1"))
        hits = db.dense_search([1, 0, 0, 0], k=10, index_version="v1", doc_type="award")
        assert [h[0] for h in hits] == ["ICA2025_1806_p17", "ICA2025_1942_p3"]

    def test_award_documents_are_filtered_in_sql(self, db):
        db.upsert(_rows("v1") + _award_rows("v1"))
        hits = db.dense_search([1, 0, 0, 0], k=10, index_version="v1", doc_type="award", doc_ids=["ICA2025_1942"])
        assert [h[0] for h in hits] == ["ICA2025_1942_p3"]

    def test_stored_vectors_for_reuse(self, db):
        db.upsert(_rows("v1"))
        stored = db.stored_vectors(["EA1955_s59_1", "missing"])
        assert set(stored) == {"EA1955_s59_1"}
        content, embedding, sparse = stored["EA1955_s59_1"]
        assert content == CHUNK["content"] and embedding == pytest.approx([1, 0, 0, 0]) and sparse == {}

    def test_a_table_from_before_doc_type_gets_the_column(self, db):
        db.conn.execute("DROP TABLE chunks_test")
        db.conn.execute("CREATE TABLE chunks_test (chunk_id text PRIMARY KEY, doc_id text NOT NULL, "
                        "jurisdiction text NOT NULL, statute text NOT NULL, section text, chunk_type text NOT NULL, "
                        "status text NOT NULL, citation text NOT NULL, content text NOT NULL, metadata jsonb NOT NULL, "
                        "embedding vector(4) NOT NULL, sparse jsonb, index_version text NOT NULL)")
        db.conn.commit()
        db.ensure_schema()
        db.upsert(_rows("v1"))
        assert len(db.dense_search([1, 0, 0, 0], k=10, index_version="v1")) == 3


def _award_rows(version):
    other = dict(AWARD, chunk_id="ICA2025_1942_p3", doc_id="ICA2025_1942")
    return [store.chunk_row(AWARD, [1, 0, 0, 0], {}, version), store.chunk_row(other, [0.8, 0.2, 0, 0], {}, version)]
