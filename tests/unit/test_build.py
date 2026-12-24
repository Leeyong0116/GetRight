"""Tests for src/indexing/build.py, with a fake embedder and an in-memory store.

The real model and database are exercised by the smoke checks
(src/indexing/smoke.py), not here.
"""
import json

from src.indexing import build


class FakeEmbedder:
    def __init__(self):
        self.calls = 0
        self.closed = False
        self.batches = []

    def encode(self, texts):
        self.calls += 1
        self.batches.append(list(texts))
        return [[float(len(t)), 1.0] for t in texts], [{"7": 0.5} for _ in texts]

    def close(self):
        self.closed = True


class FakeStore:
    def __init__(self):
        self.rows = {}

    def ensure_schema(self):
        pass

    def upsert(self, rows):
        self.rows.update({r["chunk_id"]: r for r in rows})

    def delete_other_versions(self, version):
        stale = [k for k, r in self.rows.items() if r["index_version"] != version]
        for k in stale:
            del self.rows[k]
        return len(stale)

    def count(self, version):
        return sum(r["index_version"] == version for r in self.rows.values())

    def stored_vectors(self, chunk_ids):
        return {c: (self.rows[c]["content"], self.rows[c]["embedding"], self.rows[c]["sparse"])
                for c in chunk_ids if c in self.rows}


def _chunks(n=3):
    return [
        {"chunk_id": f"EA_s{i}", "doc_id": "ea", "statute": "EA", "jurisdiction": "Peninsular Malaysia and Labuan",
         "section": str(i), "chunk_type": "provision", "status": "in_force", "citation": f"EA, s. {i}",
         "section_title": None, "content": f"provision number {i} about annual leave"}
        for i in range(n)
    ]


def _write(tmp_path, chunks):
    path = tmp_path / "chunks.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in chunks), encoding="utf-8")
    return path


def test_index_version_changes_with_the_chunks(tmp_path):
    a = build.index_version(_write(tmp_path, _chunks(3)))
    b = build.index_version(_write(tmp_path, _chunks(4)))
    assert a != b and len(a) == 12


def test_a_build_fills_the_store_bm25_and_manifest(tmp_path):
    path = _write(tmp_path, _chunks())
    store, embedder = FakeStore(), FakeEmbedder()
    manifest = build.build_index(path, embedder, store, tmp_path / "bm25", tmp_path / "manifest.json", model="fake")
    assert store.count(manifest["index_version"]) == 3
    assert (tmp_path / "bm25" / "chunks.json").exists()
    assert json.loads((tmp_path / "manifest.json").read_text())["chunks"] == 3
    assert embedder.closed, "the model must release the GPU before anything else loads"


def test_only_content_is_embedded(tmp_path):
    seen = []

    class Recorder(FakeEmbedder):
        def encode(self, texts):
            seen.extend(texts)
            return super().encode(texts)

    build.build_index(_write(tmp_path, _chunks(1)), Recorder(), FakeStore(), tmp_path / "bm25",
                      tmp_path / "m.json", model="fake")
    assert seen == ["provision number 0 about annual leave"]


def test_an_unchanged_build_is_skipped(tmp_path):
    path = _write(tmp_path, _chunks())
    store = FakeStore()
    build.build_index(path, FakeEmbedder(), store, tmp_path / "bm25", tmp_path / "m.json", model="fake")
    second = FakeEmbedder()
    manifest = build.build_index(path, second, store, tmp_path / "bm25", tmp_path / "m.json", model="fake")
    assert manifest["skipped"] is True and second.calls == 0


def test_a_new_corpus_replaces_the_old_rows(tmp_path):
    store = FakeStore()
    build.build_index(_write(tmp_path, _chunks(3)), FakeEmbedder(), store, tmp_path / "bm25", tmp_path / "m.json",
                      model="fake")
    manifest = build.build_index(_write(tmp_path, _chunks(2)), FakeEmbedder(), store, tmp_path / "bm25",
                                 tmp_path / "m.json", model="fake")
    assert len(store.rows) == 2 and manifest["removed_stale_rows"] == 1


# A2: award chunks beside the statutes (plan docs/plans/2026-11-13-a2-a3-award-index-and-lane.md).

def _awards(n=2):
    return [
        {"chunk_id": f"ICA_p{i}", "doc_id": "ICA_1", "doc_type": "award", "statute": "Award", "jurisdiction": "Malaysia",
         "section": None, "chunk_type": "award_paragraph", "status": "in_force", "citation": f"Award No. 1, para {i}",
         "section_title": None, "content": f"the court finds the dismissal in paragraph {i} without just cause"}
        for i in range(n)
    ]


def _write_awards(tmp_path, awards):
    path = tmp_path / "award_chunks.jsonl"
    path.write_text("".join(json.dumps(c) + "\n" for c in awards), encoding="utf-8")
    return path


def _build(tmp_path, chunks_path, embedder, store, awards_path=None, **kwargs):
    return build.build_index(chunks_path, embedder, store, tmp_path / "bm25", tmp_path / "m.json", model="fake",
                             award_chunks_path=awards_path, award_bm25_dir=tmp_path / "bm25_awards", **kwargs)


def test_index_version_without_awards_is_the_old_hash(tmp_path):
    path = _write(tmp_path, _chunks())
    assert build.index_version(path, None) == build.index_version(path)


def test_index_version_changes_with_the_award_file(tmp_path):
    path = _write(tmp_path, _chunks())
    a = build.index_version(path, _write_awards(tmp_path, _awards(2)))
    b = build.index_version(path, _write_awards(tmp_path, _awards(3)))
    assert len({a, b, build.index_version(path)}) == 3


def test_awards_are_embedded_in_their_own_call_after_the_statutes(tmp_path):
    embedder = FakeEmbedder()
    manifest = _build(tmp_path, _write(tmp_path, _chunks(3)), embedder, FakeStore(), _write_awards(tmp_path, _awards(2)))
    assert [len(b) for b in embedder.batches] == [3, 2]
    assert manifest["chunks"] == 5 and manifest["statute_chunks"] == 3 and manifest["award_chunks"] == 2


def test_unchanged_statute_vectors_are_reused_and_only_awards_embedded(tmp_path):
    store, chunks_path = FakeStore(), _write(tmp_path, _chunks(3))
    _build(tmp_path, chunks_path, FakeEmbedder(), store)
    before = {c: (r["embedding"], r["sparse"]) for c, r in store.rows.items()}
    second = FakeEmbedder()
    manifest = _build(tmp_path, chunks_path, second, store, _write_awards(tmp_path, _awards(2)))
    assert second.batches == [[a["content"] for a in _awards(2)]]
    assert {c: (store.rows[c]["embedding"], store.rows[c]["sparse"]) for c in before} == before
    assert manifest["reused_vectors"] == 3 and manifest["embedded_vectors"] == 2
    assert {r["index_version"] for r in store.rows.values()} == {manifest["index_version"]}


def test_a_statute_chunk_whose_content_changed_is_re_embedded(tmp_path):
    store = FakeStore()
    _build(tmp_path, _write(tmp_path, _chunks(3)), FakeEmbedder(), store)
    changed = _chunks(3)
    changed[1]["content"] = "a corrected provision text"
    second = FakeEmbedder()
    manifest = _build(tmp_path, _write(tmp_path, changed), second, store)
    assert second.batches == [["a corrected provision text"]] and manifest["reused_vectors"] == 2


def test_reembed_embeds_everything(tmp_path):
    store, chunks_path, awards_path = FakeStore(), _write(tmp_path, _chunks(3)), _write_awards(tmp_path, _awards(2))
    _build(tmp_path, chunks_path, FakeEmbedder(), store, awards_path)
    second = FakeEmbedder()
    manifest = _build(tmp_path, chunks_path, second, store, awards_path, force=True, reembed=True)
    assert [len(b) for b in second.batches] == [3, 2] and manifest["reused_vectors"] == 0


def test_no_reuse_when_the_embedding_model_changed(tmp_path):
    store, chunks_path = FakeStore(), _write(tmp_path, _chunks(3))
    _build(tmp_path, chunks_path, FakeEmbedder(), store)
    second = FakeEmbedder()
    build.build_index(chunks_path, second, store, tmp_path / "bm25", tmp_path / "m.json", model="other",
                      force=True)
    assert [len(b) for b in second.batches] == [3]


def test_statute_bm25_is_the_same_with_or_without_awards(tmp_path):
    """A shared BM25 would change word statistics for every statute query (plan P1)."""
    from src.indexing.bm25 import Bm25Index

    chunks_path = _write(tmp_path, _chunks(3))
    _build(tmp_path, chunks_path, FakeEmbedder(), FakeStore())
    alone = Bm25Index.load(tmp_path / "bm25")
    queries = ["annual leave", "provision number 2", "dismissal just cause"]
    expected = [alone.search(q, k=5) for q in queries]
    _build(tmp_path, chunks_path, FakeEmbedder(), FakeStore(), _write_awards(tmp_path, _awards(2)))
    assert [Bm25Index.load(tmp_path / "bm25").search(q, k=5) for q in queries] == expected
    award_hits = Bm25Index.load(tmp_path / "bm25_awards").search("dismissal just cause", k=5)
    assert {c for c, _ in award_hits} == {"ICA_p0", "ICA_p1"}


def test_an_unchanged_build_with_awards_is_skipped(tmp_path):
    store, chunks_path, awards_path = FakeStore(), _write(tmp_path, _chunks(3)), _write_awards(tmp_path, _awards(2))
    _build(tmp_path, chunks_path, FakeEmbedder(), store, awards_path)
    second = FakeEmbedder()
    assert _build(tmp_path, chunks_path, second, store, awards_path)["skipped"] is True and second.calls == 0
