"""Tests for src/retrieval/pipeline.py, with fake components (no GPU, no database)."""
import pytest

from src.retrieval.language import LanguageCheck
from src.retrieval.pipeline import Retriever

EA, SBH, SWK, MY = "Peninsular Malaysia and Labuan", "Sabah", "Sarawak", "Malaysia"


def _c(chunk_id, jurisdiction, section="1", parse_rule="subsection", amended_by=None, chunk_type="provision"):
    return chunk_id, {
        "chunk_id": chunk_id, "doc_id": chunk_id.split("_")[0], "citation": f"{chunk_id} citation",
        "statute": chunk_id.split("_")[0], "section": section, "chunk_type": chunk_type,
        "jurisdiction": jurisdiction, "status": "in_force", "content": f"{chunk_id} text",
        "parse_rule": parse_rule, "amended_by": amended_by, "amends": None,
    }


CHUNKS = dict([
    _c("EA_s60E_1", EA, "60E"),
    _c("EA_s37_2", EA, "37"),
    _c("EA_s92", EA, "92", parse_rule="placeholder"),
    _c("SBH_s83_1", SBH, "83"),
    _c("SWK_s84_1", SWK, "84", amended_by=["A1754_s24"]),
    _c("A1754_s24", SWK, "24", chunk_type="amendment"),
    _c("IRA_s5_1", MY, "5"),
])

def _a(chunk_id, statutes_applied):
    """An award paragraph; the doc id is the part before "_p"."""
    return chunk_id, {
        "chunk_id": chunk_id, "doc_id": chunk_id.split("_p")[0], "doc_type": "award", "chunk_type": "award_paragraph",
        "citation": f"{chunk_id} citation", "statute": f"Award {chunk_id}", "section": None,
        "jurisdiction": MY, "status": "in_force", "content": f"{chunk_id} text", "statutes_applied": statutes_applied,
        "case_name": f"{chunk_id} case", "award_number": "1 of 2025", "paragraph": 1,
    }


# Statute names in CHUNKS are the chunk id prefix ("EA", "IRA", ...).
AWARDS = dict([
    _a("ICA1_p1", ["IRA"]),         # applies only the IRA: every region
    _a("ICA1_p2", ["IRA"]),
    _a("ICA2_p1", ["IRA", "EA"]),   # applies the EA: not for Sabah or Sarawak
    _a("ICA3_p1", ["IRA"]),
])

CONFIG = {
    "corpus": {"documents": [
        {"short_name": "Employment Act 1955", "act_number": "Act 265", "jurisdiction_label": EA},
        {"short_name": "Industrial Relations Act 1967", "act_number": "Act 177", "jurisdiction_label": MY},
    ]},
    "retrieval": {
        "regions": {"peninsular": [EA, MY], "sabah": [SBH, MY], "sarawak": [SWK, MY]},
        "top_k_dense": 20, "top_k_sparse": 20, "rerank_pool": 20, "top_k_final": 2, "max_chunks": 12,
        "reverse_amendment_cap": 3, "exclude_placeholders_from_dense": True,
        "abstention_threshold": {"dense": 0.5, "hybrid": 0.5, "hybrid_rerank": 0.3},
    },
}

# Per-query fake scores: dense cosine, BM25, reranker.
DENSE = {"EA_s60E_1": 0.70, "SBH_s83_1": 0.66, "SWK_s84_1": 0.65, "IRA_s5_1": 0.60, "EA_s92": 0.80, "EA_s37_2": 0.4}
BM25 = {"IRA_s5_1": 9.0, "EA_s92": 5.0, "EA_s60E_1": 3.0}
RERANK = {"EA_s60E_1": 0.95, "SBH_s83_1": 0.2, "SWK_s84_1": 0.9, "IRA_s5_1": 0.5, "EA_s92": 0.1}


class FakeEmbedder:
    def encode(self, texts):
        return [[1.0, 0.0]] * len(texts), [{}] * len(texts)


class FakeStore:
    """Mirrors ChunkStore: statutes unless doc_type="award" (src/indexing/store.py)."""

    def __init__(self, scores):
        self.scores, self.calls, self.award_calls = scores, [], []

    def dense_search(self, vector, k=20, jurisdictions=None, index_version=None, exclude_parse_rules=None,
                     doc_type="statute", doc_ids=None):
        (self.award_calls if doc_type == "award" else self.calls).append(
            doc_ids if doc_type == "award" else exclude_parse_rules)
        every = {**CHUNKS, **AWARDS}
        hits = [(c, s) for c, s in self.scores.items()
                if (every[c].get("doc_type") == "award") == (doc_type == "award")
                and (doc_ids is None or every[c]["doc_id"] in doc_ids)
                and (jurisdictions is None or every[c]["jurisdiction"] in jurisdictions)
                and not (exclude_parse_rules and every[c].get("parse_rule") in exclude_parse_rules)]
        return sorted(hits, key=lambda h: (-h[1], h[0]))[:k]

    def similarities(self, vector, chunk_ids, index_version=None):
        return {c: self.scores.get(c, 0.0) for c in chunk_ids}


class FakeBm25:
    def __init__(self, scores):
        self.scores = scores

    def search(self, query, k=20, jurisdictions=None, doc_ids=None):
        every = {**CHUNKS, **AWARDS}
        hits = [(c, s) for c, s in self.scores.items()
                if (jurisdictions is None or every[c]["jurisdiction"] in jurisdictions)
                and (doc_ids is None or every[c]["doc_id"] in doc_ids)]
        return sorted(hits, key=lambda h: (-h[1], h[0]))[:k]


class FakeReranker:
    def __init__(self, scores):
        self.scores, self.calls = scores, []

    def rerank(self, query, chunk_ids, chunks):
        self.calls.append(list(chunk_ids))
        assert all(c in chunks for c in chunk_ids), "the reranker reads text from the chunks it is given"
        return sorted(((c, self.scores.get(c, 0.0)) for c in chunk_ids), key=lambda h: (-h[1], h[0]))


class FakeLanguage:
    def __init__(self, passed=True, language="en"):
        self.result = LanguageCheck(passed, language)

    def check(self, query):
        return self.result


def _retriever(dense=DENSE, bm25=BM25, rerank=RERANK, language=None, config=CONFIG, awards=None, award_bm25=None):
    return Retriever(config, CHUNKS, FakeEmbedder(), FakeStore(dense), FakeBm25(bm25), FakeReranker(rerank),
                     language or FakeLanguage(), index_version="v1", awards=awards,
                     award_bm25=None if award_bm25 is None else FakeBm25(award_bm25))


def _ids(result, because="retrieved"):
    return [c.chunk_id for c in result.chunks if c.added_because == because]


class TestModes:
    def test_dense_ranks_by_cosine_and_gates_on_the_top_cosine(self):
        result = _retriever().retrieve("q", "peninsular", mode="dense")
        assert _ids(result) == ["EA_s60E_1", "IRA_s5_1"]
        assert result.gate_score == pytest.approx(0.70)

    def test_hybrid_fuses_and_gates_on_the_best_cosine_among_its_top_k(self):
        result = _retriever().retrieve("q", "peninsular", mode="hybrid")
        # EA_s60E_1: dense 1 + BM25 3; IRA_s5_1: dense 2 + BM25 1; EA_s92 is BM25 only (placeholder)
        assert _ids(result) == ["IRA_s5_1", "EA_s60E_1"]
        assert result.gate_score == pytest.approx(0.70)

    def test_hybrid_rerank_orders_by_reranker_and_gates_on_its_top_score(self):
        result = _retriever().retrieve("q", "peninsular", mode="hybrid_rerank")
        assert _ids(result) == ["EA_s60E_1", "IRA_s5_1"]
        assert result.gate_score == pytest.approx(0.95)
        assert result.chunks[0].score == pytest.approx(0.95) and result.chunks[0].rank == 1

    def test_unknown_mode_or_region_is_an_error(self):
        with pytest.raises(ValueError):
            _retriever().retrieve("q", None, mode="agentic")
        with pytest.raises(ValueError):
            _retriever().retrieve("q", "johor")


class TestFilters:
    def test_placeholders_are_excluded_from_dense(self):
        r = _retriever()
        result = r.retrieve("q", "peninsular", mode="dense")
        assert r.store.calls[-1] == ["placeholder", "range_placeholder"]
        assert "EA_s92" not in [c.chunk_id for c in result.chunks]  # highest cosine, but a placeholder

    def test_bm25_still_finds_placeholders_by_section_number(self):
        config = {**CONFIG, "retrieval": {**CONFIG["retrieval"], "top_k_final": 4}}
        result = _retriever(config=config).retrieve("section 92", "peninsular", mode="hybrid")
        assert "EA_s92" in _ids(result)

    def test_region_keeps_other_territories_out(self):
        result = _retriever().retrieve("q", "sabah", mode="hybrid_rerank")
        assert {c.jurisdiction for c in result.chunks} <= {SBH, MY}
        assert result.jurisdictions_searched == [SBH, MY]


class TestGate:
    def test_low_top_score_abstains_with_no_chunks(self):
        result = _retriever(rerank={c: 0.01 for c in RERANK}).retrieve("dog", None)
        assert result.abstained and result.abstain_reason == "low_score"
        assert result.chunks == [] and result.gate_score == pytest.approx(0.01)
        assert result.statutes_held == ["Employment Act 1955 (Act 265), Peninsular Malaysia and Labuan",
                                        "Industrial Relations Act 1967 (Act 177), Malaysia"]

    def test_score_equal_to_the_threshold_passes(self):
        result = _retriever(rerank={"EA_s60E_1": 0.3}).retrieve("q", "peninsular")
        assert not result.abstained

    def test_gate_off_never_abstains_on_score(self):
        result = _retriever(rerank={c: 0.01 for c in RERANK}).retrieve("dog", None, gate=False)
        assert not result.abstained and result.chunks and result.gate_enabled is False

    def test_no_threshold_configured_means_no_score_gate(self):
        config = {**CONFIG, "retrieval": {**CONFIG["retrieval"], "abstention_threshold": None}}
        result = _retriever(rerank={c: 0.01 for c in RERANK}, config=config).retrieve("dog", None)
        assert not result.abstained and result.threshold is None

    def test_non_english_abstains_before_retrieval(self):
        r = _retriever(language=FakeLanguage(False, "ms"))
        result = r.retrieve("cuti bersalin berapa hari", "sabah")
        assert result.abstained and result.abstain_reason == "language"
        assert result.detected_language == "ms" and r.store.calls == []

    def test_nothing_found_abstains(self):
        result = _retriever(dense={}, bm25={}).retrieve("q", None)
        assert result.abstained and result.abstain_reason == "no_candidates"


class TestExpansionAndJurisdictions:
    def test_superseded_chunk_brings_its_amendment(self):
        result = _retriever().retrieve("maternity", "sarawak")
        assert "SWK_s84_1" in _ids(result)
        amendment = [c for c in result.chunks if c.added_because == "amendment_of"]
        assert [(c.chunk_id, c.linked_from, c.rank, c.score) for c in amendment] == [
            ("A1754_s24", "SWK_s84_1", None, None)]

    def test_no_region_and_several_territories_is_flagged(self):
        result = _retriever(rerank={"SBH_s83_1": 0.9, "SWK_s84_1": 0.8}).retrieve("maternity", None)
        assert result.multiple_jurisdictions
        assert set(result.jurisdictions_found) == {SBH, SWK}

    def test_one_territory_plus_ira_is_not_flagged(self):
        only_ea = _retriever(rerank={"EA_s60E_1": 0.9, "IRA_s5_1": 0.8}).retrieve("q", None)
        assert {c.jurisdiction for c in only_ea.chunks} == {EA, MY}
        assert not only_ea.multiple_jurisdictions

    def test_a_region_never_sets_the_flag(self):
        result = _retriever().retrieve("q", "sarawak")
        assert not result.multiple_jurisdictions

    def test_total_chunks_never_exceed_the_cap(self):
        config = {**CONFIG, "retrieval": {**CONFIG["retrieval"], "max_chunks": 2}}
        result = _retriever(config=config).retrieve("maternity", "sarawak")
        assert len(result.chunks) <= 2
        assert result.expansions_dropped == 1


class TestContextCutoff:
    """retrieval.context_min_ratio (2026-11-12): drop reranked chunks scoring below ratio x top score.
    Off by default: on gold set v1 it lowered hit@5 from 0.926 to 0.852 (plan 2026-11-12, Section 3)."""

    def _config(self, ratio):
        return {**CONFIG, "retrieval": {**CONFIG["retrieval"], "context_min_ratio": ratio}}

    def test_off_by_default_keeps_the_top_k(self):
        assert _ids(_retriever().retrieve("q", "peninsular")) == ["EA_s60E_1", "IRA_s5_1"]

    def test_drops_weak_chunks_but_not_the_gate_score(self):
        result = _retriever(config=self._config(0.6)).retrieve("q", "peninsular")
        assert _ids(result) == ["EA_s60E_1"]  # IRA 0.5 < 0.6 x 0.95
        assert result.gate_score == pytest.approx(0.95)

    def test_only_reranker_scores_are_cut(self):
        result = _retriever(config=self._config(0.99)).retrieve("q", "peninsular", mode="dense")
        assert _ids(result) == ["EA_s60E_1", "IRA_s5_1"]


# ---------------------------------------------------------------------------
# A3: the award lane (plan docs/plans/2026-11-13-a2-a3-award-index-and-lane.md)

LANE = {"enabled": True, "top_k_dense": 20, "top_k_sparse": 20, "rerank_pool": 10, "max_awards": 2,
        "threshold": 0.4}
LANE_CONFIG = {**CONFIG, "retrieval": {**CONFIG["retrieval"], "award_lane": LANE}}
OFF_CONFIG = {**CONFIG, "retrieval": {**CONFIG["retrieval"], "award_lane": {**LANE, "enabled": False}}}
AWARD_DENSE = {"ICA1_p1": 0.9, "ICA1_p2": 0.8, "ICA2_p1": 0.85, "ICA3_p1": 0.5}
AWARD_BM25 = {"ICA1_p1": 4.0, "ICA2_p1": 6.0}
AWARD_RERANK = {"ICA1_p1": 0.7, "ICA1_p2": 0.45, "ICA2_p1": 0.8, "ICA3_p1": 0.2}

# Every statute question shape the fakes support: regions, no region, superseded text, gate off.
CASES = [("q", "peninsular", "hybrid_rerank", True), ("maternity", "sarawak", "hybrid_rerank", True),
         ("maternity", "sabah", "hybrid_rerank", True), ("q", None, "hybrid_rerank", True),
         ("q", "peninsular", "dense", True), ("q", None, "hybrid", True), ("dog", None, "hybrid_rerank", False)]


def _lane(config=LANE_CONFIG, rerank=None, **kwargs):
    return _retriever(dense={**DENSE, **AWARD_DENSE}, rerank={**RERANK, **(rerank or AWARD_RERANK)}, config=config,
                      awards=AWARDS, award_bm25=AWARD_BM25, **kwargs)


def _statute_part(result):
    dump = result.model_dump()
    dump["chunks"] = [c for c in dump["chunks"] if c["added_because"] != "award"]
    return dump


class TestAwardLaneRegression:
    """The statute pipeline must give exactly today's result whatever the award lane does."""

    @pytest.mark.parametrize("query, region, mode, gate", CASES)
    def test_lane_disabled_gives_todays_result(self, query, region, mode, gate):
        today = _retriever(dense={**DENSE, **AWARD_DENSE}).retrieve(query, region, mode, gate)
        assert _lane(config=OFF_CONFIG).retrieve(query, region, mode, gate) == today

    @pytest.mark.parametrize("query, region, mode, gate", CASES)
    def test_no_lane_setting_at_all_gives_todays_result(self, query, region, mode, gate):
        today = _retriever().retrieve(query, region, mode, gate)
        assert _lane(config=CONFIG).retrieve(query, region, mode, gate) == today

    @pytest.mark.parametrize("query, region, mode, gate", CASES)
    def test_lane_enabled_leaves_the_statute_chunks_and_gate_unchanged(self, query, region, mode, gate):
        today = _retriever(dense={**DENSE, **AWARD_DENSE}).retrieve(query, region, mode, gate)
        assert _statute_part(_lane().retrieve(query, region, mode, gate)) == today.model_dump()

    def test_an_award_never_enters_the_statute_lane(self):
        # Highest cosine and reranker score of all, still not a statute candidate.
        r = _lane(rerank={**AWARD_RERANK, "ICA1_p1": 0.99})
        result = r.retrieve("q", "peninsular")
        assert _ids(result) == ["EA_s60E_1", "IRA_s5_1"]
        assert not any(c.startswith("ICA") for c in r.reranker.calls[0])


class TestAwardLane:
    def test_adds_awards_after_statutes_and_expansion(self):
        result = _lane().retrieve("maternity", "peninsular")
        becauses = [c.added_because for c in result.chunks]
        assert becauses[-2:] == ["award", "award"] and "award" not in becauses[:-2]
        awards = [c for c in result.chunks if c.added_because == "award"]
        assert [(c.chunk_id, c.score, c.rank, c.doc_type) for c in awards] == [
            ("ICA2_p1", 0.8, None, "award"), ("ICA1_p1", 0.7, None, "award")]
        assert awards[0].case_name == "ICA2_p1 case"

    def test_at_most_max_awards_and_only_at_or_above_the_threshold(self):
        three = {**LANE_CONFIG, "retrieval": {**LANE_CONFIG["retrieval"], "award_lane": {**LANE, "max_awards": 3}}}
        result = _lane(config=three).retrieve("q", "peninsular")
        assert _ids(result, "award") == ["ICA2_p1", "ICA1_p1", "ICA1_p2"]  # ICA3_p1 0.2 < 0.4

    def test_a_score_equal_to_the_threshold_passes(self):
        result = _lane(rerank={**AWARD_RERANK, "ICA2_p1": 0.4, "ICA1_p1": 0.1, "ICA1_p2": 0.1}).retrieve("q", None)
        assert _ids(result, "award") == ["ICA2_p1"]

    def test_no_award_above_the_threshold_adds_none(self):
        result = _lane(rerank={c: 0.1 for c in AWARD_RERANK}).retrieve("q", "peninsular")
        assert _ids(result, "award") == [] and not result.abstained

    def test_awards_do_not_count_against_the_statute_cap(self):
        config = {**LANE_CONFIG, "retrieval": {**LANE_CONFIG["retrieval"], "max_chunks": 2}}
        result = _lane(config=config).retrieve("maternity", "sarawak")
        statutes = [c for c in result.chunks if c.added_because != "award"]
        assert len(statutes) <= 2 and len(_ids(result, "award")) == 2

    def test_gate_failure_abstains_and_never_runs_the_lane(self):
        r = _lane(rerank={c: 0.01 for c in AWARD_RERANK})
        r.reranker.scores = {c: 0.01 for c in r.reranker.scores}
        result = r.retrieve("dog", None)
        assert result.abstained and result.chunks == []
        assert len(r.reranker.calls) == 1 and r.store.award_calls == []

    def test_the_lane_cannot_open_the_gate(self):
        # Awards score high, statutes low: still an abstention.
        r = _lane()
        r.reranker.scores = {**{c: 0.01 for c in RERANK}, **AWARD_RERANK}
        assert r.retrieve("q", "peninsular").abstained

    def test_only_in_hybrid_rerank_mode(self):
        for mode in ("dense", "hybrid"):
            assert _ids(_lane().retrieve("q", "peninsular", mode), "award") == []

    def test_language_gate_stops_the_lane_too(self):
        r = _lane(language=FakeLanguage(False, "ms"))
        assert r.retrieve("cuti bersalin", "sabah").abstained and r.store.award_calls == []

    def test_jurisdictions_found_ignore_awards(self):
        # Only a Sabah statute retrieved; the awards ("Malaysia") must not add the IRA's jurisdiction.
        config = {**LANE_CONFIG, "retrieval": {**LANE_CONFIG["retrieval"], "top_k_final": 1}}
        r = _lane(config=config)
        r.reranker.scores = {**r.reranker.scores, "SBH_s83_1": 0.99}
        result = r.retrieve("maternity", "sabah")
        assert _ids(result) == ["SBH_s83_1"] and _ids(result, "award")
        assert result.jurisdictions_found == [SBH] and not result.multiple_jurisdictions


class TestAwardRegionRule:
    """An award applying another territory's statute is not shown (CLAUDE.md, core contribution 4)."""

    @pytest.mark.parametrize("region", ["sabah", "sarawak"])
    def test_an_award_applying_the_ea_is_excluded_in_sabah_and_sarawak(self, region):
        r = _lane()
        result = r.retrieve("q", region)
        assert "ICA2_p1" not in _ids(result, "award") and _ids(result, "award") == ["ICA1_p1", "ICA1_p2"]
        assert r.store.award_calls[-1] == ["ICA1", "ICA3"]

    @pytest.mark.parametrize("region", ["peninsular", None])
    def test_it_is_allowed_in_peninsular_and_with_no_region(self, region):
        assert _ids(_lane().retrieve("q", region), "award") == ["ICA2_p1", "ICA1_p1"]

    def test_an_unknown_statute_name_is_an_error_at_start_up(self):
        bad = {**AWARDS, **dict([_a("ICA9_p1", ["IRA", "Workmen's Compensation Act 1952"])])}
        with pytest.raises(ValueError, match="Workmen"):
            _retriever(config=LANE_CONFIG, awards=bad, award_bm25=AWARD_BM25)

    def test_a_territory_statute_maps_to_its_own_region(self, monkeypatch):
        monkeypatch.setitem(AWARDS, *_a("ICA8_p1", ["IRA", "SBH"]))  # the fakes look awards up in AWARDS
        sabah_award = dict(AWARDS)
        r = _retriever(dense={**DENSE, **AWARD_DENSE, "ICA8_p1": 0.95}, rerank={**RERANK, **AWARD_RERANK,
                       "ICA8_p1": 0.9}, config=LANE_CONFIG, awards=sabah_award, award_bm25=AWARD_BM25)
        assert "ICA8_p1" in _ids(r.retrieve("q", "sabah"), "award")
        assert "ICA8_p1" not in _ids(r.retrieve("q", "peninsular"), "award")
        assert "ICA8_p1" not in _ids(r.retrieve("q", "sarawak"), "award")


class TestAwardLaneSettings:
    def test_enabled_without_awards_is_an_error(self):
        with pytest.raises(ValueError, match="award"):
            _retriever(config=LANE_CONFIG)

    def test_enabled_without_a_threshold_is_an_error(self):
        config = {**CONFIG, "retrieval": {**CONFIG["retrieval"], "award_lane": {**LANE, "threshold": None}}}
        with pytest.raises(ValueError, match="threshold"):
            _retriever(config=config, awards=AWARDS, award_bm25=AWARD_BM25)

    def test_award_chunks_can_be_looked_up_for_the_source_panel(self):
        assert _lane().chunks["ICA1_p1"]["doc_type"] == "award"
        assert list(_lane().chunks)[:len(CHUNKS)] == list(CHUNKS)  # statutes keep document order first
