"""The retrieval pipeline (M3): question and region in, RetrievalResult out.

    language gate -> dense + BM25 -> RRF -> reranker -> abstention gate
                  -> expansion (amendment links, same-section definitions)

A fixed sequence with no model choosing what to do next, so the same
question always gives the same chunks (CLAUDE.md: deterministic Advanced
RAG, no agentic retrieval).

Three modes run on the same code path, for the configuration comparison in
the evaluation plan:

    dense           dense ranking only;      gate on the top cosine
    hybrid          RRF of dense and BM25;   gate on the best cosine in its top k
    hybrid_rerank   RRF, then the reranker;  gate on the top reranker score

The RRF score is rank-based and nearly the same at the top for every query,
so it cannot gate; hybrid gates on the dense similarity of what it returns.
The language gate and expansion are identical in all modes.

The gate decides whether there is anything to answer from. It does not
check that a chunk legally supports an answer: the system measures
faithfulness to retrieved text, not legal correctness (CLAUDE.md, core
contribution 2).

Award lane (milestone A3, plan docs/plans/2026-11-13-a2-a3-award-index-and-lane.md).
Everything above searches statutes only. When `retrieval.award_lane` is
enabled, the mode is hybrid_rerank and the statute result is not an
abstention, a second ranking runs over Industrial Court award paragraphs
(dense + award BM25 -> RRF -> reranker) and adds at most `max_awards` that
score at or above the award threshold. They come after the statutes and
their expansion, outside the `max_chunks` cap, so an award never pushes out
a statute and never decides whether the question is answered. Region rule:
an award is left out when a statute it applies belongs to a territory
outside the user's region (a Kuala Lumpur award applying the EA is not shown
to a Sabah user); awards applying only the IRA are allowed everywhere.
The lane is on in config (author's decision 2026-11-24); prompt m4-v4 (A4)
presents an award as a decision on one case. Its threshold is provisional
until the gold v2 evaluation (A6).
"""

from __future__ import annotations

import json
from pathlib import Path

import yaml

from src.retrieval.expand import Expander
from src.retrieval.fusion import rrf
from src.retrieval.schema import RetrievalResult, RetrievedChunk

MODES = ("dense", "hybrid", "hybrid_rerank")
PLACEHOLDER_RULES = ["placeholder", "range_placeholder"]
# Applies everywhere, so it never makes an answer territory-specific.
NATIONWIDE = "Malaysia"


class Retriever:
    def __init__(self, config: dict, chunks: dict[str, dict], embedder, store, bm25, reranker, language_gate,
                 index_version: str, awards: dict[str, dict] | None = None, award_bm25=None):
        """Components are injected so tests can use fakes. `chunks` (statutes) in document order.

        `awards` and `award_bm25` are needed only when the award lane is enabled. Award
        chunks are added to `self.chunks` after the statutes, so the reranker and the
        source panel can read them; expansion sees statute chunks only.
        """
        self.settings = config["retrieval"]
        self.chunks, self.index_version = {**chunks, **(awards or {})}, index_version
        self.embedder, self.store, self.bm25, self.reranker = embedder, store, bm25, reranker
        self.language_gate = language_gate
        self.expander = Expander(chunks, max_chunks=self.settings["max_chunks"],
                                 reverse_cap=self.settings["reverse_amendment_cap"])
        self.statutes_held = [f"{d['short_name']} ({d['act_number']}), {d['jurisdiction_label']}"
                              for d in config["corpus"]["documents"]]
        self.award_lane = self._lane_settings(awards, award_bm25)
        self.award_bm25 = award_bm25
        self.award_docs = award_documents_by_region(chunks, awards, self.settings["regions"]) if awards else {}

    def _lane_settings(self, awards, award_bm25) -> dict | None:
        """The award lane's settings when it is enabled, else None (today's statute-only pipeline)."""
        lane = self.settings.get("award_lane") or {}
        if not lane.get("enabled"):
            return None
        if not awards or award_bm25 is None:
            raise ValueError("retrieval.award_lane is enabled but no award chunks or award BM25 index were given")
        if lane.get("threshold") is None:
            raise ValueError("retrieval.award_lane.threshold must be set when the award lane is enabled")
        return lane

    @classmethod
    def from_config(cls, config_path: str | Path = "config/config.yaml") -> "Retriever":
        """The real pipeline: bge-m3, PostgreSQL, BM25, bge-reranker-large, lingua.

        Keeps bge-m3 and the reranker on the GPU together (about 2.5 GB),
        which fits the 8 GB development card; the generator is not loaded here.
        """
        from src.indexing.bm25 import Bm25Index
        from src.indexing.embed import BgeM3Embedder
        from src.indexing.store import ChunkStore, connect
        from src.retrieval.language import LanguageGate
        from src.retrieval.rerank import Reranker

        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        indexing, settings = config["indexing"], config["retrieval"]
        manifest = json.loads(Path(indexing["manifest_path"]).read_text(encoding="utf-8"))
        chunks_path = Path(config["corpus"]["processed_dir"]) / "chunks.jsonl"
        chunks = {c["chunk_id"]: c for c in map(json.loads, chunks_path.open(encoding="utf-8"))}
        awards = award_bm25 = None
        if (settings.get("award_lane") or {}).get("enabled"):  # off: nothing award-related is loaded
            if not manifest.get("award_chunks"):
                raise ValueError("the award lane is enabled but the index holds no awards; run src.indexing.build")
            award_path = Path(config["corpus"]["processed_dir"]) / "award_chunks.jsonl"
            awards = {c["chunk_id"]: c for c in map(json.loads, award_path.open(encoding="utf-8"))}
            award_bm25 = Bm25Index.load(indexing["award_bm25_dir"])
        return cls(
            config, chunks,
            BgeM3Embedder(indexing["embedding_model"], indexing["embed_batch_size"]),
            ChunkStore(connect(config), indexing["embedding_dim"]),
            Bm25Index.load(indexing["bm25_dir"]),
            Reranker(settings["reranker_model"]),
            LanguageGate(**settings["language_gate"]),
            manifest["index_version"],
            awards=awards, award_bm25=award_bm25,
        )

    def _threshold(self, mode: str) -> float | None:
        thresholds = self.settings.get("abstention_threshold") or {}
        return thresholds.get(mode)

    def _cut(self, top: list[tuple[str, float]], mode: str) -> list[tuple[str, float]]:
        """Optional relevance cut-off after reranking: keep chunks scoring at least
        `context_min_ratio` x the top score. Off (null) by default: on gold set v1 any ratio
        dropped correct chunks (hit@5 0.926 -> 0.852 at 0.1), because a relevant provision can
        score far below the top one (plan 2026-11-12, Section 3). Applies after the gate, so
        it never changes whether the question is answered. Reranker scores only."""
        ratio = self.settings.get("context_min_ratio")
        if not ratio or mode != "hybrid_rerank" or not top:
            return top
        return [(chunk_id, score) for chunk_id, score in top if score >= ratio * top[0][1]]

    def _rank(self, query: str, mode: str, allowed: list[str] | None) -> tuple[list[tuple[str, float]], float | None]:
        """The mode's top k (chunk_id, score) and its gate score."""
        s = self.settings
        vector = self.embedder.encode([query])[0][0]
        exclude = PLACEHOLDER_RULES if s.get("exclude_placeholders_from_dense") else None
        dense = self.store.dense_search(vector, s["top_k_dense"], allowed, self.index_version, exclude,
                                        doc_type="statute")
        k = s["top_k_final"]
        if mode == "dense":
            top = dense[:k]
            return top, (top[0][1] if top else None)
        fused = rrf([dense, self.bm25.search(query, s["top_k_sparse"], allowed)])[:s["rerank_pool"]]
        if mode == "hybrid":
            top = fused[:k]
            cosines = self.store.similarities(vector, [c for c, _ in top], self.index_version)
            return top, max(cosines.values(), default=None)
        top = self.reranker.rerank(query, [c for c, _ in fused], self.chunks)[:k]
        return top, (top[0][1] if top else None)

    def _awards(self, query: str, region: str | None) -> list[RetrievedChunk]:
        """The award lane: at most max_awards paragraphs at or above the award threshold."""
        lane, docs = self.award_lane, self.award_docs[region]
        if not docs:
            return []
        vector = self.embedder.encode([query])[0][0]  # same query, same vector as the statute lane
        dense = self.store.dense_search(vector, lane["top_k_dense"], None, self.index_version, None,
                                        doc_type="award", doc_ids=docs)
        sparse = self.award_bm25.search(query, lane["top_k_sparse"], doc_ids=docs)
        pool = [chunk_id for chunk_id, _ in rrf([dense, sparse])[:lane["rerank_pool"]]]
        scored = self.reranker.rerank(query, pool, self.chunks)
        kept = [(chunk_id, score) for chunk_id, score in scored if score >= lane["threshold"]][:lane["max_awards"]]
        return [RetrievedChunk.from_chunk(self.chunks[c], score=score, added_because="award") for c, score in kept]

    def retrieve(self, query: str, region: str | None = None, mode: str = "hybrid_rerank",
                 gate: bool = True) -> RetrievalResult:
        if mode not in MODES:
            raise ValueError(f"unknown mode {mode!r}; expected one of {MODES}")
        regions = self.settings["regions"]
        if region is not None and region not in regions:
            raise ValueError(f"unknown region {region!r}; expected one of {sorted(regions)} or None")
        allowed = regions[region] if region else None
        threshold = self._threshold(mode)
        base = dict(query=query, region=region, mode=mode, gate_enabled=gate, jurisdictions_searched=allowed,
                    threshold=threshold, statutes_held=self.statutes_held, index_version=self.index_version)

        def abstain(reason: str, language: str | None, score: float | None = None) -> RetrievalResult:
            return RetrievalResult(**base, jurisdictions_found=[], multiple_jurisdictions=False, abstained=True,
                                   abstain_reason=reason, detected_language=language, gate_score=score,
                                   chunks=[], expansions_dropped=0)

        language = self.language_gate.check(query)
        if not language.passed:
            return abstain("language", language.language)

        top, gate_score = self._rank(query, mode, allowed)
        if not top:
            return abstain("no_candidates", language.language)
        if gate and threshold is not None and gate_score < threshold:
            return abstain("low_score", language.language, gate_score)

        top = self._cut(top, mode)
        retrieved = [chunk_id for chunk_id, _ in top]
        expansion = self.expander.expand(retrieved, set(allowed) if allowed else None)
        items = [RetrievedChunk.from_chunk(self.chunks[c], score=score, rank=rank, added_because="retrieved")
                 for rank, (c, score) in enumerate(top, start=1)]
        items += [RetrievedChunk.from_chunk(self.chunks[a.chunk_id], added_because=a.added_because,
                                            linked_from=a.linked_from) for a in expansion.added]
        found = sorted({item.jurisdiction for item in items})  # statutes only: awards come next
        territories = [j for j in found if j != NATIONWIDE]
        if self.award_lane is not None and mode == "hybrid_rerank":
            items += self._awards(query, region)
        return RetrievalResult(**base, jurisdictions_found=found,
                               multiple_jurisdictions=region is None and len(territories) > 1,
                               abstained=False, abstain_reason=None, detected_language=language.language,
                               gate_score=gate_score, chunks=items, expansions_dropped=expansion.dropped)


def award_documents_by_region(statutes: dict[str, dict], awards: dict[str, dict],
                              regions: dict[str, list[str]]) -> dict[str | None, list[str]]:
    """Region (None = no region) -> award doc ids that may be shown there.

    A statute's territory is the jurisdiction of its own chunks, so the rule
    follows the corpus rather than a hand list. An award is allowed in a region
    when every statute it applies (`statutes_applied`) has a jurisdiction in the
    region's list: an IRA-only award ("Malaysia") is allowed everywhere, an award
    applying the EA only in Peninsular Malaysia. A statute name that matches no
    statute in the corpus is an error, never a silent pass.
    """
    territory: dict[str, str] = {}
    for chunk in statutes.values():
        known = territory.setdefault(chunk["statute"], chunk["jurisdiction"])
        if known != chunk["jurisdiction"]:
            raise ValueError(f"statute {chunk['statute']!r} has chunks in {known!r} and {chunk['jurisdiction']!r}")
    applied: dict[str, set[str]] = {}
    for chunk in awards.values():
        applied.setdefault(chunk["doc_id"], set()).update(chunk.get("statutes_applied") or [])
    for doc_id, names in sorted(applied.items()):
        unknown = sorted(names - territory.keys())
        if unknown:
            raise ValueError(f"award {doc_id} applies {', '.join(unknown)}, which matches no statute in the corpus")
    allowed: dict[str | None, list[str]] = {None: sorted(applied)}
    for region, jurisdictions in regions.items():
        allowed[region] = sorted(d for d, names in applied.items() if all(territory[n] in jurisdictions for n in names))
    return allowed
