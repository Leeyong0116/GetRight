"""The M5 engine: the loaded Retriever and Answerer behind the HTTP layer.

The API calls the same path the gold run used, with one fixed configuration
from config (mode hybrid_rerank, gate on); a client cannot change mode, gate
or threshold, so what users see is what the evaluation measured.

    retrieve   under a lock: bge-m3 and the reranker share one GPU
    answer     outside the lock: the generator server queues requests itself
    provision  the full chunk for the source panel, from the same chunks the
               index was built from

An expired OOD session (HPC generator only) drops the answerer, so the next
request re-reads .env and a fresh cookie works without a restart (as in
scripts/ask.py). The hosted DeepSeek API has no session.

Logs carry region, status and timings only, never query, answer or chunk
text (CLAUDE.md, Privacy and ethics).
"""

from __future__ import annotations

import logging
import threading
import time
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from typing import Callable, Sequence

import yaml

from src.api.documents import SourcePdfs
from src.api.schema import Meta, Provision
from src.generation.answer import abstained_answer, unclear_answer
from src.generation.condense import Resolution
from src.generation.llm import GeneratorError, SessionExpired
from src.generation.prompt import version_for
from src.generation.schema import DISCLAIMER, GeneratedAnswer
from src.retrieval.schema import RetrievalResult

log = logging.getLogger("getright.api")

WARM_UP_QUERY = "How many rest days does an employee get in a week?"


def _ms(start: float) -> int:
    return round((time.perf_counter() - start) * 1000)


class Engine:
    def __init__(self, retriever, answerer_factory: Callable[[], object], config: dict):
        self.retriever, self.config = retriever, config
        self._factory = answerer_factory
        self.pdfs = SourcePdfs(config)  # the official PDF and page for the source panel link
        self._answerer = None
        self._retrieve_lock = threading.Lock()
        self._answerer_lock = threading.Lock()
        # (doc_id, section) -> chunk ids in document order; chunks keep their file order.
        self._sections: dict[tuple, list[str]] = defaultdict(list)
        for chunk_id, chunk in retriever.chunks.items():
            if chunk.get("section") is not None:
                self._sections[(chunk.get("doc_id"), chunk["section"])].append(chunk_id)

    @classmethod
    def from_config(cls, config_path: str | Path = "config/config.yaml") -> "Engine":
        """Load bge-m3, the reranker and the index, and run one warm-up retrieval."""
        from dotenv import load_dotenv

        from src.generation.answer import Answerer
        from src.retrieval.pipeline import Retriever

        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        retriever = Retriever.from_config(config_path)

        def factory():
            load_dotenv(override=True)  # pick up a fresh cookie pasted into .env
            return Answerer.from_config(config_path)

        engine = cls(retriever, factory, config)
        engine.retrieve(WARM_UP_QUERY, None)
        return engine

    def retrieve(self, query: str, region: str | None) -> RetrievalResult:
        with self._retrieve_lock:
            start = time.perf_counter()
            result = self.retriever.retrieve(query, region, self.config["api"]["retrieval_mode"], gate=True)
            log.info("retrieve region=%s abstained=%s reason=%s ms=%d",
                     region, result.abstained, result.abstain_reason, _ms(start))
        return result

    def _get_answerer(self):
        with self._answerer_lock:
            if self._answerer is None:
                self._answerer = self._factory()
            return self._answerer

    def answer(self, result: RetrievalResult, original: str | None = None) -> GeneratedAnswer:
        if result.abstained:  # no model call, so no answerer: works with no generator in .env
            log.info("answer region=%s status=abstained ms=0", result.region)
            return abstained_answer(result)
        start = time.perf_counter()
        answerer = self._get_answerer()
        try:
            answer = answerer.answer(result, original)
        except SessionExpired:
            with self._answerer_lock:
                if self._answerer is answerer:  # a late failure must not drop one rebuilt meanwhile
                    self._answerer = None
            raise
        log.info("answer region=%s status=%s ms=%d", result.region, answer.status, _ms(start))
        return answer

    def resolve(self, query: str, history: Sequence = ()) -> Resolution:
        """What to search for (follow-ups 2026-11-30; query understanding 2026-12-01; translation 2026-12-06).

        The language gate on the raw text comes first. A question it stops is translated when
        `api.translation` is on (translate.py); a failed or refused translation, or the switch off,
        searches the raw text, so retrieve() gives the language decline. Then one KEEP / REWRITE /
        UNCLEAR call for a follow-up, and for a first question too when `api.query_understanding` is
        on (otherwise the exact text, with no model call). A first question falls back to its text
        if the call fails; a follow-up never does.
        """
        understand = history or self.config["api"].get("query_understanding", False)
        if self.retriever.language_gate.check(query).passed:
            return self._understand(query, history) if understand else Resolution("keep", query)
        english = self._translate(query) if self.config["api"].get("translation", False) else None
        if english is None:
            return Resolution("keep", query)
        resolution = self._understand(english, history) if understand else Resolution("keep", english)
        return replace(resolution, translation=english)

    def _with_answerer(self, call: Callable):
        """call(answerer); an expired session drops this answerer so the next request rebuilds it."""
        answerer = self._get_answerer()
        try:
            return call(answerer)
        except SessionExpired:
            with self._answerer_lock:
                if self._answerer is answerer:
                    self._answerer = None
            raise

    def _translate(self, query: str) -> str | None:
        start = time.perf_counter()
        try:
            english = self._with_answerer(lambda answerer: answerer.translate(query))
        except SessionExpired:
            raise
        except GeneratorError as error:
            log.warning("translation failed type=%s: language decline", type(error).__name__)
            return None
        log.info("translation=%s ms=%d", "ok" if english else "refused", _ms(start))
        return english

    def _understand(self, query: str, history: Sequence) -> Resolution:
        start = time.perf_counter()
        try:
            resolution = self._with_answerer(lambda answerer: answerer.resolve(query, list(history)))
        except SessionExpired:
            raise
        except GeneratorError as error:
            if history:
                raise  # a follow-up is never searched on a guess
            log.warning("query understanding failed type=%s: searching the user's text", type(error).__name__)
            return Resolution("keep", query)
        log.info("understanding decision=%s turns=%d ms=%d", resolution.decision, len(history), _ms(start))
        return resolution

    def unclear(self, query: str, region: str | None, options: tuple[str, ...] = ()) -> GeneratedAnswer:
        """An unresolved follow-up, or (with options) a question with two meanings: nothing searched."""
        return unclear_answer(query, region, self.retriever.index_version, self.retriever.statutes_held, options)

    @staticmethod
    def interpreted(answer: GeneratedAnswer, query: str, resolution: Resolution) -> GeneratedAnswer:
        """The answer under the user's own question, with the rewritten or translated one shown beside it."""
        if resolution.decision != "rewrite" and resolution.translation is None:
            return answer
        return answer.model_copy(update={"query": query, "interpreted_as": resolution.query})

    def ask(self, query: str, region: str | None, history: Sequence = ()) -> GeneratedAnswer:
        resolution = self.resolve(query, history)
        if resolution.decision in ("unclear", "clarify"):
            return self.unclear(query, region, resolution.options)
        result = self.retrieve(resolution.query, region)
        return self.interpreted(self.answer(result, resolution.translation or query), query, resolution)

    def provision(self, chunk_id: str) -> Provision | None:
        chunk = self.retriever.chunks.get(chunk_id)
        if chunk is None:
            return None
        siblings = self._sections.get((chunk.get("doc_id"), chunk.get("section")), [chunk_id])
        return Provision.from_chunk(chunk, list(siblings), pdf_url=self.pdfs.url(chunk))

    def meta(self) -> Meta:
        return Meta(statutes_held=self.retriever.statutes_held, regions=self.config["retrieval"]["regions"],
                    disclaimer=DISCLAIMER, index_version=self.retriever.index_version,
                    prompt_version=version_for(self.config["generation"]), model=self.config["generation"]["model"])
