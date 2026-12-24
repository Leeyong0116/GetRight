"""Answer a RetrievalResult (M4): prompt, one model call, typed result.

    gate abstained?  -> abstention notice, no model call
    otherwise        -> PROMPTS[version] | chat model   (a fixed LangChain LCEL chain)
                     -> markers resolved to citations from chunk metadata
                     -> GeneratedAnswer

No agent, no tools, no second retrieval: the same RetrievalResult always
gets the same prompt (CLAUDE.md: deterministic Advanced RAG).
"""

from __future__ import annotations

import os
import time
from pathlib import Path

import yaml
from langchain_core.language_models import BaseChatModel

import re

from src.generation.citations import MARKER, award_rule_sentences, resolve
from src.generation.condense import RESOLVE_PROMPT, Resolution, Turn
from src.generation.condense import resolve as resolve_follow_up
from src.generation.llm import GeneratorError, build_chat_model, invoke_with_retry
from src.generation.prompt import FOLLOW_UPS, INSUFFICIENT, LIMITS, PROMPTS, build_prompt, version_for
from src.generation.schema import Abstention, AnswerChecks, GeneratedAnswer, GeneratorInfo
from src.generation.translate import TRANSLATE_PROMPT, translate
from src.retrieval.schema import RetrievalResult, RetrievedChunk


UNCLEAR_MESSAGE = ("GetRight could not tell what this follow-up question refers to, so it has not searched "
                   "the law. Please ask it again as a complete question, for example by naming the topic.")


HELP = "For help with your situation, contact the Department of Labour (JTKSM, JTK Sabah or JTK Sarawak)."
# A low score means the wording matched no provision well, not that the law is not held (plan 2026-12-01).
# The statutes held are not in the text: the page lists them from Abstention.statutes_held.
NO_MATCH_MESSAGE = ("GetRight could not find a provision that clearly matches this question in the statutes it holds. "
                    'Try naming the workplace issue in plain terms, for example "wages" instead of "salary" or '
                    '"employer" instead of "boss". ' + HELP)
CLARIFY_MESSAGE = "Your question could mean more than one thing. Which do you mean?"


def abstention_message(reason: str) -> str:
    return {"unclear_follow_up": UNCLEAR_MESSAGE, "clarify": CLARIFY_MESSAGE,
            "language": "GetRight answers questions in English only. " + HELP}.get(reason, NO_MATCH_MESSAGE)


def abstained_answer(result: RetrievalResult) -> GeneratedAnswer:
    """The notice for a gate abstention. Needs no model, so it works with no generator configured."""
    notice = Abstention(reason=result.abstain_reason, statutes_held=result.statutes_held,
                        message=abstention_message(result.abstain_reason))
    return GeneratedAnswer(query=result.query, region=result.region, index_version=result.index_version,
                           status="abstained", answer=None, citations=[], abstention=notice, notes=[],
                           external_dependencies=[], checks=AnswerChecks(), generator=None, context_chunk_ids=[])


def unclear_answer(query: str, region: str | None, index_version: str, statutes_held: list[str],
                   options: tuple[str, ...] = ()) -> GeneratedAnswer:
    """Nothing searched, nothing guessed: a follow-up that could not be resolved, or (with `options`)
    a question with two materially different meanings, offered to the user to choose."""
    reason = "clarify" if options else "unclear_follow_up"
    notice = Abstention(reason=reason, statutes_held=statutes_held, message=abstention_message(reason))
    return GeneratedAnswer(query=query, region=region, index_version=index_version, status="abstained", answer=None,
                           citations=[], abstention=notice, notes=[], external_dependencies=[], checks=AnswerChecks(),
                           generator=None, context_chunk_ids=[], follow_up_questions=list(options))


LIMITS_LINE = re.compile(rf"^[ \t*_-]*{LIMITS}[ \t]*(.*)$", re.IGNORECASE | re.MULTILINE)


FOLLOW_UPS_LINE = re.compile(rf"^[ \t*_-]*{FOLLOW_UPS}[ \t]*(.*)$", re.IGNORECASE | re.MULTILINE)
MAX_FOLLOW_UPS, MAX_FOLLOW_UP_CHARS = 3, 120


def split_follow_ups(text: str) -> tuple[str, list[str]]:
    """Take the FOLLOW-UPS line out of the reply (prompt m4-v5): (answer text, suggested questions).

    A suggestion is kept only if it is a short plain question (ends with "?", at most 120
    characters, no source marker), at most 3: a suggestion invites a new search, it never
    states the law."""
    match = FOLLOW_UPS_LINE.search(text)
    if not match:
        return text, []
    body = (text[:match.start()] + text[match.end():]).strip()
    questions = [" ".join(q.split()).strip(" *_") for q in match.group(1).split("|")]
    kept = [q for q in questions if q.endswith("?") and len(q) <= MAX_FOLLOW_UP_CHARS and not MARKER.search(q)]
    return body, kept[:MAX_FOLLOW_UPS]


def split_limits(text: str) -> tuple[str, str | None]:
    """Take the LIMITS line out of the reply: (answer text, limits sentence or None).

    Markers on the line are removed, not resolved: the limits sentence says what the
    sources do not show, so it is not a statement of law and gets no citation."""
    match = LIMITS_LINE.search(text)
    if not match:
        return text, None
    limits = re.sub(r"\s+([.,;:])", r"\1", MARKER.sub("", match.group(1))).strip(" *_")
    body = (text[:match.start()] + text[match.end():]).strip()
    return body, (" ".join(limits.split()) or None)


def _non_current(cited_blocks: list[RetrievedChunk], cited: set[str]) -> list[str]:
    """Cited chunks that are not current law, in citation order (an evaluation count, not a block)."""
    return [b.chunk_id for b in cited_blocks
            if b.status in ("deleted", "omitted", "not_yet_in_force")
            or (b.status == "superseded" and not cited & set(b.amended_by))]


def resolver_settings(settings: dict) -> dict:
    """Generation settings for the follow-up resolver: `resolver_overrides` replaces the keys it names."""
    return {k: v for k, v in {**settings, **settings.get("resolver_overrides", {})}.items() if k != "resolver_overrides"}


class Answerer:
    def __init__(self, model: BaseChatModel, config: dict, resolve_model: BaseChatModel | None = None,
                 prompt_version: str | None = None):
        self.settings = config["generation"]
        # From config (generation.few_shot) unless given: the prompt experiment also runs the m4-v7 arm.
        self.prompt_version = prompt_version or version_for(self.settings)
        self.jurisdiction_notes = config.get("jurisdiction_notes") or {}
        self.caveats = {d["short_name"]: " ".join(d["currency_caveat"].split())
                        for d in config["corpus"]["documents"] if d.get("currency_caveat")}
        # A statute the registry holds is not an external dependency. Exact match on the registry
        # name, optionally followed by its own act number ("Employment Act 1955 [Act 265]").
        self.held = [re.compile(re.escape(d["short_name"]) + (rf"(?: \[{re.escape(d['act_number'])}\])?"
                                if d.get("act_number") else ""), re.IGNORECASE)
                     for d in config["corpus"]["documents"]]
        self.chain = PROMPTS[self.prompt_version] | model
        self.resolve_chain = RESOLVE_PROMPT | (resolve_model or model)  # query understanding (condense.py)
        self.translate_chain = TRANSLATE_PROMPT | model  # the answer model's settings, as benchmarked (thinking on)

    @classmethod
    def from_config(cls, config_path: str | Path = "config/config.yaml") -> "Answerer":
        from dotenv import load_dotenv

        load_dotenv()
        config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
        settings = config["generation"]
        return cls(build_chat_model(settings, os.environ), config,
                   resolve_model=build_chat_model(resolver_settings(settings), os.environ))

    def resolve(self, question: str, turns: list[Turn]) -> Resolution:
        """KEEP / REWRITE / UNCLEAR for a follow-up, with the same chat model (condense.py)."""
        return resolve_follow_up(self.resolve_chain, question, turns, retries=self.settings["retries"])

    def translate(self, question: str) -> str | None:
        """The checked English text of a question the language gate stopped, or None (translate.py)."""
        return translate(self.translate_chain, question, retries=self.settings["retries"])

    def answer(self, result: RetrievalResult, original: str | None = None) -> GeneratedAnswer:
        base = dict(query=result.query, region=result.region, index_version=result.index_version)
        if result.abstained:
            return abstained_answer(result)

        prompt = build_prompt(result, self.jurisdiction_notes, original)
        start = time.perf_counter()
        reply = invoke_with_retry(self.chain, prompt.variables, retries=self.settings["retries"])
        latency_ms = round((time.perf_counter() - start) * 1000)
        if not reply.text:
            raise GeneratorError("the generator returned an empty reply")  # never the query: errors reach logs
        generator = GeneratorInfo(model=reply.model or self.settings["model"], temperature=self.settings["temperature"],
                                  seed=self.settings["seed"], prompt_version=self.prompt_version,
                                  finish_reason=reply.finish_reason, prompt_tokens=reply.prompt_tokens,
                                  completion_tokens=reply.completion_tokens, reasoning_tokens=reply.reasoning_tokens,
                                  extra_body=self.settings.get("extra_body"), latency_ms=latency_ms)
        context_ids = [block.chunk_id for block in prompt.blocks]
        truncated = reply.finish_reason == "length"

        # Rule 1 asks for the sentinel alone; the model sometimes explains first. Anywhere in the reply counts.
        if INSUFFICIENT in reply.text:
            return GeneratedAnswer(**base, status="insufficient_context", answer=None, citations=[], abstention=None,
                                   notes=prompt.notes, external_dependencies=[], checks=AnswerChecks(truncated=truncated),
                                   generator=generator, context_chunk_ids=context_ids)

        text, follow_ups = split_follow_ups(reply.text)
        text, limits = split_limits(text)
        resolved = resolve(text, prompt.blocks)
        cited = {c.chunk_id for c in resolved.citations}
        cited_blocks = [block for block in prompt.blocks if block.chunk_id in cited]
        dependencies = sorted({ref for block in cited_blocks for ref in block.cross_references_external
                               if not any(h.fullmatch(" ".join(ref.split())) for h in self.held)})
        caveats = list(dict.fromkeys(self.caveats[b.statute] for b in cited_blocks if b.statute in self.caveats))
        checks = AnswerChecks(invalid_markers=resolved.invalid_markers, uncited_sentences=resolved.uncited_sentences,
                              provision_mentions=resolved.provision_mentions, truncated=truncated,
                              non_current_citations=_non_current(cited_blocks, cited),
                              award_rule_sentences=award_rule_sentences(resolved.answer, resolved.citations))
        return GeneratedAnswer(**base, status="answered", answer=resolved.answer, citations=resolved.citations,
                               abstention=None, notes=prompt.notes + caveats, external_dependencies=dependencies,
                               checks=checks, generator=generator, context_chunk_ids=context_ids, limits=limits,
                               follow_up_questions=follow_ups)
