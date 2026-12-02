"""Dataset filters: answerability, near-duplicates, lexical-overlap difficulty."""

from __future__ import annotations

from ragnostic.evaluate.judge import judge_correct
from ragnostic.llm.base import LLMClient, LLMRequest, complete_json
from ragnostic.llm.fake import GENERIC
from ragnostic.models import Difficulty, QAItem
from ragnostic.text import jaccard
from ragnostic.tokenize import content_words

ANSWER_FROM_QUOTE_SYSTEM = (
    "Answer the question using only the quoted passage. Reply with a short answer. "
    "Return JSON with a single key `answer`."
)
ANSWER_SCHEMA = {
    "type": "object",
    "properties": {"answer": {"type": "string"}},
    "required": ["answer"],
    "additionalProperties": False,
}


def lexical_overlap(question: str, evidence: str) -> float:
    """Share of the question's distinctive words that appear verbatim in the evidence."""
    q = {w for w in content_words(question) if w not in GENERIC}
    if not q:
        return 0.0
    return len(q & set(content_words(evidence))) / len(q)


def difficulty(question: str, evidence: str) -> Difficulty:
    """High lexical overlap means BM25 will find it trivially, so it's 'easy'."""
    overlap = lexical_overlap(question, evidence)
    if overlap >= 0.75:
        return "easy"
    if overlap >= 0.4:
        return "medium"
    return "hard"


def is_answerable_from_quote(
    llm: LLMClient, question: str, quote: str, reference: str, model: str = ""
) -> bool:
    """A second LLM call must answer correctly from the quote alone."""
    out = complete_json(
        llm,
        LLMRequest(
            task="answerable_check",
            system=ANSWER_FROM_QUOTE_SYSTEM,
            prompt=f"Passage:\n{quote}\n\nQuestion: {question}",
            payload={"question": question, "quote": quote},
            model=model,
            max_tokens=300,
            json_schema=ANSWER_SCHEMA,
        ),
    )
    verdict = judge_correct(llm, question, reference, str(out.get("answer", "")), model)
    return verdict["correct"] is True


def dedupe(items: list[QAItem], threshold: float = 0.8) -> tuple[list[QAItem], int]:
    """Drop items whose question has token Jaccard > threshold with an earlier one."""
    kept: list[QAItem] = []
    dropped = 0
    for item in items:
        if any(jaccard(item.question, k.question) > threshold for k in kept):
            dropped += 1
            continue
        kept.append(item)
    return kept, dropped
