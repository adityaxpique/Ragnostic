"""Deterministic, template-based stand-in for an LLM.

Each task mirrors a real prompt in the codebase. Outputs are modest in quality but
always valid (quotes are real substrings) and fully deterministic given the payload.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable
from typing import Any

from ragnostic.llm.base import LLMRequest
from ragnostic.text import sentence_spans, token_f1
from ragnostic.tokenize import content_words

IDK = "I don't know."

# Words that templates add to questions; they never count as evidence of overlap.
GENERIC = frozenset(
    [
        "according",
        "handbook",
        "northwind",
        "policy",
        "policies",
        "say",
        "says",
        "rule",
        "rules",
        "limit",
        "figure",
        "number",
        "given",
        "apply",
        "applies",
        "applied",
        "company",
        "team",
        "describe",
        "described",
        "regarding",
        "what",
        "which",
        "needed",
        "required",
        "much",
        "long",
        "many",
    ]
)

# Paraphrase table: used to make some questions lexically distant from their evidence,
# so that "hard" items exist and dense/sparse retrievers fail differently.
SYNONYMS: dict[str, str] = {
    "employee": "staff member",
    "employees": "staff",
    "manager": "supervisor",
    "managers": "supervisors",
    "approval": "sign-off",
    "approve": "sign off on",
    "refund": "reimbursement",
    "refunds": "reimbursements",
    "customer": "client",
    "customers": "clients",
    "shipment": "consignment",
    "shipments": "consignments",
    "vehicle": "truck",
    "vehicles": "trucks",
    "driver": "operator",
    "drivers": "operators",
    "warehouse": "depot",
    "warehouses": "depots",
    "request": "application",
    "requests": "applications",
    "days": "calendar days",
    "hours": "hrs",
    "payment": "remittance",
    "invoice": "bill",
    "invoices": "bills",
    "damaged": "broken",
    "damage": "breakage",
    "incident": "event",
    "incidents": "events",
    "training": "instruction",
    "leave": "time off",
    "travel": "trips",
    "expense": "cost",
    "expenses": "costs",
    "delivery": "drop-off",
    "deliveries": "drop-offs",
    "maximum": "upper bound",
    "minimum": "lower bound",
    "report": "notify",
    "reported": "notified",
    "required": "mandatory",
    "must": "has to",
    "within": "inside",
    "security": "safety",
    "password": "passphrase",
    "laptop": "notebook computer",
    "temperature": "thermal reading",
    "overtime": "extra hours",
    "contract": "agreement",
    "carrier": "haulier",
    "carriers": "hauliers",
    "pallet": "skid",
    "pallets": "skids",
}

NUMBER_TEMPLATES = (
    "What limit or figure does the handbook give for {phrase}?",
    "According to the handbook, how much or how long applies to {phrase}?",
    "What number is specified for {phrase}?",
    "What is the rule on {phrase}, and what figure applies?",
)
PLAIN_TEMPLATES = (
    "What does the handbook say about {phrase}?",
    "What is Northwind's rule on {phrase}?",
    "How does the policy describe {phrase}?",
    "Which requirement applies to {phrase}?",
)
UNANSWERABLE_TEMPLATES = (
    "What is Northwind's policy on {topic}?",
    "How does the handbook handle {topic}?",
    "What does Northwind require for {topic}?",
)


def _rng(payload: dict[str, Any]) -> random.Random:
    return random.Random(int(payload.get("seed", 0)))


def _keyword_score(word: str, original: str) -> float:
    score = len(word) / 4.0
    if original[:1].isupper():
        score += 2.0
    return score


def _phrase(sentence: str, rng: random.Random, paraphrase: float) -> str:
    """Pick 3-5 salient content words from the sentence and maybe paraphrase them."""
    originals = re.findall(r"[A-Za-z][A-Za-z\-]+", sentence)
    seen: dict[str, str] = {}
    for orig in originals:
        low = orig.lower()
        if low in seen or low in GENERIC or low not in set(content_words(orig)):
            continue
        seen[low] = orig
    if not seen:
        return "this topic"
    ranked = sorted(seen, key=lambda w: -_keyword_score(w, seen[w]))
    n = min(len(ranked), rng.randint(3, 5))
    chosen = [w for w in seen if w in ranked[:n]]  # keep sentence order
    words = []
    for w in chosen:
        if w in SYNONYMS and rng.random() < paraphrase:
            words.append(SYNONYMS[w])
        else:
            words.append(seen[w] if seen[w][:1].isupper() and seen[w].lower() != w else w)
    return " ".join(words)


def _candidate_sentences(passage: str) -> list[str]:
    out = []
    for s, e in sentence_spans(passage):
        sent = passage[s:e]
        if sent.lstrip().startswith("#") or set(sent) <= set("|-: "):
            continue
        if not 30 <= len(sent) <= 450 or len(content_words(sent)) < 4:
            continue
        out.append(sent)
    return out


def _is_informative(sentence: str) -> bool:
    return bool(re.search(r"\d", sentence)) or bool(re.search(r"\s[A-Z][a-z]+", sentence))


def make_question(sentence: str, rng: random.Random, paraphrase: float = 0.45) -> str:
    templates = NUMBER_TEMPLATES if re.search(r"\d", sentence) else PLAIN_TEMPLATES
    return rng.choice(templates).format(phrase=_phrase(sentence, rng, paraphrase))


def overlap_ratio(question: str, text: str) -> float:
    """Fraction of the question's distinctive words that appear in ``text``."""
    q = {w for w in content_words(question) if w not in GENERIC}
    if not q:
        return 0.0
    return len(q & set(content_words(text))) / len(q)


# --------------------------------------------------------------------------- task handlers


def _qa_single(p: dict[str, Any]) -> dict[str, Any]:
    rng = _rng(p)
    passage: str = p["passage"]
    sentences = _candidate_sentences(passage)
    if not sentences:
        return {"question": "", "answer": "", "supporting_quote": ""}
    informative = [s for s in sentences if _is_informative(s)] or sentences
    quote = rng.choice(informative)
    # Sometimes ground on two consecutive sentences: longer spans stress chunk boundaries.
    idx = sentences.index(quote)
    if rng.random() < float(p.get("long_span_rate", 0.25)) and idx + 1 < len(sentences):
        nxt = sentences[idx + 1]
        a, b = passage.find(quote), passage.find(nxt)
        if 0 <= a < b:
            quote = passage[a : b + len(nxt)]
    question = make_question(quote, rng, float(p.get("paraphrase", 0.45)))
    return {"question": question, "answer": quote, "supporting_quote": quote}


def _qa_multi_hop(p: dict[str, Any]) -> dict[str, Any]:
    rng = _rng(p)
    a = _qa_single({**p, "passage": p["passage_a"], "long_span_rate": 0.0})
    b = _qa_single({**p, "passage": p["passage_b"], "long_span_rate": 0.0, "seed": rng.random()})
    if not a["question"] or not b["question"]:
        return {"question": "", "answer": "", "supporting_quotes": []}
    q2 = b["question"][0].lower() + b["question"][1:]
    question = f"{a['question'].rstrip('?')}; and {q2}"
    return {
        "question": question,
        "answer": f"{a['answer']} {b['answer']}",
        "supporting_quotes": [a["supporting_quote"], b["supporting_quote"]],
    }


def _qa_unanswerable(p: dict[str, Any]) -> dict[str, Any]:
    rng = _rng(p)
    return {"question": rng.choice(UNANSWERABLE_TEMPLATES).format(topic=p["topic"])}


def _answerable_check(p: dict[str, Any]) -> dict[str, Any]:
    # Answer from the quote alone: the best-matching sentence of the quote.
    answer = _extract_answer(p["question"], [p["quote"]], threshold=0.0)
    return {"answer": answer}


def _unanswerable_check(p: dict[str, Any]) -> dict[str, Any]:
    best = max((overlap_ratio(p["question"], t) for t in p.get("passages", [])), default=0.0)
    return {"answerable": best >= 0.75, "confidence": round(best, 3)}


def _extract_answer(question: str, context: list[str], threshold: float) -> str:
    best, best_score = "", -1.0
    for chunk in context:
        for s, e in sentence_spans(chunk):
            sent = chunk[s:e]
            score = overlap_ratio(question, sent)
            if score > best_score:
                best, best_score = sent, score
    return best if best and best_score >= threshold else IDK


def _answer(p: dict[str, Any]) -> str:
    return _extract_answer(p["question"], p.get("context", []), float(p.get("threshold", 0.4)))


def _judge_correct(p: dict[str, Any]) -> dict[str, Any]:
    answer, reference = p["answer"], p.get("reference") or ""
    if is_abstention(answer):
        return {"correct": False, "evidence": "", "reason": "abstained"}
    f1 = token_f1(answer, reference)
    return {"correct": f1 >= 0.5, "evidence": "", "reason": f"token F1 {f1:.2f}"}


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def _judge_faithful(p: dict[str, Any]) -> dict[str, Any]:
    if is_abstention(p["answer"]):
        return {"faithful": True, "unsupported": [], "evidence": []}
    context = _norm(" ".join(p.get("context", [])))
    unsupported = []
    evidence = []
    for s, e in sentence_spans(p["answer"]):
        sent = p["answer"][s:e]
        if _norm(sent) in context:
            evidence.append(sent)
        else:
            unsupported.append(sent)
    return {"faithful": not unsupported, "unsupported": unsupported, "evidence": evidence}


def is_abstention(answer: str | None) -> bool:
    if not answer:
        return True
    a = answer.strip().lower()
    return a.startswith("i don't know") or a.startswith("i do not know")


HANDLERS: dict[str, Callable[[dict[str, Any]], Any]] = {
    "qa_single": _qa_single,
    "qa_multi_hop": _qa_multi_hop,
    "qa_unanswerable": _qa_unanswerable,
    "answerable_check": _answerable_check,
    "unanswerable_check": _unanswerable_check,
    "answer": _answer,
    "judge_correct": _judge_correct,
    "judge_faithful": _judge_faithful,
}


class FakeLLM:
    """Deterministic offline LLM. Dispatches on ``request.task``."""

    name = "fake"

    def __init__(self) -> None:
        self.calls = 0

    def complete(self, request: LLMRequest) -> str:
        handler = HANDLERS.get(request.task)
        if handler is None:
            raise ValueError(f"FakeLLM has no handler for task {request.task!r}")
        self.calls += 1
        out = handler(request.payload)
        return out if isinstance(out, str) else json.dumps(out)
