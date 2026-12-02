"""Answer-correctness and faithfulness judges (Claude, or the deterministic fake).

Evidence quotes returned by the judge are verified as substrings of the text they claim
to quote. If a quote can't be found the verdict is *inconclusive* (``None``): we don't
trust a judgement whose evidence is made up.
"""

from __future__ import annotations

from typing import Any

from ragnostic.llm.base import LLMClient, LLMRequest, complete_json

CORRECT_SYSTEM = (
    "You grade answers to questions about a company handbook. Compare the candidate answer "
    "with the reference answer. The candidate is correct if it states the same key facts "
    "(figures, names, conditions) as the reference, even if worded differently, and does not "
    'contradict it. An answer of "I don\'t know" is never correct. Return JSON.'
)
CORRECT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "correct": {"type": "boolean"},
        "evidence": {
            "type": "string",
            "description": "Exact quote from the candidate answer that supports the verdict",
        },
        "reason": {"type": "string"},
    },
    "required": ["correct", "evidence", "reason"],
    "additionalProperties": False,
}

FAITHFUL_SYSTEM = (
    "You check whether an answer is fully supported by the given context passages. List any "
    "claim in the answer that the context does not support. For each supported claim, give "
    "an exact quote from the context as evidence. Return JSON."
)
FAITHFUL_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "faithful": {"type": "boolean"},
        "unsupported": {"type": "array", "items": {"type": "string"}},
        "evidence": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["faithful", "unsupported", "evidence"],
    "additionalProperties": False,
}


def _norm(s: str) -> str:
    return " ".join(s.split()).lower()


def judge_correct(
    llm: LLMClient, question: str, reference: str, answer: str, model: str = ""
) -> dict[str, Any]:
    prompt = f"Question: {question}\n\nReference answer: {reference}\n\nCandidate answer: {answer}"
    out = complete_json(
        llm,
        LLMRequest(
            task="judge_correct",
            system=CORRECT_SYSTEM,
            prompt=prompt,
            payload={"question": question, "reference": reference, "answer": answer},
            model=model,
            max_tokens=400,
            json_schema=CORRECT_SCHEMA,
        ),
    )
    evidence = str(out.get("evidence") or "")
    verdict: bool | None = bool(out.get("correct"))
    if evidence and _norm(evidence) not in _norm(answer):
        verdict = None  # evidence isn't really in the answer: inconclusive
    return {"correct": verdict, "reason": out.get("reason", ""), "evidence": evidence}


def judge_faithful(
    llm: LLMClient, answer: str, context: list[str], model: str = ""
) -> dict[str, Any]:
    passages = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context))
    out = complete_json(
        llm,
        LLMRequest(
            task="judge_faithful",
            system=FAITHFUL_SYSTEM,
            prompt=f"Context:\n\n{passages}\n\nAnswer to check: {answer}",
            payload={"answer": answer, "context": context},
            model=model,
            max_tokens=800,
            json_schema=FAITHFUL_SCHEMA,
        ),
    )
    joined = _norm(" ".join(context))
    evidence = [str(e) for e in out.get("evidence", [])]
    verdict: bool | None = bool(out.get("faithful"))
    if any(_norm(e) not in joined for e in evidence if e.strip()):
        verdict = None
    return {"faithful": verdict, "unsupported": out.get("unsupported", []), "evidence": evidence}
