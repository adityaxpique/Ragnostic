"""Answer a question from the packed context (fake extractive or Claude)."""

from __future__ import annotations

from ragnostic.llm.base import LLMClient, LLMRequest

ANSWER_SYSTEM = (
    "You answer questions about a company's internal handbook using only the numbered "
    "context passages provided. Answer in one or two sentences, quoting figures exactly. "
    "If the passages do not contain the answer, reply exactly: I don't know."
)


def answer_request(question: str, context: list[str], model: str = "") -> LLMRequest:
    passages = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context))
    prompt = f"Context passages:\n\n{passages}\n\nQuestion: {question}"
    return LLMRequest(
        task="answer",
        system=ANSWER_SYSTEM,
        prompt=prompt,
        payload={"question": question, "context": context},
        model=model,
        max_tokens=400,
    )


def generate_answer(llm: LLMClient, question: str, context: list[str], model: str = "") -> str:
    return llm.complete(answer_request(question, context, model)).strip()
