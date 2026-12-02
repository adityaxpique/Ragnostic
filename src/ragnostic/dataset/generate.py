"""Generate a span-grounded QA set from a corpus with an LLM (or the deterministic fake).

Every gold answer is a *character span* found in the source document. A generated item
whose supporting quote can't be located verbatim (after whitespace normalisation) is
dropped and counted, never "fixed up".
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field
from typing import Any

from ragnostic.corpus import Corpus
from ragnostic.dataset.filters import dedupe, difficulty, is_answerable_from_quote
from ragnostic.llm.base import LLMClient, LLMRequest, complete_json
from ragnostic.models import Doc, QAItem, Span
from ragnostic.pipeline.bm25 import BM25, bm25_tokens
from ragnostic.pipeline.chunkers import markdown_sections, recursive_ranges
from ragnostic.text import find_quote

# Plausible topics a Northwind employee might ask about that the handbook does NOT cover.
ADJACENT_TOPICS = (
    "pet insurance for employees",
    "company cars for sales staff",
    "the employee share purchase plan",
    "sabbaticals for long-serving staff",
    "air freight to the United States",
    "shipping live animals",
    "customers paying in cryptocurrency",
    "sea container shipments to Asia",
    "drone deliveries",
    "tuition reimbursement for university degrees",
    "the dress code for office staff",
    "jury duty leave",
    "union membership fees",
    "the warehouse in Hamburg",
    "bicycle lease schemes",
    "annual medical check-ups for office staff",
    "customs clearance for shipments to the United Kingdom",
    "the bonus scheme for warehouse staff",
    "electric truck charging stations",
    "volunteering days",
    "employee referral bonuses",
    "maternity cover for contractors",
    "the staff discount on freight",
    "smoking areas at the Antwerp site",
)

SINGLE_SYSTEM = (
    "You write evaluation questions for a retrieval system over a company handbook. Given a "
    "passage, write one question an employee might realistically ask that the passage "
    "answers. Prefer questions about specific figures, deadlines, names or conditions. Use "
    "natural wording rather than copying phrases from the passage. Return JSON with "
    "`question`, `answer` (a short answer) and `supporting_quote` (an exact, contiguous "
    "quote from the passage, one or two sentences, that contains the answer)."
)
MULTI_SYSTEM = (
    "You write multi-hop evaluation questions. Given two passages from different documents, "
    "write one question that can only be answered by combining a fact from each passage. "
    "Return JSON with `question`, `answer` and `supporting_quotes` (a list of exactly two "
    "exact, contiguous quotes: the first from passage A, the second from passage B)."
)
UNANSWERABLE_SYSTEM = (
    "You write questions that a company handbook does NOT answer, to test whether a "
    "support bot abstains. Write one realistic employee question about the given topic. "
    "Return JSON with `question`."
)
UNANSWERABLE_CHECK_SYSTEM = (
    "Decide whether any of the passages answers the question. Return JSON with "
    "`answerable` (true if at least one passage contains the answer)."
)

SINGLE_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "supporting_quote": {"type": "string"},
    },
    "required": ["question", "answer", "supporting_quote"],
    "additionalProperties": False,
}
MULTI_SCHEMA = {
    "type": "object",
    "properties": {
        "question": {"type": "string"},
        "answer": {"type": "string"},
        "supporting_quotes": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["question", "answer", "supporting_quotes"],
    "additionalProperties": False,
}
QUESTION_SCHEMA = {
    "type": "object",
    "properties": {"question": {"type": "string"}},
    "required": ["question"],
    "additionalProperties": False,
}
CHECK_SCHEMA = {
    "type": "object",
    "properties": {"answerable": {"type": "boolean"}},
    "required": ["answerable"],
    "additionalProperties": False,
}


@dataclass
class Passage:
    doc_id: str
    start: int
    end: int
    text: str
    heading: str = ""


@dataclass
class GenStats:
    targets: dict[str, int]
    kept: Counter[str] = field(default_factory=Counter)
    dropped: Counter[str] = field(default_factory=Counter)
    llm_calls: int = 0


def make_passages(doc: Doc, max_chars: int = 900) -> list[Passage]:
    """~900-char windows over the document, each labelled with the heading path of the
    section it starts in. Windows may cross section boundaries, which lets multi-sentence
    gold spans (the ones that stress chunk boundaries) occur."""
    sections = markdown_sections(doc.text)
    out = []
    for ps, pe in recursive_ranges(doc.text, max_chars, 0, "chars"):
        if len(doc.text[ps:pe].strip()) < 80:
            continue
        heading = next((h for (s, e), h in sections if s <= ps < e), "")
        out.append(Passage(doc.doc_id, ps, pe, doc.text[ps:pe], heading))
    return out


def _span(doc: Doc, quote: str) -> Span | None:
    loc = find_quote(doc.text, quote)
    if loc is None:
        return None
    s, e = loc
    return Span(doc_id=doc.doc_id, start=s, end=e, text=doc.text[s:e])


class Generator:
    def __init__(
        self,
        corpus: Corpus,
        llm: LLMClient,
        seed: int = 7,
        model: str = "",
        verify_answerability: bool = True,
    ) -> None:
        self.corpus = corpus
        self.llm = llm
        self.model = model
        self.rng = random.Random(seed)
        self.verify = verify_answerability
        self.passages = [p for doc in corpus for p in make_passages(doc)]
        self.by_doc: dict[str, list[Passage]] = {}
        for p in self.passages:
            self.by_doc.setdefault(p.doc_id, []).append(p)
        self.bm25 = BM25().fit([bm25_tokens(p.text) for p in self.passages])

    def _call(
        self, task: str, system: str, prompt: str, payload: dict[str, Any], schema: dict
    ) -> dict:
        req = LLMRequest(
            task=task,
            system=system,
            prompt=prompt,
            payload=payload,
            model=self.model,
            max_tokens=600,
            json_schema=schema,
        )
        return complete_json(self.llm, req)

    # ------------------------------------------------------------------ item types

    def single(self, passage: Passage, stats: GenStats) -> QAItem | None:
        out = self._call(
            "qa_single",
            SINGLE_SYSTEM,
            f"Passage:\n{passage.text}",
            {
                "passage": passage.text,
                "heading": passage.heading,
                "seed": self.rng.randrange(10**9),
            },
            SINGLE_SCHEMA,
        )
        question, quote = out.get("question", "").strip(), out.get("supporting_quote", "")
        if not question:
            stats.dropped["empty_output"] += 1
            return None
        span = _span(self.corpus[passage.doc_id], quote)
        if span is None:
            stats.dropped["quote_not_found"] += 1
            return None
        answer = str(out.get("answer") or span.text)
        if self.verify and not is_answerable_from_quote(
            self.llm, question, span.text, answer, self.model
        ):
            stats.dropped["not_answerable_from_quote"] += 1
            return None
        return QAItem(
            id="",
            question=question,
            gold_spans=[span],
            reference_answer=answer,
            qtype="single",
            difficulty=difficulty(question, span.text),
            meta={"doc_ids": [span.doc_id]},
        )

    def multi_hop(self, a: Passage, stats: GenStats) -> QAItem | None:
        scores = self.bm25.scores(bm25_tokens(a.text))
        partners = [i for i in scores.argsort()[::-1][:30] if self.passages[i].doc_id != a.doc_id][
            :5
        ]
        if not partners:
            stats.dropped["no_partner_passage"] += 1
            return None
        b = self.passages[self.rng.choice(partners)]
        out = self._call(
            "qa_multi_hop",
            MULTI_SYSTEM,
            f"Passage A:\n{a.text}\n\nPassage B:\n{b.text}",
            {
                "passage_a": a.text,
                "passage_b": b.text,
                "heading_a": a.heading,
                "heading_b": b.heading,
                "seed": self.rng.randrange(10**9),
            },
            MULTI_SCHEMA,
        )
        quotes = out.get("supporting_quotes") or []
        question = out.get("question", "").strip()
        if not question or len(quotes) != 2:
            stats.dropped["empty_output"] += 1
            return None
        spans = [_span(self.corpus[a.doc_id], quotes[0]), _span(self.corpus[b.doc_id], quotes[1])]
        if any(s is None for s in spans):
            stats.dropped["quote_not_found"] += 1
            return None
        gold = [s for s in spans if s is not None]
        answer = str(out.get("answer") or " ".join(s.text for s in gold))
        evidence = " ".join(s.text for s in gold)
        if self.verify and not is_answerable_from_quote(
            self.llm, question, evidence, answer, self.model
        ):
            stats.dropped["not_answerable_from_quote"] += 1
            return None
        return QAItem(
            id="",
            question=question,
            gold_spans=gold,
            reference_answer=answer,
            qtype="multi_hop",
            difficulty=difficulty(question, evidence),
            meta={"doc_ids": [g.doc_id for g in gold]},
        )

    def unanswerable(self, topic: str, stats: GenStats) -> QAItem | None:
        out = self._call(
            "qa_unanswerable",
            UNANSWERABLE_SYSTEM,
            f"Topic: {topic}",
            {"topic": topic, "seed": self.rng.randrange(10**9)},
            QUESTION_SCHEMA,
        )
        question = out.get("question", "").strip()
        if not question:
            stats.dropped["empty_output"] += 1
            return None
        top = self.bm25.scores(bm25_tokens(question)).argsort()[::-1][:20]
        passages = [self.passages[i].text for i in top]
        # (a) none of the BM25 top-20 passages answers it, judged together;
        listing = "\n\n".join(f"[{i + 1}] {p}" for i, p in enumerate(passages))
        check = self._call(
            "unanswerable_check",
            UNANSWERABLE_CHECK_SYSTEM,
            f"Question: {question}\n\nPassages:\n\n{listing}",
            {"question": question, "passages": passages},
            CHECK_SCHEMA,
        )
        if check.get("answerable"):
            stats.dropped["unanswerable_but_answered_top20"] += 1
            return None
        # (b) and a yes/no check on each of the top-3 passages on its own.
        for p in passages[:3]:
            yes = self._call(
                "unanswerable_check",
                UNANSWERABLE_CHECK_SYSTEM,
                f"Question: {question}\n\nPassages:\n\n[1] {p}",
                {"question": question, "passages": [p]},
                CHECK_SCHEMA,
            )
            if yes.get("answerable"):
                stats.dropped["unanswerable_but_answered_yesno"] += 1
                return None
        return QAItem(
            id="",
            question=question,
            qtype="unanswerable",
            difficulty="medium",
            meta={"topic": topic},
        )

    # ------------------------------------------------------------------ driver

    def generate(self, n: int, mix: tuple[float, float, float]) -> tuple[list[QAItem], GenStats]:
        n_single = round(n * mix[0])
        n_multi = round(n * mix[1])
        n_unans = n - n_single - n_multi
        stats = GenStats(
            targets={"single": n_single, "multi_hop": n_multi, "unanswerable": n_unans}
        )
        calls_before = self.llm.calls

        doc_ids = sorted(self.by_doc)
        self.rng.shuffle(doc_ids)
        singles = self._collect(n_single, lambda i: self.single(self._passage(doc_ids, i), stats))
        multis = self._collect(
            n_multi, lambda i: self.multi_hop(self._passage(doc_ids, i + 7), stats)
        )
        topics = list(ADJACENT_TOPICS)
        self.rng.shuffle(topics)
        unans = self._collect(n_unans, lambda i: self.unanswerable(topics[i % len(topics)], stats))

        items, n_dupes = dedupe(singles + multis + unans)
        stats.dropped["near_duplicate"] += n_dupes
        for i, item in enumerate(items, 1):
            item.id = f"q{i:03d}"
            stats.kept[item.qtype] += 1
        stats.llm_calls = self.llm.calls - calls_before
        return items, stats

    def _passage(self, doc_ids: list[str], i: int) -> Passage:
        """Round-robin over documents (stratified), random passage within the document."""
        doc_passages = self.by_doc[doc_ids[i % len(doc_ids)]]
        return self.rng.choice(doc_passages)

    @staticmethod
    def _collect(target: int, make: Any, max_attempts_factor: int = 4) -> list[QAItem]:
        out: list[QAItem] = []
        attempt = 0
        while len(out) < target and attempt < target * max_attempts_factor:
            item = make(attempt)
            attempt += 1
            if item is not None and all(item.question != o.question for o in out):
                out.append(item)
        return out


def generate_dataset(
    corpus: Corpus,
    llm: LLMClient,
    n: int = 80,
    mix: tuple[float, float, float] = (0.6, 0.2, 0.2),
    seed: int = 7,
    model: str = "",
) -> tuple[list[QAItem], GenStats]:
    if abs(sum(mix) - 1.0) > 1e-6:
        raise ValueError("mix must sum to 1")
    return Generator(corpus, llm, seed=seed, model=model).generate(n, mix)
