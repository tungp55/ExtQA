"""ViQuAD-Long: a controlled long-context benchmark built from short ViQuAD paragraphs.

Idea (Lab 3 of the outline)
---------------------------
Take a ViQuAD question with its evidence paragraph and surround that paragraph with
*distractor* paragraphs from **other articles** until the context reaches a target length
(512 / 1k / 2k / 4k tokens). The gold paragraph is placed at the **start**, **middle** or
**end** of the new context. Question and answer never change, so any change in accuracy is due
to context length, answer position or distractors, not to the question.

Controls
--------
* Same question set at every length and position (examples whose gold paragraph is too long
  for the smallest target are dropped once, for all settings).
* For one question and one target length, the *same distractor segments in the same order* are
  used for all three positions; only the position of the gold paragraph changes.
* Distractors come from other articles (different ``title``) and never contain any gold answer
  string, so no second valid answer is created.
* ``random`` mode samples distractors uniformly; ``hard`` mode ranks the pool with BM25 against
  the question, so distractors are topically similar but answer-free.
* Fully deterministic: every random choice is seeded from ``(seed, question id)``.
* ``max_questions`` keeps a **stratified sample across titles** (seeded), never the first N rows:
  the source files are sorted by article, so the first rows cover only a handful of titles and
  a title-level bootstrap would be meaningless. :func:`title_diagnostics` reports how many
  titles and questions per title the finished benchmark really has.
* Distractors can only come from the ``pool`` you pass in. Use the pool of the **same split** as
  the questions, so test distractors never come from training articles.
* ``answer_start`` is shifted accordingly and verified: ``context[start:start+len(text)] == text``.
"""

from __future__ import annotations

import logging
import random
import statistics
import unicodedata
from collections import Counter
from dataclasses import dataclass, field
from typing import Callable, Sequence

from extqa.data.datasets import Answer, QAExample
from extqa.data.splits import ALLOCATIONS, stratified_sample_units
from extqa.inference.retriever import BM25Index, tokenize_for_retrieval

logger = logging.getLogger(__name__)

TokenCounter = Callable[[str], int]

POSITION_FRACTION = {
    "start": 0.0,
    "middle": 0.5,
    "end": 1.0,
}  # share of distractors BEFORE the gold
MIN_FRAGMENT_TOKENS = 16  # do not append a distractor fragment shorter than this


@dataclass
class _Paragraph:
    """A candidate distractor paragraph."""

    title: str
    text: str
    tokens: int
    folded: str  # lower-cased NFC text, used for the answer-free check


@dataclass
class BuildReport:
    """What happened while building (printed and stored in the manifest)."""

    source_examples: int = 0
    used_examples: int = 0
    skipped_not_answerable: int = 0
    skipped_gold_too_long: int = 0
    eligible_questions: int = 0  # answerable and gold paragraph short enough
    dropped_by_sampling: int = 0  # eligible but not drawn (max_questions)
    built_examples: int = 0
    short_contexts: int = 0  # distractor pool ran out before reaching the target
    pool_paragraphs: int = 0
    extra: dict = field(default_factory=dict)


def _fold(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def title_diagnostics(examples: Sequence[QAExample]) -> dict:
    """Coverage statistics of a question set or of a built benchmark.

    Questions are counted once however many variants (length x position) they have, using
    ``extra["source_id"]``. ``questions_per_title`` shows whether the titles are balanced.
    """
    questions: dict[str, str] = {}  # question id -> title
    for example in examples:
        questions.setdefault(example.question_key, example.title)
    per_title = Counter(questions.values())
    counts = sorted(per_title.values())
    stats = {
        "min": counts[0] if counts else 0,
        "max": counts[-1] if counts else 0,
        "mean": round(statistics.fmean(counts), 2) if counts else 0.0,
        "median": statistics.median(counts) if counts else 0,
    }
    return {
        "n_contexts": len(examples),
        "n_questions": len(questions),
        "n_titles": len(per_title),
        "questions_per_title": stats,
        "largest_title_share": round(counts[-1] / len(questions), 4) if counts else 0.0,
        "per_title": dict(sorted(per_title.items(), key=lambda kv: (-kv[1], str(kv[0])))),
    }


class ViQuADLongBuilder:
    """Builds the ViQuAD-Long benchmark (see module docstring)."""

    def __init__(
        self,
        count_tokens: TokenCounter,
        target_tokens: Sequence[int] = (512, 1024, 2048, 4096),
        positions: Sequence[str] = ("start", "middle", "end"),
        distractor_mode: str = "random",
        max_gold_tokens: int = 384,
        seed: int = 42,
        separator: str = "\n\n",
        max_questions: int | None = None,
        sample_allocation: str = "proportional",
    ) -> None:
        """
        Args:
            count_tokens: Function returning the number of tokens of a string (the tokenizer
                that defines what "512 tokens" means).
            target_tokens: Target context lengths in tokens.
            positions: Where the gold paragraph goes: ``start``, ``middle``, ``end``.
            distractor_mode: ``random`` or ``hard`` (BM25-ranked, topically close).
            max_gold_tokens: Source examples whose gold paragraph is longer are skipped.
            seed: Seed for all random choices.
            separator: String placed between paragraphs.
            max_questions: Keep only this many questions (``None`` = all eligible ones), drawn
                stratified by title with ``seed``; counted after the answerable / gold-length
                filters, so you get exactly this many when enough are eligible.
            sample_allocation: ``proportional`` (title distribution of the source) or ``equal``
                (the same number of questions per title where possible).
        """
        unknown = [p for p in positions if p not in POSITION_FRACTION]
        if unknown:
            raise ValueError(f"Unknown positions {unknown}; use {sorted(POSITION_FRACTION)}")
        if distractor_mode not in ("random", "hard"):
            raise ValueError("distractor_mode must be 'random' or 'hard'")
        if max_gold_tokens >= min(target_tokens):
            raise ValueError("max_gold_tokens must be smaller than the smallest target length")
        if sample_allocation not in ALLOCATIONS:
            raise ValueError(f"sample_allocation must be one of {ALLOCATIONS}")
        if max_questions is not None and max_questions < 1:
            raise ValueError("max_questions must be >= 1 (or None for all questions)")

        self.count_tokens = count_tokens
        self.target_tokens = sorted(target_tokens)
        self.positions = list(positions)
        self.distractor_mode = distractor_mode
        self.max_gold_tokens = max_gold_tokens
        self.seed = seed
        self.separator = separator
        self.max_questions = max_questions
        self.sample_allocation = sample_allocation
        self.report = BuildReport()

    # ------------------------------------------------------------------ public

    def build(
        self, examples: Sequence[QAExample], pool: Sequence[QAExample] | None = None
    ) -> list[QAExample]:
        """Create the long-context examples.

        Args:
            examples: Source questions (answerable ones are used).
            pool: Examples whose contexts may serve as distractors. Defaults to ``examples``.
        """
        report = self.report = BuildReport(source_examples=len(examples))
        paragraphs = self._collect_paragraphs(pool if pool is not None else examples)
        report.pool_paragraphs = len(paragraphs)
        index = self._build_bm25(paragraphs) if self.distractor_mode == "hard" else None

        eligible = self._select_questions(examples)

        built: list[QAExample] = []
        for example, gold_tokens in eligible:
            report.used_examples += 1
            candidates = self._candidate_order(example, paragraphs, index)
            for target in self.target_tokens:
                built.extend(
                    self._build_for_target(example, gold_tokens, target, candidates, paragraphs)
                )

        report.built_examples = len(built)
        logger.info("ViQuAD-Long built: %s", report)
        return built

    # ------------------------------------------------------------------ questions

    def _select_questions(self, examples: Sequence[QAExample]) -> list[tuple[QAExample, int]]:
        """Answerable questions whose gold paragraph fits, then the stratified sample of them.

        Returns ``(example, gold_tokens)``. When a sample is drawn the order is a seeded shuffle,
        so even a prefix of the output file is spread over titles.
        """
        report = self.report
        eligible: list[tuple[QAExample, int]] = []
        token_cache: dict[str, int] = {}
        for example in examples:
            if example.is_impossible or not example.answers:
                report.skipped_not_answerable += 1
                continue
            if example.context not in token_cache:
                token_cache[example.context] = self.count_tokens(example.context)
            gold_tokens = token_cache[example.context]
            if gold_tokens > self.max_gold_tokens:
                report.skipped_gold_too_long += 1
                continue
            eligible.append((example, gold_tokens))

        report.eligible_questions = len(eligible)
        if self.max_questions is None or len(eligible) <= self.max_questions:
            return eligible

        tokens_by_id = {example.id: tokens for example, tokens in eligible}
        sample = stratified_sample_units(
            [example for example, _ in eligible],
            self.max_questions,
            seed=self.seed,
            stratum_key=lambda example: example.title or "<no title>",
            unit_key=lambda example: example.id,
            allocation=self.sample_allocation,
        )
        report.dropped_by_sampling = len(eligible) - len(sample)
        return [(example, tokens_by_id[example.id]) for example in sample]

    # ------------------------------------------------------------------ pool

    def _collect_paragraphs(self, pool: Sequence[QAExample]) -> list[_Paragraph]:
        """Unique contexts of the pool, with token counts (counted once)."""
        seen: dict[str, _Paragraph] = {}
        for example in pool:
            if example.context not in seen:
                seen[example.context] = _Paragraph(
                    title=example.title,
                    text=example.context,
                    tokens=self.count_tokens(example.context),
                    folded=_fold(example.context),
                )
        return list(seen.values())

    @staticmethod
    def _build_bm25(paragraphs: Sequence[_Paragraph]) -> BM25Index:
        return BM25Index([tokenize_for_retrieval(paragraph.text) for paragraph in paragraphs])

    def _candidate_order(
        self, example: QAExample, paragraphs: Sequence[_Paragraph], index: BM25Index | None
    ) -> list[int]:
        """Distractor paragraph ids for one question, in the order they will be used.

        Only paragraphs from other articles that contain none of the gold answers are kept.
        """
        answer_texts = [_fold(answer.text) for answer in example.answers]

        if index is None:  # random mode
            order = list(range(len(paragraphs)))
            random.Random(f"{self.seed}:{example.id}").shuffle(order)
        else:  # hard mode: most similar to the question first (stable for ties)
            scores = index.scores(tokenize_for_retrieval(example.question))
            order = sorted(range(len(paragraphs)), key=lambda i: (-scores[i], i))

        return [
            i
            for i in order
            if paragraphs[i].title != example.title
            and not any(answer and answer in paragraphs[i].folded for answer in answer_texts)
        ]

    # ------------------------------------------------------------------ assembly

    def _build_for_target(
        self,
        example: QAExample,
        gold_tokens: int,
        target: int,
        candidates: list[int],
        paragraphs: Sequence[_Paragraph],
    ) -> list[QAExample]:
        budget = target - gold_tokens
        segments = self._distractor_segments(budget, candidates, paragraphs)
        segment_tokens = [tokens for _, tokens in segments]
        if sum(segment_tokens) < budget - MIN_FRAGMENT_TOKENS:
            self.report.short_contexts += 1

        results = []
        for position in self.positions:
            split = self._split_index(segment_tokens, POSITION_FRACTION[position])
            before = [text for text, _ in segments[:split]]
            after = [text for text, _ in segments[split:]]
            results.append(
                self._assemble(
                    example,
                    gold_tokens,
                    target,
                    position,
                    before,
                    after,
                    sum(segment_tokens),
                    len(segments),
                )
            )
        return results

    def _distractor_segments(
        self, budget: int, candidates: list[int], paragraphs: Sequence[_Paragraph]
    ) -> list[tuple[str, int]]:
        """Pick distractor texts totalling about ``budget`` tokens. Returns ``(text, tokens)``."""
        segments: list[tuple[str, int]] = []
        remaining = budget
        for paragraph_id in candidates:
            if remaining < MIN_FRAGMENT_TOKENS:
                break
            paragraph = paragraphs[paragraph_id]
            if paragraph.tokens <= remaining:
                segments.append((paragraph.text, paragraph.tokens))
                remaining -= paragraph.tokens
            else:
                fragment, tokens = self._truncate(paragraph.text, remaining)
                segments.append((fragment, tokens))
                remaining -= tokens
                break
        return segments

    def _truncate(self, text: str, max_tokens: int) -> tuple[str, int]:
        """Longest word-prefix of ``text`` with at most ``max_tokens`` tokens (binary search)."""
        words = text.split()
        low, high = 1, len(words)
        while low < high:
            middle = (low + high + 1) // 2
            if self.count_tokens(" ".join(words[:middle])) <= max_tokens:
                low = middle
            else:
                high = middle - 1
        fragment = " ".join(words[:low])
        return fragment, self.count_tokens(fragment)

    @staticmethod
    def _split_index(segment_tokens: Sequence[int], fraction_before: float) -> int:
        """Number of leading segments placed *before* the gold paragraph."""
        if fraction_before <= 0.0:
            return 0
        if fraction_before >= 1.0:
            return len(segment_tokens)

        wanted = fraction_before * sum(segment_tokens)
        best_split, best_gap, running = 0, abs(wanted), 0
        for position, tokens in enumerate(segment_tokens, start=1):
            running += tokens
            gap = abs(running - wanted)
            if gap < best_gap:
                best_split, best_gap = position, gap
        return best_split

    def _assemble(
        self,
        example: QAExample,
        gold_tokens: int,
        target: int,
        position: str,
        before: list[str],
        after: list[str],
        distractor_tokens: int,
        num_distractors: int,
    ) -> QAExample:
        """Join the pieces, shift the answer offsets and verify them."""
        prefix = self.separator.join(before) + (self.separator if before else "")
        suffix = (self.separator if after else "") + self.separator.join(after)
        context = prefix + example.context + suffix

        answers = [Answer(answer.text, answer.start + len(prefix)) for answer in example.answers]
        for answer in answers:
            if context[answer.start : answer.end] != answer.text:
                raise AssertionError(f"Offset check failed for {example.id} ({position}, {target})")

        gold_start = len(prefix)
        return QAExample(
            id=f"{example.id}__L{target}__{position}",
            title=example.title,
            context=context,
            question=example.question,
            answers=answers,
            is_impossible=False,
            extra={
                "source_id": example.id,
                "target_tokens": target,
                "approx_tokens": gold_tokens + distractor_tokens,
                "answer_position": position,
                "gold_paragraph_start": gold_start,
                "gold_paragraph_end": gold_start + len(example.context),
                "answer_relative_position": round(answers[0].start / max(1, len(context)), 4),
                "gold_tokens": gold_tokens,
                "num_distractors": num_distractors,
                "distractor_mode": self.distractor_mode,
            },
        )
