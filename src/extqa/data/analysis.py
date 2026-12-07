"""Dataset analysis helpers used by ``scripts/eda.py`` (Lab 1 of the outline).

Everything here is a pure function of a list of :class:`QAExample` (and, for token statistics,
a :class:`WindowEncoder`), so it is easy to unit-test and to reuse in a notebook.
"""

from __future__ import annotations

import random
import re
from collections import Counter
from typing import Sequence

import numpy as np

from extqa.data.datasets import OffsetReport, QAExample, check_answer_offsets
from extqa.data.features import estimate_num_windows
from extqa.data.window_encoder import WindowEncoder

# --------------------------------------------------------------------------- #
# Length statistics
# --------------------------------------------------------------------------- #


def bucket_labels(edges: Sequence[int]) -> list[str]:
    """``[256, 512, 1024]`` -> ``["0-256", "257-512", "513-1024", ">1024"]``."""
    labels, lower = [], 0
    for edge in edges:
        labels.append(f"{lower}-{edge}")
        lower = edge + 1
    labels.append(f">{edges[-1]}")
    return labels


def length_histogram(values: Sequence[int], edges: Sequence[int]) -> dict[str, int]:
    """Count values per bucket (bucket upper bounds are inclusive)."""
    labels = bucket_labels(edges)
    counts = dict.fromkeys(labels, 0)
    for value in values:
        index = int(np.searchsorted(edges, value, side="left"))  # first edge >= value
        counts[labels[index]] += 1
    return counts


def describe_lengths(values: Sequence[int]) -> dict[str, float]:
    """Mean / median / percentiles / max of a list of lengths."""
    if len(values) == 0:
        return {"count": 0}
    array = np.asarray(values, dtype=np.float64)
    return {
        "count": int(array.size),
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "p90": float(np.percentile(array, 90)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "min": float(array.min()),
        "max": float(array.max()),
    }


# --------------------------------------------------------------------------- #
# Question types (rule based, Vietnamese)
# --------------------------------------------------------------------------- #

# Order matters: the first matching rule wins.
_QUESTION_RULES: list[tuple[str, re.Pattern]] = [
    ("quantity", re.compile(r"\b(bao nhiêu|mấy|bao lâu|bao xa)\b", re.IGNORECASE)),
    (
        "time",
        re.compile(
            r"\b(khi nào|năm nào|ngày nào|tháng nào|thời gian nào|lúc nào|bao giờ|vào năm)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "location",
        re.compile(
            r"\b(ở đâu|đâu|nơi nào|địa điểm nào|tỉnh nào|thành phố nào|nước nào|quốc gia nào)\b",
            re.IGNORECASE,
        ),
    ),
    ("reason", re.compile(r"\b(tại sao|vì sao|do đâu|nguyên nhân|lý do)\b", re.IGNORECASE)),
    (
        "manner",
        re.compile(r"\b(như thế nào|ra sao|thế nào|bằng cách nào|bằng cách)\b", re.IGNORECASE),
    ),
    ("person", re.compile(r"\b(ai|người nào|nhân vật nào|tác giả nào)\b", re.IGNORECASE)),
    ("what", re.compile(r"\b(gì|cái nào|nào|là)\b", re.IGNORECASE)),
]


def question_type(question: str) -> str:
    """Coarse question category: quantity, time, location, reason, manner, person, what, other."""
    for label, pattern in _QUESTION_RULES:
        if pattern.search(question):
            return label
    return "other"


# --------------------------------------------------------------------------- #
# Structure checks
# --------------------------------------------------------------------------- #


def answer_position_histogram(examples: Sequence[QAExample], bins: int = 10) -> dict:
    """Relative position of the (first) answer inside its context, in ``bins`` equal parts."""
    relative = [
        example.answers[0].start / max(1, len(example.context))
        for example in examples
        if example.answers and not example.is_impossible
    ]
    if not relative:
        return {"count": 0, "histogram": [], "mean": None}
    histogram, _ = np.histogram(relative, bins=bins, range=(0.0, 1.0))
    return {
        "count": len(relative),
        "histogram": histogram.tolist(),
        "mean": float(np.mean(relative)),
    }


def check_offsets(examples: Sequence[QAExample]) -> dict:
    """How many answers satisfy ``context[start:start+len(text)] == text``."""
    report = OffsetReport()
    mismatched_ids: list[str] = []
    for example in examples:
        _, single = check_answer_offsets(example, repair=True)
        report.total_answers += single.total_answers
        report.exact += single.exact
        report.repaired += single.repaired
        report.unfixable += single.unfixable
        if single.repaired or single.unfixable:
            mismatched_ids.append(example.id)
    return {
        "answers": report.total_answers,
        "exact": report.exact,
        "start_mismatch_but_text_found": report.repaired,
        "text_not_found": report.unfixable,
        "examples_with_problems": len(mismatched_ids),
        "first_problem_ids": mismatched_ids[:10],
    }


def duplicate_stats(examples: Sequence[QAExample]) -> dict:
    """Duplicate ids and duplicate (question, context) pairs inside one split."""
    ids = Counter(example.id for example in examples)
    pairs = Counter((example.question, example.context) for example in examples)
    return {
        "duplicate_ids": sum(count - 1 for count in ids.values() if count > 1),
        "duplicate_question_context_pairs": sum(count - 1 for count in pairs.values() if count > 1),
    }


def split_overlap(first: Sequence[QAExample], second: Sequence[QAExample]) -> dict:
    """Leakage check between two splits: shared ids, titles, contexts and questions."""

    def shared(getter) -> int:
        return len({getter(e) for e in first} & {getter(e) for e in second})

    return {
        "shared_ids": shared(lambda e: e.id),
        "shared_titles": shared(lambda e: e.title) if any(e.title for e in first) else None,
        "shared_contexts": shared(lambda e: e.context),
        "shared_questions": shared(lambda e: e.question),
    }


def basic_stats(examples: Sequence[QAExample]) -> dict:
    """Counts that do not depend on a tokenizer."""
    contexts = {example.context for example in examples}
    impossible = sum(example.is_impossible for example in examples)
    types = Counter(question_type(example.question) for example in examples)
    return {
        "examples": len(examples),
        "unique_contexts": len(contexts),
        "unique_titles": len({example.title for example in examples}),
        "impossible": impossible,
        "impossible_ratio": impossible / max(1, len(examples)),
        "questions_per_context": len(examples) / max(1, len(contexts)),
        "question_types": dict(types.most_common()),
        "context_words": describe_lengths([len(context.split()) for context in contexts]),
        "question_words": describe_lengths([len(example.question.split()) for example in examples]),
        "answer_words": describe_lengths(
            [len(example.answers[0].text.split()) for example in examples if example.answers]
        ),
        "answer_position": answer_position_histogram(examples),
        "offset_check": check_offsets(examples),
        "duplicates": duplicate_stats(examples),
    }


# --------------------------------------------------------------------------- #
# Tokenizer-dependent statistics
# --------------------------------------------------------------------------- #


def token_stats(
    examples: Sequence[QAExample],
    encoder: WindowEncoder,
    length_buckets: Sequence[int],
    window_sizes: Sequence[int],
    stride: int,
    max_unique_contexts: int | None = None,
    coverage_sample: int = 2000,
    seed: int = 0,
) -> dict:
    """Token-level statistics of a split for one tokenizer.

    Reported (all per tokenizer):

    * context / question / answer length in tokens, and the context length histogram over the
      buckets of the outline (0-256, 257-512, ...),
    * **fragmentation**: tokens per whitespace word (higher = the tokenizer splits words more),
    * for every window size ``W``: share of answers still inside the first window
      (**truncation coverage**) and the mean number of sliding windows with the given stride.

    Args:
        max_unique_contexts: Sample at most this many distinct contexts (for slow tokenizers).
        coverage_sample: Number of answerable examples used for the truncation-coverage check.
    """
    rng = random.Random(seed)

    unique_contexts = sorted({example.context for example in examples})
    sampled = False
    if max_unique_contexts is not None and len(unique_contexts) > max_unique_contexts:
        unique_contexts = rng.sample(unique_contexts, max_unique_contexts)
        sampled = True

    context_tokens = [encoder.count_tokens(context) for context in unique_contexts]
    words = sum(len(context.split()) for context in unique_contexts)
    fragmentation = sum(context_tokens) / max(1, words)

    question_tokens = [encoder.count_tokens(example.question) for example in examples]
    answer_tokens = [
        encoder.count_tokens(example.answers[0].text)
        for example in examples
        if example.answers and not example.is_impossible
    ]

    result: dict = {
        "context_tokens": describe_lengths(context_tokens),
        "context_length_histogram": length_histogram(context_tokens, length_buckets),
        "contexts_sampled": sampled,
        "question_tokens": describe_lengths(question_tokens),
        "answer_tokens": describe_lengths(answer_tokens),
        "tokens_per_word": fragmentation,
    }

    # Truncation coverage and window counts on a deterministic sample of answerable examples.
    answerable = [e for e in examples if e.answers and not e.is_impossible]
    if len(answerable) > coverage_sample:
        answerable = rng.sample(answerable, coverage_sample)
    answerable.sort(key=lambda e: e.context)  # same context together -> tokenizer caches help

    token_counts = dict(zip(unique_contexts, context_tokens))  # avoid re-tokenising long contexts
    per_window: dict[str, dict[str, float]] = {}
    for size in window_sizes:
        inside, windows = 0, []
        for example in answerable:
            first = encoder.encode_windows(
                example.question, example.context, size, stride, first_window_only=True
            )[0]
            start, end = first.char_span
            inside += any(start <= a.start and a.end <= end for a in example.answers)

            room = encoder.context_room(example.question, size)
            if example.context not in token_counts:
                token_counts[example.context] = encoder.count_tokens(example.context)
            total = token_counts[example.context]
            windows.append(estimate_num_windows(total, room, stride) if room > stride else 1)

        count = max(1, len(answerable))
        per_window[str(size)] = {
            "truncation_answer_coverage_pct": 100.0 * inside / count,
            "mean_windows_with_stride": float(np.mean(windows)) if windows else 0.0,
            "examples_checked": len(answerable),
        }
    result["window_sizes"] = per_window
    result["stride"] = stride
    return result
