"""High-level question answering for the command line and the web demo.

``QAService`` hides pipelines, windows and thresholds behind one call::

    service = QAService(load_bundle("export/", device="auto"))
    result = service.answer("Thủ đô của Việt Nam là gì?", document_text, strategy="sliding_window")
    print(result.text, result.source_snippet)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from extqa.config import DecodingConfig, StrategyConfig
from extqa.inference.bundle import Bundle
from extqa.inference.pipeline import LongDocQAPipeline, Prediction

# User-facing strategy names -> (pipeline kind, retriever)
STRATEGIES = {
    "truncation": ("truncation", "bm25"),
    "sliding_window": ("sliding_window", "bm25"),
    "bm25_top_k": ("retrieve", "bm25"),
    "full": ("full", "bm25"),
}

_SENTENCE_BREAK = re.compile(r"(?<=[.!?\n])\s+")


@dataclass
class AnswerResult:
    """What the user sees."""

    text: str  # "" when the system decides there is no answer
    abstained: bool
    best_text: str  # best span even if abstained (useful for debugging)
    score: float
    char_start: int
    char_end: int
    source_snippet: str  # the sentence(s) of the document that contain the answer
    snippet_answer_start: int  # where the answer sits inside source_snippet
    snippet_answer_end: int
    windows_read: int
    windows_total: int
    latency_ms: float
    strategy: str
    prediction: Prediction


def extract_source_snippet(
    context: str, start: int, end: int, max_chars: int = 600
) -> tuple[str, int, int]:
    """Sentence-level evidence around the span ``[start, end)``.

    Returns ``(snippet, answer_start_in_snippet, answer_end_in_snippet)``.
    """
    boundaries = [0] + [match.end() for match in _SENTENCE_BREAK.finditer(context)] + [len(context)]
    left = max(b for b in boundaries if b <= start)
    right = min(b for b in boundaries if b >= end)

    # Keep very long "sentences" (transcripts without punctuation) readable.
    if right - left > max_chars:
        left = max(left, start - max_chars // 2)
        right = min(right, end + max_chars // 2)
    raw = context[left:right]
    leading = len(raw) - len(raw.lstrip())
    return raw.strip(), start - left - leading, end - left - leading


class QAService:
    """Answers questions with a loaded bundle, caching one pipeline per strategy setting."""

    def __init__(self, bundle: Bundle, forward_batch_size: int = 8) -> None:
        self.bundle = bundle
        self.forward_batch_size = forward_batch_size
        self._pipelines: dict[tuple, LongDocQAPipeline] = {}

    def _pipeline(
        self, strategy: str, max_length: int, stride: int, top_k: int
    ) -> LongDocQAPipeline:
        if strategy not in STRATEGIES:
            raise ValueError(f"Unknown strategy {strategy!r}; choose from {sorted(STRATEGIES)}")
        key = (strategy, max_length, stride, top_k)
        if key not in self._pipelines:
            kind, retriever = STRATEGIES[strategy]
            meta = self.bundle.meta
            self._pipelines[key] = LongDocQAPipeline(
                self.bundle.model,
                self.bundle.encoder,
                StrategyConfig(
                    name=strategy,
                    kind=kind,
                    max_length=max_length,
                    stride=stride,
                    top_k=top_k,
                    retriever=retriever,
                ),
                DecodingConfig(max_answer_length=meta.max_answer_length, n_best=meta.n_best),
                self.bundle.device,
                autocast_dtype=self.bundle.autocast_dtype,
                forward_batch_size=self.forward_batch_size,
                global_attention_on_question=meta.global_attention_on_question,
            )
        return self._pipelines[key]

    def answer(
        self,
        question: str,
        context: str,
        strategy: str = "sliding_window",
        max_length: int | None = None,
        stride: int | None = None,
        top_k: int = 3,
        use_null_threshold: bool = True,
    ) -> AnswerResult:
        """Extract the answer to ``question`` from ``context``.

        Args:
            strategy: ``truncation``, ``sliding_window``, ``bm25_top_k`` or ``full``.
            max_length / stride: Window size and overlap; default to the training values
                (``full`` defaults to the longest input the model supports).
            top_k: Number of windows read by ``bm25_top_k``.
            use_null_threshold: Answer "no answer" when the tuned threshold says so (only for
                models trained with unanswerable questions).
        """
        meta = self.bundle.meta
        if max_length is None:
            max_length = (
                self.bundle.model.max_sequence_length if strategy == "full" else meta.max_length
            )
        stride = meta.stride if stride is None else stride
        max_length = min(max_length, self.bundle.model.max_sequence_length)

        pipeline = self._pipeline(strategy, max_length, stride, top_k)
        prediction = pipeline.answer(question, context)

        threshold = meta.null_threshold if (use_null_threshold and meta.use_no_answer) else None
        text = prediction.final_text(threshold)

        snippet, snippet_start, snippet_end = ("", 0, 0)
        if prediction.best_text:
            snippet, snippet_start, snippet_end = extract_source_snippet(
                context, prediction.char_start, prediction.char_end
            )

        return AnswerResult(
            text=text,
            abstained=(text == "" and prediction.best_text != ""),
            best_text=prediction.best_text,
            score=prediction.score,
            char_start=prediction.char_start,
            char_end=prediction.char_end,
            source_snippet=snippet,
            snippet_answer_start=snippet_start,
            snippet_answer_end=snippet_end,
            windows_read=prediction.n_windows_read,
            windows_total=prediction.n_windows_total,
            latency_ms=prediction.timings_ms.get("total", 0.0),
            strategy=strategy,
            prediction=prediction,
        )
