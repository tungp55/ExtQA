"""Reading long documents: truncation, sliding window, retrieve-then-read, oracle, full.

:class:`LongDocQAPipeline` glues the pieces together::

    question + context
        │  WindowEncoder          (tokenise, cut into overlapping windows, keep char offsets)
        ▼
    windows ──strategy──> selected windows      all | first | top-K by BM25/dense | oracle
        │  SpanQAModel            (start/end logits for every selected window)
        ▼
    SpanDecoder                   (best span over windows, mapped to original characters)
        ▼
    Prediction                    (answer + coverage / latency bookkeeping)

The same trained checkpoint is used for every strategy, so strategies can be compared fairly
(experiments Lab 4 / Lab 5 of the outline).
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

import numpy as np
import torch

from extqa.config import DecodingConfig, StrategyConfig
from extqa.data.datasets import QAExample
from extqa.data.features import QACollator, QAFeature
from extqa.data.window_encoder import EncodedWindow, WindowEncoder
from extqa.inference.retriever import Retriever, build_retriever
from extqa.inference.span_decoder import DecodedAnswer, SpanDecoder, WindowLogits
from extqa.models.span_qa import SpanQAModel
from extqa.utils.runtime import synchronize

logger = logging.getLogger(__name__)

STRATEGY_KINDS = ("truncation", "sliding_window", "retrieve", "oracle", "full")


@dataclass
class Prediction:
    """Answer for one example plus everything needed to analyse it later.

    ``best_text`` is the best span *before* the no-answer decision; use :meth:`final_text`
    with a threshold to get the answer actually returned to the user.
    """

    example_id: str
    strategy_kind: str
    best_text: str
    score: float
    null_score: float
    null_diff: float
    char_start: int
    char_end: int
    window_char_span: tuple[int, int] | None  # context slice read when this span was found
    n_windows_total: int
    n_windows_read: int
    gold_in_read: bool | None  # gold span fully inside one of the windows the reader saw
    gold_in_any: bool | None  # gold span fully inside one window of the full chunking
    gold_rank: int | None  # rank (1 = best) of the first retrieved window containing the gold
    timings_ms: dict[str, float] = field(
        default_factory=dict
    )  # tokenize/retrieve/reader/decode/total

    def final_text(self, null_threshold: float | None) -> str:
        """Return ``""`` (no answer) if ``null_diff > threshold``, else the best span."""
        if null_threshold is not None and self.null_diff > null_threshold:
            return ""
        return self.best_text

    def to_dict(self) -> dict:
        data = asdict(self)
        # JSON cannot hold inf / nan reliably across tools.
        for key in ("score", "null_score", "null_diff"):
            if not np.isfinite(data[key]):
                data[key] = None
        return data


@dataclass
class _Work:
    """Intermediate state of one example while a batch is processed."""

    example: QAExample
    windows: list[EncodedWindow]
    selected: list[int]
    gold_in_any: bool | None
    gold_in_read: bool | None
    gold_rank: int | None
    timings_ms: dict[str, float]
    logits: list[WindowLogits] = field(default_factory=list)


class LongDocQAPipeline:
    """Answers questions over (possibly very long) contexts with a chosen strategy."""

    def __init__(
        self,
        model: SpanQAModel,
        encoder: WindowEncoder,
        strategy: StrategyConfig,
        decoding: DecodingConfig,
        device: torch.device,
        retriever: Retriever | None = None,
        autocast_dtype: torch.dtype | None = None,
        forward_batch_size: int = 16,
        global_attention_on_question: bool = False,
    ) -> None:
        if strategy.kind not in STRATEGY_KINDS:
            raise ValueError(
                f"Unknown strategy kind {strategy.kind!r}; choose from {STRATEGY_KINDS}"
            )
        if strategy.max_length > model.max_sequence_length:
            raise ValueError(
                f"Strategy {strategy.name!r} uses max_length={strategy.max_length} but the model supports "
                f"at most {model.max_sequence_length} tokens"
            )

        if global_attention_on_question:
            model.require_global_attention()

        self.model = model
        self.encoder = encoder
        self.strategy = strategy
        self.device = device
        self.autocast_dtype = autocast_dtype
        self.forward_batch_size = forward_batch_size
        self.decoder = SpanDecoder(decoding.max_answer_length, decoding.n_best)
        # Dense encoders take any length (multiple 1). Longformer / BigBird need a multiple of the
        # attention window / block size; logits are cut back to each window's true length below, so
        # the extra padding never reaches the decoder or the offsets.
        self.collator = QACollator(
            encoder.pad_token_id,
            pad_to_multiple_of=model.length_multiple,
            global_attention_on_question=global_attention_on_question,
        )

        if strategy.kind == "retrieve":
            self.retriever = retriever or build_retriever(
                strategy.retriever, strategy.dense_model, str(device)
            )
        else:
            self.retriever = None

    # ------------------------------------------------------------------ public API

    def answer(self, question: str, context: str) -> Prediction:
        """Answer one ad-hoc question (no gold answer; ``oracle`` is not available)."""
        example = QAExample(id="adhoc", title="", context=context, question=question)
        return self.predict([example], examples_per_batch=1)[0]

    def predict(
        self,
        examples: Sequence[QAExample],
        examples_per_batch: int = 1,
        progress: Iterable | None = None,
    ) -> list[Prediction]:
        """Run the strategy on many examples.

        Args:
            examples: Examples to answer. Gold answers (if present) are only used for the
                coverage / Recall@K bookkeeping and by the ``oracle`` strategy.
            examples_per_batch: How many examples share one reader pass. Use ``1`` to measure
                per-question latency; larger values are faster for plain evaluation.
            progress: Optional ``tqdm``-like callable wrapping a range, for progress bars.
        """
        was_training = self.model.training
        self.model.eval()
        predictions: list[Prediction] = []

        starts = range(0, len(examples), examples_per_batch)
        if progress is not None:
            starts = progress(starts)
        try:
            for begin in starts:
                batch = examples[begin : begin + examples_per_batch]
                predictions.extend(self._predict_batch(batch))
        finally:
            self.model.train(was_training)
        return predictions

    # ------------------------------------------------------------------ one batch

    def _predict_batch(self, batch: Sequence[QAExample]) -> list[Prediction]:
        work = [self._prepare(example) for example in batch]

        tick = time.perf_counter()
        self._run_reader(work)
        synchronize(self.device)
        reader_ms = (time.perf_counter() - tick) * 1000

        # The reader pass is shared by the whole batch; split its time by number of windows.
        total_windows = max(1, sum(len(item.selected) for item in work))

        predictions = []
        for item in work:
            item.timings_ms["reader"] = reader_ms * len(item.selected) / total_windows

            tick = time.perf_counter()
            decoded = self.decoder.decode(item.example.context, item.logits)
            item.timings_ms["decode"] = (time.perf_counter() - tick) * 1000

            item.timings_ms["total"] = sum(item.timings_ms.values())
            predictions.append(self._to_prediction(item, decoded))
        return predictions

    def _prepare(self, example: QAExample) -> _Work:
        """Tokenise into windows and choose which ones the reader will see."""
        strategy = self.strategy
        timings: dict[str, float] = {}

        tick = time.perf_counter()
        windows = self.encoder.encode_windows(
            example.question,
            example.context,
            strategy.max_length,
            strategy.stride,
            first_window_only=(strategy.kind == "truncation"),
        )
        timings["tokenize"] = (time.perf_counter() - tick) * 1000

        tick = time.perf_counter()
        selected, ranking = self._select_windows(example, windows)
        timings["retrieve"] = (time.perf_counter() - tick) * 1000

        gold_flags = [self._contains_gold(example, window) for window in windows]
        has_gold = not example.is_impossible and bool(example.answers)
        gold_in_any = any(gold_flags) if has_gold else None
        gold_in_read = any(gold_flags[index] for index in selected) if has_gold else None

        gold_rank = None
        if has_gold and strategy.kind == "retrieve":
            for rank, window_index in enumerate(ranking, start=1):
                if gold_flags[window_index]:
                    gold_rank = rank
                    break

        return _Work(
            example=example,
            windows=windows,
            selected=selected,
            gold_in_any=gold_in_any,
            gold_in_read=gold_in_read,
            gold_rank=gold_rank,
            timings_ms=timings,
        )

    # ------------------------------------------------------------------ strategies

    def _select_windows(
        self, example: QAExample, windows: list[EncodedWindow]
    ) -> tuple[list[int], list[int]]:
        """Return ``(windows to read, full ranking)``. The ranking is only filled for retrieval."""
        everything = list(range(len(windows)))
        kind = self.strategy.kind

        if kind in ("truncation", "sliding_window", "full"):
            return everything, []

        if kind == "retrieve":
            chunks = [example.context[slice(*window.char_span)] for window in windows]
            scores = self.retriever.score(example.question, chunks)
            ranking = [int(index) for index in np.argsort(-scores, kind="stable")]
            return ranking[: self.strategy.top_k], ranking

        # oracle: needs the gold answer
        return [self._oracle_window(example, windows)], []

    @staticmethod
    def _oracle_window(example: QAExample, windows: list[EncodedWindow]) -> int:
        """Window containing the gold span; else the one overlapping it most; else the first."""
        if example.is_impossible or not example.answers:
            return 0

        best_index, best_overlap = 0, -1
        for index, window in enumerate(windows):
            window_start, window_end = window.char_span
            for answer in example.answers:
                overlap = min(window_end, answer.end) - max(window_start, answer.start)
                if window_start <= answer.start and answer.end <= window_end:
                    return index  # fully inside
                if overlap > best_overlap:
                    best_index, best_overlap = index, overlap
        return best_index

    @staticmethod
    def _contains_gold(example: QAExample, window: EncodedWindow) -> bool:
        window_start, window_end = window.char_span
        return any(
            window_start <= answer.start and answer.end <= window_end for answer in example.answers
        )

    # ------------------------------------------------------------------ reader

    def _run_reader(self, work: list[_Work]) -> None:
        """Forward all selected windows of all examples in mini-batches."""
        jobs: list[tuple[int, int]] = [
            (work_index, window_index)
            for work_index, item in enumerate(work)
            for window_index in item.selected
        ]
        for begin in range(0, len(jobs), self.forward_batch_size):
            chunk = jobs[begin : begin + self.forward_batch_size]
            features = []
            for work_index, window_index in chunk:
                window = work[work_index].windows[window_index]
                features.append(
                    QAFeature(
                        example_index=work_index,
                        window_index=window_index,
                        input_ids=window.input_ids,
                        offsets=window.offsets,
                        token_type_ids=window.token_type_ids,
                    )
                )

            batch = {
                name: tensor.to(self.device) for name, tensor in self.collator(features).items()
            }
            with torch.inference_mode(), self._autocast():
                output = self.model(**batch)
            start_logits = output.start_logits.float().cpu().numpy()
            end_logits = output.end_logits.float().cpu().numpy()

            for row, feature in enumerate(features):
                length = len(feature.input_ids)
                work[feature.example_index].logits.append(
                    WindowLogits(
                        window_index=feature.window_index,
                        start_logits=start_logits[row, :length],
                        end_logits=end_logits[row, :length],
                        offsets=feature.offsets,
                    )
                )

    def _autocast(self):
        if self.autocast_dtype is None or self.device.type != "cuda":
            return torch.autocast(device_type="cpu", enabled=False)
        return torch.autocast(device_type="cuda", dtype=self.autocast_dtype)

    # ------------------------------------------------------------------ result

    def _to_prediction(self, item: _Work, decoded: DecodedAnswer) -> Prediction:
        strategy_kind = self.strategy.kind
        window_span = None
        if decoded.window_index >= 0:
            window_span = item.windows[decoded.window_index].char_span

        return Prediction(
            example_id=item.example.id,
            strategy_kind=strategy_kind,
            best_text=decoded.text,
            score=decoded.score,
            null_score=decoded.null_score,
            null_diff=decoded.null_diff,
            char_start=decoded.char_start,
            char_end=decoded.char_end,
            window_char_span=window_span,
            n_windows_total=len(item.windows),
            n_windows_read=len(item.selected),
            gold_in_read=item.gold_in_read,
            gold_in_any=item.gold_in_any,
            gold_rank=item.gold_rank,
            timings_ms=dict(item.timings_ms),
        )
