"""Evaluation drivers.

* :class:`QAEvaluator` runs one strategy on one dataset and reports quality (EM/F1 with
  bootstrap CI, HasAns/NoAns), retrieval (coverage, Recall@K, chunks per question) and cost
  (latency P50/P95, throughput, peak VRAM).
* :class:`DevEvaluator` is the lightweight callable the trainer invokes after every epoch.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
import torch

from extqa.config import DecodingConfig, EvalOptions, FeatureConfig, StrategyConfig
from extqa.data.datasets import QAExample
from extqa.data.window_encoder import WindowEncoder
from extqa.evaluation.bootstrap import bootstrap_ci
from extqa.evaluation.metrics import (
    ExampleScores,
    ThresholdResult,
    compute_scores,
    summarize_scores,
    tune_null_threshold,
)
from extqa.inference.pipeline import LongDocQAPipeline, Prediction
from extqa.models.span_qa import SpanQAModel

logger = logging.getLogger(__name__)

RECALL_KS = (1, 3, 5, 10)


@dataclass
class EvalResult:
    """Everything measured for one (dataset, strategy) pair."""

    strategy: str
    dataset: str
    n_examples: int
    metrics: dict[str, float]
    f1_ci: dict[str, float]
    retrieval: dict[str, float]
    latency: dict[str, float]
    peak_vram_gb: float
    threshold: float | None
    breakdown: dict[str, dict[str, dict[str, float]]] = field(default_factory=dict)
    scores: ExampleScores | None = None
    predictions: list[Prediction] = field(default_factory=list)

    def to_dict(self) -> dict:
        """JSON-friendly summary (per-example data excluded)."""
        return {
            "strategy": self.strategy,
            "dataset": self.dataset,
            "n_examples": self.n_examples,
            "metrics": self.metrics,
            "f1_ci": self.f1_ci,
            "retrieval": self.retrieval,
            "latency": self.latency,
            "peak_vram_gb": self.peak_vram_gb,
            "threshold": self.threshold,
            "breakdown": self.breakdown,
        }


class QAEvaluator:
    """Evaluates a :class:`LongDocQAPipeline` on a list of examples."""

    def __init__(self, options: EvalOptions, seed: int = 42, show_progress: bool = True) -> None:
        self.options = options
        self.seed = seed
        self.show_progress = show_progress

    def evaluate(
        self,
        pipeline: LongDocQAPipeline,
        examples: Sequence[QAExample],
        dataset_name: str,
        null_threshold: float | None = None,
    ) -> EvalResult:
        """Run ``pipeline`` on ``examples`` and compute all metrics."""
        ids = [example.id for example in examples]
        if len(set(ids)) != len(ids):
            raise ValueError(f"{dataset_name}: example ids are not unique")

        device = pipeline.device
        latency_mode = self.options.latency_mode
        examples_per_batch = 1 if latency_mode else self.options.examples_per_batch

        if latency_mode and self.options.warmup_examples > 0:
            pipeline.predict(
                examples[: self.options.warmup_examples], examples_per_batch=1
            )  # discard

        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
            torch.cuda.synchronize(device)

        progress = None
        if self.show_progress:
            from tqdm import tqdm

            description = f"{pipeline.strategy.name} on {dataset_name}"

            def progress(iterable):
                return tqdm(iterable, desc=description, leave=False)

        started = time.perf_counter()
        predictions = pipeline.predict(
            examples, examples_per_batch=examples_per_batch, progress=progress
        )
        wall_seconds = time.perf_counter() - started

        peak_vram = (
            torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
        )
        return self.summarize(
            pipeline.strategy.name,
            dataset_name,
            examples,
            predictions,
            null_threshold,
            wall_seconds,
            peak_vram,
        )

    def summarize(
        self,
        strategy_name: str,
        dataset_name: str,
        examples: Sequence[QAExample],
        predictions: Sequence[Prediction],
        null_threshold: float | None,
        wall_seconds: float,
        peak_vram_gb: float = 0.0,
    ) -> EvalResult:
        """Turn raw predictions into an :class:`EvalResult` (no model needed)."""
        texts = {p.example_id: p.final_text(null_threshold) for p in predictions}
        scores = compute_scores(examples, texts)
        metrics = summarize_scores(scores)

        groups = (
            [example.title for example in examples]
            if self.options.bootstrap_by == "title"
            else None
        )
        ci = bootstrap_ci(
            scores.f1 * 100, self.options.bootstrap_samples, seed=self.seed, groups=groups
        )

        return EvalResult(
            strategy=strategy_name,
            dataset=dataset_name,
            n_examples=len(examples),
            metrics=metrics,
            f1_ci={"low": ci.low, "high": ci.high},
            retrieval=self._retrieval_stats(predictions),
            latency=self._latency_stats(predictions, wall_seconds),
            peak_vram_gb=peak_vram_gb,
            threshold=null_threshold,
            breakdown=self._breakdowns(examples, scores),
            scores=scores,
            predictions=list(predictions),
        )

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def tune_threshold(
        examples: Sequence[QAExample], predictions: Sequence[Prediction]
    ) -> ThresholdResult:
        """Best no-answer threshold on a development set (see :func:`tune_null_threshold`)."""
        by_id = {p.example_id: p for p in predictions}
        ordered = [by_id[example.id] for example in examples]
        return tune_null_threshold(
            examples,
            best_texts=[p.best_text for p in ordered],
            null_diffs=[p.null_diff for p in ordered],
        )

    @staticmethod
    def _retrieval_stats(predictions: Sequence[Prediction]) -> dict[str, float]:
        """Coverage / Recall@K / chunks per question."""
        stats: dict[str, float] = {
            "chunks_total_per_question": float(np.mean([p.n_windows_total for p in predictions])),
            "chunks_read_per_question": float(np.mean([p.n_windows_read for p in predictions])),
        }
        answerable = [p for p in predictions if p.gold_in_read is not None]
        if answerable:
            # Share of answerable questions whose gold span is fully inside a window the reader saw.
            stats["answer_coverage"] = 100.0 * float(np.mean([p.gold_in_read for p in answerable]))
            stats["chunking_coverage"] = 100.0 * float(np.mean([p.gold_in_any for p in answerable]))

        if answerable and predictions[0].strategy_kind == "retrieve":
            # Recall@K: share of answerable questions whose gold span lies in a top-K chunk.
            for k in RECALL_KS:
                hits = [p.gold_rank is not None and p.gold_rank <= k for p in answerable]
                stats[f"recall@{k}"] = 100.0 * float(np.mean(hits))
        return stats

    @staticmethod
    def _latency_stats(predictions: Sequence[Prediction], wall_seconds: float) -> dict[str, float]:
        totals = np.asarray([p.timings_ms.get("total", 0.0) for p in predictions])
        stats = {
            "mean_ms": float(totals.mean()) if totals.size else 0.0,
            "p50_ms": float(np.percentile(totals, 50)) if totals.size else 0.0,
            "p95_ms": float(np.percentile(totals, 95)) if totals.size else 0.0,
            "questions_per_s": len(predictions) / max(wall_seconds, 1e-9),
            "wall_seconds": wall_seconds,
        }
        for stage in ("tokenize", "retrieve", "reader", "decode"):
            values = [p.timings_ms.get(stage, 0.0) for p in predictions]
            stats[f"{stage}_mean_ms"] = float(np.mean(values)) if values else 0.0
        return stats

    def _breakdowns(self, examples: Sequence[QAExample], scores: ExampleScores) -> dict:
        """Metrics split by ``QAExample.extra`` values (e.g. context length, answer position).

        A key such as ``"target_tokens|answer_position"`` splits by the combination of both.
        """
        result: dict[str, dict[str, dict[str, float]]] = {}
        for key in self.options.breakdown_by:
            parts = key.split("|")
            if not any(part in example.extra for example in examples for part in parts):
                continue  # this dataset does not have the attribute (e.g. no ViQuAD-Long metadata)
            labels = np.asarray(
                [
                    "|".join(str(example.extra.get(part, "?")) for part in parts)
                    for example in examples
                ]
            )
            per_value: dict[str, dict[str, float]] = {}
            for value in sorted(set(labels), key=_natural_key):
                per_value[value] = summarize_scores(scores.subset(labels == value))
            result[key] = per_value
        return result


def _natural_key(text: str) -> tuple:
    """Sort ``"512" < "1024"`` numerically (also inside ``"512|start"``) and text alphabetically."""
    key = []
    for part in text.split("|"):
        try:
            key.append((0, float(part), ""))
        except ValueError:
            key.append((1, 0.0, part))
    return tuple(key)


class DevEvaluator:
    """Callable used by the trainer: ``DevEvaluator(...)(model) -> dict`` of dev metrics.

    Reads every dev document with a sliding window (same ``max_length`` / ``stride`` as in
    training). For models trained with a "no answer" target the threshold is tuned here, so the
    reported F1 is the best achievable on dev, and the threshold is returned for saving.
    """

    def __init__(
        self,
        examples: Sequence[QAExample],
        encoder: WindowEncoder,
        features: FeatureConfig,
        decoding: DecodingConfig,
        device: torch.device,
        autocast_dtype: torch.dtype | None,
        use_no_answer: bool,
        batch_size: int = 32,
        global_attention_on_question: bool = False,
    ) -> None:
        self.examples = list(examples)
        self.encoder = encoder
        self.strategy = StrategyConfig(
            name="dev_sliding_window",
            kind="sliding_window",
            max_length=features.max_length,
            stride=features.stride,
        )
        self.decoding = decoding
        self.device = device
        self.autocast_dtype = autocast_dtype
        self.use_no_answer = use_no_answer
        self.batch_size = batch_size
        self.global_attention_on_question = global_attention_on_question

    def __call__(self, model: SpanQAModel) -> dict:
        pipeline = LongDocQAPipeline(
            model,
            self.encoder,
            self.strategy,
            self.decoding,
            self.device,
            autocast_dtype=self.autocast_dtype,
            forward_batch_size=self.batch_size,
            global_attention_on_question=self.global_attention_on_question,
        )
        predictions = pipeline.predict(self.examples, examples_per_batch=self.batch_size)

        threshold = None
        if self.use_no_answer:
            tuned = QAEvaluator.tune_threshold(self.examples, predictions)
            threshold = tuned.threshold

        texts = {p.example_id: p.final_text(threshold) for p in predictions}
        metrics = summarize_scores(compute_scores(self.examples, texts))

        answerable = [p for p in predictions if p.gold_in_read is not None]
        if answerable:
            metrics["answer_coverage"] = 100.0 * float(
                np.mean([p.gold_in_read for p in answerable])
            )
        if threshold is not None:
            metrics["threshold"] = threshold
        metrics["windows_per_question"] = float(np.mean([p.n_windows_total for p in predictions]))
        return metrics
