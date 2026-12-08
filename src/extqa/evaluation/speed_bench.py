"""Speed benchmark: the same questions, the same hardware, one model and one strategy at a time.

What is measured for every (model, dataset, strategy) cell, see ``scripts/bench_inference.py``:

* **Latency, batch size 1.** One question at a time (an interactive request), after a warm-up.
  ``e2e_ms`` is the wall clock around ``LongDocQAPipeline.predict([question])``: tokenisation (and the PyVi
  word segmentation of PhoBERT), BM25 retrieval, window collation, host-to-GPU copy, the forward passes,
  copy back, span decoding. The stage split (``tokenize`` / ``retrieve`` / ``reader`` / ``decode``) comes from
  the pipeline's own timers; ``forward_ms`` is the GPU time of the model forward alone (CUDA events around
  ``model.forward``), so ``reader - forward`` is collation + copies + synchronisation.
* **Batched throughput.** The same questions again, ``batched_examples`` at a time and a larger token budget
  per forward pass: the throughput a server (or an offline evaluation) would get.
* **Cost.** Peak GPU memory (allocated and reserved), windows and tokens read per question.
* **Quality** (EM / F1) of the predictions of the latency pass, so speed and quality share one table.

PhoBERT segments the whole document with PyVi at the start of a question. The encoder caches the last few
documents, which would hide that cost whenever consecutive questions share a document (VlogQA does), so the
benchmark switches the cache off (``SpeedOptions.clear_encoder_cache``): every question pays for the
segmentation, like a new document in a demo. ``pyvi_ms`` is the time spent inside the segmenter.
"""

from __future__ import annotations

import gc
import logging
import os
import platform
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np
import torch

from extqa.config import SpeedConfig, SpeedStrategyConfig, StrategyConfig
from extqa.data.datasets import QAExample
from extqa.evaluation.metrics import compute_scores, summarize_scores
from extqa.inference.bundle import Bundle, load_bundle
from extqa.inference.pipeline import LongDocQAPipeline, Prediction
from extqa.inference.retriever import Retriever, build_retriever
from extqa.utils.runtime import native_bf16_supported, synchronize

logger = logging.getLogger(__name__)

# Cell statuses. Only "ok", "oom" and "unsupported" count as finished (a resumed run skips them).
STATUS_OK = "ok"
STATUS_OOM = "oom"
STATUS_UNSUPPORTED = "unsupported"
STATUS_ERROR = "error"
FINISHED_STATUSES = (STATUS_OK, STATUS_OOM, STATUS_UNSUPPORTED)


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #


def safe_name(text: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in text)


def cell_key(model: str, dataset: str, strategy: str) -> str:
    return f"{safe_name(model)}__{safe_name(dataset)}__{safe_name(strategy)}"


def resolve_export(models_root: Path, pattern: str) -> Path:
    """Folder of a bundle under ``models_root``; a ``*`` picks the last match by name (newest run id)."""
    models_root = Path(models_root)
    if "*" not in pattern:
        path = models_root / pattern
        if not path.is_dir():
            raise FileNotFoundError(f"bundle folder not found: {path}")
        return path
    matches = sorted(path for path in models_root.glob(pattern) if path.is_dir())
    if not matches:
        raise FileNotFoundError(f"no bundle folder matches {pattern!r} under {models_root}")
    return matches[-1]


def forward_batch_size_for(max_length: int, token_budget: int) -> int:
    """Windows per forward pass so that one pass holds about ``token_budget`` tokens (at least 1)."""
    return max(1, int(token_budget) // max(1, int(max_length)))


def resolve_precision(precision: str, device: torch.device) -> tuple[torch.dtype | None, str]:
    """Weight dtype for ``precision`` in {auto, bf16, fp16, fp32} and its name.

    ``auto`` is bf16 on GPUs with native bf16 (compute capability 8 or higher: L4, A100, RTX 40xx) and
    fp16 otherwise (T4). On CPU everything stays fp32.
    """
    if device.type != "cuda" or precision == "fp32":
        return None, "fp32"
    if precision == "auto":
        precision = "bf16" if native_bf16_supported(device) else "fp16"
    if precision == "bf16":
        return torch.bfloat16, "bf16"
    if precision == "fp16":
        return torch.float16, "fp16"
    raise ValueError(f"Unknown precision {precision!r}; use auto, bf16, fp16 or fp32")


def load_model_bundle(
    export_dir: Path, device_spec: str, precision: str
) -> tuple[Bundle, str, dict[str, Any]]:
    """Load a bundle with its weights converted to the benchmark precision.

    Returns ``(bundle, precision_name, info)``; ``info`` has the load time and the GPU memory taken by
    the weights.
    """
    baseline = torch.cuda.memory_allocated() if torch.cuda.is_available() else 0
    started = time.perf_counter()
    bundle = load_bundle(export_dir, device=device_spec, half_on_gpu=False)
    dtype, name = resolve_precision(precision, bundle.device)
    if dtype is not None:
        bundle.model = bundle.model.to(dtype=dtype)
    bundle.autocast_dtype = None  # weights already have the working dtype
    synchronize(bundle.device)
    info: dict[str, Any] = {
        "load_seconds": time.perf_counter() - started,
        "parameters_m": bundle.model.num_parameters / 1e6,
        "max_positions": bundle.model.max_sequence_length,
        "attn_implementation": getattr(bundle.model.encoder.config, "_attn_implementation", None),
        "model_type": bundle.model.encoder.config.model_type,
        "weights_gb": (
            (torch.cuda.memory_allocated(bundle.device) - baseline) / 1024**3
            if bundle.device.type == "cuda"
            else 0.0
        ),
    }
    return bundle, name, info


def resolve_strategy(
    spec: SpeedStrategyConfig, bundle: Bundle
) -> tuple[StrategyConfig | None, str | None]:
    """Concrete :class:`StrategyConfig` for this model, or ``(None, reason)`` when it cannot run."""
    max_length = spec.max_length if spec.max_length is not None else bundle.meta.max_length
    stride = spec.stride if spec.stride is not None else bundle.meta.stride
    if max_length > bundle.model.max_sequence_length:
        return None, (
            f"needs {max_length} positions, the model has {bundle.model.max_sequence_length}"
        )
    return (
        StrategyConfig(
            name=spec.name,
            kind=spec.kind,
            max_length=max_length,
            stride=stride,
            top_k=spec.top_k,
            retriever=spec.retriever,
        ),
        None,
    )


# --------------------------------------------------------------------------- #
# Probes
# --------------------------------------------------------------------------- #


class ForwardProbe:
    """Times and counts the calls of ``model.forward`` without adding a synchronisation.

    On a GPU the time is measured with CUDA events (GPU time from the first kernel of the call to the
    last one, so launch gaps are included); the events are read after the question is finished. On the
    CPU it is a plain wall-clock timer. The probe also counts the tokens given to the model: ``real``
    (attention mask) and ``padded`` (batch x length, what the GPU actually computes).
    """

    def __init__(self, model: torch.nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device
        self._original = model.forward
        self._installed = False
        self.reset()

    def install(self) -> "ForwardProbe":
        if not self._installed:
            self.model.forward = self._timed  # nn.Module.__call__ looks up self.forward
            self._installed = True
        return self

    def remove(self) -> None:
        if self._installed:
            try:
                del self.model.__dict__["forward"]
            except KeyError:
                pass
            self._installed = False

    def reset(self) -> None:
        self._events: list[tuple[Any, Any]] = []
        self._cpu_ms = 0.0
        self.calls = 0
        self.tokens_padded = 0
        self._tokens_real: list[torch.Tensor] = []

    def _timed(self, *args: Any, **kwargs: Any) -> Any:
        input_ids = kwargs.get("input_ids", args[0] if args else None)
        mask = kwargs.get("attention_mask", args[1] if len(args) > 1 else None)
        if input_ids is not None:
            self.tokens_padded += int(input_ids.numel())
        if mask is not None:
            self._tokens_real.append(mask.sum())  # stays on the device: no synchronisation here
        self.calls += 1

        if self.device.type == "cuda":
            begin = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            begin.record()
            output = self._original(*args, **kwargs)
            end.record()
            self._events.append((begin, end))
            return output
        tick = time.perf_counter()
        output = self._original(*args, **kwargs)
        self._cpu_ms += (time.perf_counter() - tick) * 1000
        return output

    def collect(self) -> dict[str, float]:
        """``forward_ms``, ``tokens_real``, ``tokens_padded``, ``forward_calls`` since the last reset."""
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
            forward_ms = float(sum(begin.elapsed_time(end) for begin, end in self._events))
        else:
            forward_ms = self._cpu_ms
        real = int(sum(int(tokens.item()) for tokens in self._tokens_real))
        return {
            "forward_ms": forward_ms,
            "tokens_real": float(real),
            "tokens_padded": float(self.tokens_padded),
            "forward_calls": float(self.calls),
        }


class SegmenterProbe:
    """Accumulates the time spent inside a word segmenter (PyVi for PhoBERT)."""

    def __init__(self, segmenter: Any) -> None:
        self.segmenter = segmenter
        self._original = segmenter.segment
        self.ms = 0.0
        self._installed = False

    def install(self) -> "SegmenterProbe":
        if not self._installed:
            self.segmenter.segment = self._timed
            self._installed = True
        return self

    def remove(self) -> None:
        if self._installed:
            try:
                del self.segmenter.__dict__["segment"]
            except KeyError:
                pass
            self._installed = False

    def reset(self) -> None:
        self.ms = 0.0

    def _timed(self, text: str) -> Any:
        tick = time.perf_counter()
        try:
            return self._original(text)
        finally:
            self.ms += (time.perf_counter() - tick) * 1000


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #


def latency_stats(values: Sequence[float]) -> dict[str, float]:
    """mean / P50 / P95 / P99 / max / min of a list of milliseconds."""
    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {key: 0.0 for key in ("mean", "p50", "p95", "p99", "max", "min")}
    return {
        "mean": float(array.mean()),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "p99": float(np.percentile(array, 99)),
        "max": float(array.max()),
        "min": float(array.min()),
    }


def summarize_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the per-question rows of a latency pass."""

    def column(name: str) -> list[float]:
        return [float(row[name]) for row in rows if row.get(name) is not None]

    e2e = latency_stats(column("e2e_ms"))
    total_seconds = sum(column("e2e_ms")) / 1000
    summary: dict[str, Any] = {
        "n": len(rows),
        "e2e_ms": e2e,
        "q_per_s_bs1": len(rows) / total_seconds if total_seconds > 0 else 0.0,
        "forward_ms": latency_stats(column("forward_ms")),
        "stage_mean_ms": {
            stage: float(np.mean(column(f"{stage}_ms"))) if rows else 0.0
            for stage in ("tokenize", "retrieve", "reader", "decode")
        },
        "chunks_read": float(np.mean(column("chunks_read"))) if rows else 0.0,
        "chunks_total": float(np.mean(column("chunks_total"))) if rows else 0.0,
        "tokens_real": float(np.mean(column("tokens_real"))) if rows else 0.0,
        "tokens_padded": float(np.mean(column("tokens_padded"))) if rows else 0.0,
    }
    pyvi = column("pyvi_ms")
    if pyvi:
        summary["pyvi_ms"] = latency_stats(pyvi)
    return summary


def quality_metrics(
    examples: Sequence[QAExample], predictions: Sequence[Prediction], threshold: float | None = None
) -> dict[str, float]:
    """EM / F1 (percent) of ``predictions`` and the share of questions whose answer was inside the read windows."""
    texts = {p.example_id: p.final_text(threshold) for p in predictions}
    metrics = summarize_scores(compute_scores(examples, texts))
    result = {"em": metrics.get("exact_match", 0.0), "f1": metrics.get("f1", 0.0)}
    answerable = [p for p in predictions if p.gold_in_read is not None]
    if answerable:
        result["answer_coverage"] = 100.0 * float(np.mean([p.gold_in_read for p in answerable]))
    return result


# --------------------------------------------------------------------------- #
# One cell
# --------------------------------------------------------------------------- #


@dataclass
class CellContext:
    """Everything a cell needs besides its (dataset, strategy) pair."""

    bundle: Bundle
    model_name: str
    config: SpeedConfig
    retrievers: dict[str, Retriever] = field(default_factory=dict)
    global_attention: bool = False

    def retriever(self, spec: StrategyConfig) -> Retriever | None:
        if spec.kind != "retrieve":
            return None
        if spec.retriever not in self.retrievers:
            self.retrievers[spec.retriever] = build_retriever(spec.retriever, None, "cpu")
        return self.retrievers[spec.retriever]


def build_pipeline(
    context: CellContext, strategy: StrategyConfig, token_budget: int
) -> LongDocQAPipeline:
    bundle = context.bundle
    return LongDocQAPipeline(
        bundle.model,
        bundle.encoder,
        strategy,
        context.config.decoding,
        bundle.device,
        retriever=context.retriever(strategy),
        autocast_dtype=bundle.autocast_dtype,
        forward_batch_size=forward_batch_size_for(strategy.max_length, token_budget),
        global_attention_on_question=context.global_attention,
    )


def measure_latency(
    pipeline: LongDocQAPipeline,
    examples: Sequence[QAExample],
    probe: ForwardProbe,
    segmenter_probe: SegmenterProbe | None,
    on_progress: Callable[[int], None] | None = None,
) -> tuple[list[dict[str, Any]], list[Prediction]]:
    """Answer the questions one at a time and time each of them end to end."""
    device = pipeline.device
    rows: list[dict[str, Any]] = []
    predictions: list[Prediction] = []
    for index, example in enumerate(examples):
        probe.reset()
        if segmenter_probe is not None:
            segmenter_probe.reset()
        synchronize(device)
        tick = time.perf_counter()
        prediction = pipeline.predict([example], examples_per_batch=1)[0]
        e2e_ms = (time.perf_counter() - tick) * 1000  # predict() ends after a synchronised reader pass

        measured = probe.collect()
        row = {
            "id": example.id,
            "e2e_ms": e2e_ms,
            "tokenize_ms": prediction.timings_ms.get("tokenize", 0.0),
            "retrieve_ms": prediction.timings_ms.get("retrieve", 0.0),
            "reader_ms": prediction.timings_ms.get("reader", 0.0),
            "decode_ms": prediction.timings_ms.get("decode", 0.0),
            "forward_ms": measured["forward_ms"],
            "forward_calls": measured["forward_calls"],
            "tokens_real": measured["tokens_real"],
            "tokens_padded": measured["tokens_padded"],
            "chunks_read": prediction.n_windows_read,
            "chunks_total": prediction.n_windows_total,
            "context_chars": len(example.context),
        }
        if segmenter_probe is not None:
            row["pyvi_ms"] = segmenter_probe.ms
        for key in ("target_tokens", "answer_position"):
            if key in example.extra:
                row[key] = example.extra[key]
        rows.append(row)
        predictions.append(prediction)
        if on_progress is not None:
            on_progress(index + 1)
    return rows, predictions


def measure_batched(
    context: CellContext,
    strategy: StrategyConfig,
    examples: Sequence[QAExample],
    examples_per_batch: int,
    token_budget: int,
) -> tuple[dict[str, float], list[Prediction]]:
    """Throughput with several questions per reader pass (questions per second over the whole set)."""
    pipeline = build_pipeline(context, strategy, token_budget)
    device = pipeline.device
    pipeline.predict(examples[:examples_per_batch], examples_per_batch=examples_per_batch)  # warm-up
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)
    tick = time.perf_counter()
    predictions = pipeline.predict(examples, examples_per_batch=examples_per_batch)
    synchronize(device)
    wall = time.perf_counter() - tick
    peak = torch.cuda.max_memory_allocated(device) / 1024**3 if device.type == "cuda" else 0.0
    return (
        {
            "examples_per_batch": float(examples_per_batch),
            "forward_batch_size": float(pipeline.forward_batch_size),
            "wall_seconds": wall,
            "q_per_s": len(examples) / max(wall, 1e-9),
            "peak_vram_gb": peak,
        },
        predictions,
    )


def is_cuda_oom(error: BaseException) -> bool:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return True
    return isinstance(error, RuntimeError) and "out of memory" in str(error).lower()


def run_cell(
    context: CellContext,
    spec: SpeedStrategyConfig,
    dataset: str,
    examples: Sequence[QAExample],
    run_batched: bool,
    probe: ForwardProbe,
    segmenter_probe: SegmenterProbe | None,
    progress: Callable[[int], None] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Measure one (model, dataset, strategy). Never raises for out-of-memory: the status says so."""
    options = context.config.options
    bundle = context.bundle
    device = bundle.device
    base: dict[str, Any] = {
        "model": context.model_name,
        "dataset": dataset,
        "strategy": spec.name,
        "kind": spec.kind,
        "n_questions": len(examples),
    }

    strategy, reason = resolve_strategy(spec, bundle)
    if strategy is None:
        return {**base, "status": STATUS_UNSUPPORTED, "reason": reason}, []
    base.update(
        max_length=strategy.max_length,
        stride=strategy.stride,
        top_k=strategy.top_k if strategy.kind == "retrieve" else None,
        forward_batch_size=forward_batch_size_for(strategy.max_length, options.forward_batch_tokens),
    )

    rows: list[dict[str, Any]] = []
    try:
        pipeline = build_pipeline(context, strategy, options.forward_batch_tokens)
        warmup = list(examples[: options.warmup_examples])
        if warmup:
            pipeline.predict(warmup, examples_per_batch=1)  # discarded
        if device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
        synchronize(device)

        rows, predictions = measure_latency(pipeline, examples, probe, segmenter_probe, progress)
        cell = {**base, "status": STATUS_OK, **summarize_rows(rows)}
        if device.type == "cuda":
            cell["vram_peak_allocated_gb"] = torch.cuda.max_memory_allocated(device) / 1024**3
            cell["vram_peak_reserved_gb"] = torch.cuda.max_memory_reserved(device) / 1024**3
        cell["quality"] = quality_metrics(examples, predictions, options.null_threshold)

        if run_batched:
            # A failure here (typically memory: larger batches) must not discard the latency results.
            try:
                batched, batched_predictions = measure_batched(
                    context,
                    strategy,
                    examples,
                    options.batched_examples,
                    options.batched_forward_tokens,
                )
                batched["f1"] = quality_metrics(examples, batched_predictions, options.null_threshold)["f1"]
                cell["batched"] = batched
            except Exception as error:  # noqa: BLE001
                logger.warning("batched pass failed: %s: %s", type(error).__name__, error)
                cell["batched"] = {
                    "status": STATUS_OOM if is_cuda_oom(error) else STATUS_ERROR,
                    "reason": f"{type(error).__name__}: {str(error)[:200]}",
                }
        return cell, rows
    except BaseException as error:  # noqa: BLE001 - one bad cell must not end the whole benchmark
        if isinstance(error, (KeyboardInterrupt, SystemExit)):
            raise
        status = STATUS_OOM if is_cuda_oom(error) else STATUS_ERROR
        logger.warning("%s / %s / %s: %s: %s", context.model_name, dataset, spec.name, status, error)
        cell = {
            **base,
            "status": status,
            "reason": f"{type(error).__name__}: {str(error)[:300]}",
            "questions_done": len(rows),
        }
        return cell, rows
    finally:
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


# --------------------------------------------------------------------------- #
# Environment and tables
# --------------------------------------------------------------------------- #


def hardware_info(device: torch.device, precision_name: str) -> dict[str, Any]:
    """What the numbers were measured on (stored with the results)."""
    import transformers

    info: dict[str, Any] = {
        "device": str(device),
        "precision": precision_name,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "platform": platform.platform(),
    }
    if device.type == "cuda":
        properties = torch.cuda.get_device_properties(device)
        info.update(
            gpu=properties.name,
            compute_capability=f"{properties.major}.{properties.minor}",
            gpu_memory_gb=properties.total_memory / 1024**3,
            cuda=torch.version.cuda,
        )
    else:
        info["gpu"] = None
    return info


def _fmt(value: float | None, digits: int = 1) -> str:
    return "-" if value is None else f"{value:.{digits}f}"


def _batched_label(batched: dict[str, Any] | None) -> str:
    if not batched:
        return "-"
    if "q_per_s" not in batched:
        return "OOM" if batched.get("status") == STATUS_OOM else "ERROR"
    return _fmt(batched["q_per_s"])


def cells_table_markdown(cells: Sequence[dict[str, Any]], dataset: str) -> str:
    """One table per dataset: model x strategy with latency, throughput, memory, reading cost and quality."""
    header = (
        "| Model | Strategy | Window | P50 ms | P95 ms | Mean ms | Forward ms | Q/s (bs 1) | "
        "Q/s batched | VRAM GB | Chunks | Tokens/q | F1 | EM |\n"
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    )
    rows = []
    for cell in cells:
        if cell["dataset"] != dataset:
            continue
        head = f"| {cell['model']} | {cell['strategy']} |"
        if cell["status"] != STATUS_OK:
            label = {"oom": "OOM", "unsupported": "n/a", "error": "ERROR"}.get(
                cell["status"], cell["status"]
            )
            window = (
                f"{cell['max_length']}/{cell['stride']}" if cell.get("max_length") else "-"
            )
            rows.append(f"{head} {window} | {label} |" + " |" * 11)
            continue
        quality = cell.get("quality", {})
        batched = cell.get("batched")
        rows.append(
            "{head} {window} | {p50} | {p95} | {mean} | {fwd} | {qps} | {bqps} | {vram} | "
            "{read}/{total} | {tokens} | {f1} | {em} |".format(
                head=head,
                window=f"{cell['max_length']}/{cell['stride']}",
                p50=_fmt(cell["e2e_ms"]["p50"]),
                p95=_fmt(cell["e2e_ms"]["p95"]),
                mean=_fmt(cell["e2e_ms"]["mean"]),
                fwd=_fmt(cell["forward_ms"]["mean"]),
                qps=_fmt(cell["q_per_s_bs1"]),
                bqps=_batched_label(batched),
                vram=_fmt(cell.get("vram_peak_allocated_gb"), 2),
                read=_fmt(cell["chunks_read"]),
                total=_fmt(cell["chunks_total"]),
                tokens=_fmt(cell["tokens_real"], 0),
                f1=_fmt(quality.get("f1")),
                em=_fmt(quality.get("em")),
            )
        )
    return header + "\n".join(rows) + "\n"


# --------------------------------------------------------------------------- #
# Several GPUs side by side
# --------------------------------------------------------------------------- #


def load_cells(run_dir: Path) -> list[dict[str, Any]]:
    """Cells of a finished (or running) benchmark run folder, read from ``cells/*.json``."""
    import json

    cells = []
    for path in sorted((Path(run_dir) / "cells").glob("*.json")):
        try:
            cells.append(json.loads(path.read_text(encoding="utf-8")))
        except json.JSONDecodeError:
            continue

    # Keep the order of the configuration (models, datasets, strategies) when results.json has it.
    summary = Path(run_dir) / "results.json"
    if summary.exists():
        try:
            order = [
                (c["model"], c["dataset"], c["strategy"])
                for c in json.loads(summary.read_text(encoding="utf-8")).get("cells", [])
            ]
        except (json.JSONDecodeError, KeyError):
            order = []
        position = {key: index for index, key in enumerate(order)}
        cells.sort(key=lambda c: position.get((c["model"], c["dataset"], c["strategy"]), len(position)))
    return cells


def _cell_index(cells: Sequence[dict[str, Any]]) -> dict[tuple[str, str, str], dict[str, Any]]:
    return {(c["model"], c["dataset"], c["strategy"]): c for c in cells}


def _short(cell: dict[str, Any] | None, field: str) -> str:
    """P50 / P95 / q/s / VRAM text of one cell, or the status when it did not produce numbers."""
    if cell is None:
        return "-"
    if cell["status"] != STATUS_OK:
        return {"oom": "OOM", "unsupported": "n/a", "error": "ERROR"}.get(cell["status"], cell["status"])
    values = {
        "p50": cell["e2e_ms"]["p50"],
        "p95": cell["e2e_ms"]["p95"],
        "qps": cell["q_per_s_bs1"],
        "vram": cell.get("vram_peak_allocated_gb"),
        "f1": cell["quality"]["f1"],
    }
    if field == "bqps":
        return _batched_label(cell.get("batched"))
    return _fmt(values[field], 2 if field == "vram" else 1)


def compare_table_markdown(
    cells_by_label: dict[str, Sequence[dict[str, Any]]], dataset: str
) -> str:
    """Model x strategy rows with the same measurements for every label (a GPU name) side by side."""
    labels = list(cells_by_label)
    indexes = {label: _cell_index(cells) for label, cells in cells_by_label.items()}
    keys: list[tuple[str, str]] = []
    for label in labels:
        for cell in cells_by_label[label]:
            key = (cell["model"], cell["strategy"])
            if cell["dataset"] == dataset and key not in keys:
                keys.append(key)

    head = ["Model", "Strategy", "Window", "Chunks", "Tokens/q"]
    for label in labels:
        head += [f"{label} F1", f"{label} P50 ms", f"{label} P95 ms", f"{label} q/s", f"{label} q/s batched", f"{label} VRAM GB"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for model, strategy in keys:
        reference = next(
            (indexes[label][(model, dataset, strategy)] for label in labels if (model, dataset, strategy) in indexes[label]),
            None,
        )
        ok = next(
            (
                indexes[label][(model, dataset, strategy)]
                for label in labels
                if indexes[label].get((model, dataset, strategy), {}).get("status") == STATUS_OK
            ),
            None,
        )
        window = f"{reference['max_length']}/{reference['stride']}" if reference and reference.get("max_length") else "-"
        chunks = f"{_fmt(ok['chunks_read'])}/{_fmt(ok['chunks_total'])}" if ok else "-"
        tokens = _fmt(ok["tokens_real"], 0) if ok else "-"
        row = [model, strategy, window, chunks, tokens]
        for label in labels:
            cell = indexes[label].get((model, dataset, strategy))
            row += [_short(cell, f) for f in ("f1", "p50", "p95", "qps", "bqps", "vram")]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"


def pyvi_table_markdown(cells_by_label: dict[str, Sequence[dict[str, Any]]], dataset: str) -> str:
    """Time PhoBERT-based models spend in the PyVi segmenter, per strategy and GPU, next to the end-to-end latency."""
    lines = [
        "| Model | Strategy | " + " | ".join(f"{label} PyVi mean ms | {label} PyVi share of mean e2e" for label in cells_by_label) + " |",
        "|---|---|" + "---|---|" * len(cells_by_label),
    ]
    seen: list[tuple[str, str]] = []
    for cells in cells_by_label.values():
        for cell in cells:
            key = (cell["model"], cell["strategy"])
            if cell["dataset"] == dataset and cell.get("status") == STATUS_OK and "pyvi_ms" in cell and key not in seen:
                seen.append(key)
    for model, strategy in seen:
        row = [model, strategy]
        for cells in cells_by_label.values():
            cell = _cell_index(cells).get((model, dataset, strategy))
            if cell and cell.get("status") == STATUS_OK and "pyvi_ms" in cell:
                share = 100.0 * cell["pyvi_ms"]["mean"] / max(cell["e2e_ms"]["mean"], 1e-9)
                row += [_fmt(cell["pyvi_ms"]["mean"]), f"{share:.0f}%"]
            else:
                row += ["-", "-"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines) + "\n"
