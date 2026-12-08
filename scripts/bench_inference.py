#!/usr/bin/env python
"""Fair speed comparison of exported models: same questions, same GPU, same protocol.

For every model of the config, every dataset and every strategy that applies to it, measure

* latency with one question at a time (end to end, after a warm-up): mean / P50 / P95, plus the GPU time
  of the model forward alone, the stage split (tokenise / retrieve / reader / decode) and, for PhoBERT, the
  time spent in the PyVi word segmenter (the segmentation cache is switched off, see
  ``extqa.evaluation.speed_bench``);
* batched throughput (several questions per reader pass) on the datasets listed in ``batched_datasets``;
* peak GPU memory, windows and tokens read per question;
* EM / F1 of the same predictions.

Precision follows ``precision: auto``: bf16 on GPUs with native bf16 (L4), fp16 on a T4. A cell that runs out
of GPU memory is recorded as OOM and the benchmark goes on; a strategy needing more positions than the model
has is recorded as n/a.

Example
-------
    python scripts/bench_inference.py --config configs/eval/speed_all.yaml \\
        --models-root /content/work/runs --set run.name=speed_all_l4

Outputs, in a new timestamped run folder: ``cells/<model>__<dataset>__<strategy>.json`` (one per cell, written
as soon as it is finished), ``per_question/<same>.jsonl`` (one row per question), ``results.json``,
``results.md``, ``inputs.json`` (hash of the question ids, to show every model saw the same questions).
``--resume <run folder>`` skips the finished cells; ``--report-only`` only rebuilds ``results.*``.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

from extqa.config import SpeedConfig, SpeedModelConfig, load_config, resolve_data_root, resolve_output_root
from extqa.data.datasets import QAExample, load_examples
from extqa.evaluation.speed_bench import (
    FINISHED_STATUSES,
    STATUS_ERROR,
    CellContext,
    ForwardProbe,
    SegmenterProbe,
    cell_key,
    cells_table_markdown,
    hardware_info,
    load_model_bundle,
    resolve_export,
    run_cell,
)
from extqa.training.run_logger import RunLogger
from extqa.utils.jsonio import dumps_strict
from extqa.utils.runtime import select_device, set_seed


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--models-root",
        type=Path,
        help="folder holding the run folders of the models (default: the runs root)",
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output-root")
    parser.add_argument("--data-root")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--only-models", help="comma-separated model names (default: all)")
    parser.add_argument("--resume", type=Path, help="run folder to continue (finished cells are kept)")
    parser.add_argument(
        "--report-only", action="store_true", help="rebuild results.* from the cells of --resume"
    )
    return parser.parse_args(argv)


def fingerprint(examples: list[QAExample]) -> dict[str, Any]:
    digest = hashlib.sha256("\n".join(example.id for example in examples).encode()).hexdigest()
    return {"n_questions": len(examples), "sha256_of_ids": digest}


def cell_path(run_dir: Path, key: str) -> Path:
    return run_dir / "cells" / f"{key}.json"


def read_finished_cell(run_dir: Path, key: str) -> dict[str, Any] | None:
    path = cell_path(run_dir, key)
    if not path.exists():
        return None
    try:
        cell = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None  # half-written file after a crash: measure again
    return cell if cell.get("status") in FINISHED_STATUSES else None


def save_cell(run_logger: RunLogger, key: str, cell: dict[str, Any], rows: list[dict[str, Any]]) -> None:
    run_logger.write_json(f"cells/{key}.json", cell)
    if rows:
        path = run_logger.run_dir / "per_question" / f"{key}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "".join(dumps_strict(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8"
        )


def planned_cells(config: SpeedConfig, model: SpeedModelConfig) -> list[tuple[str, str]]:
    """``[(dataset label, strategy name)]`` this model has to run."""
    return [
        (source.display_name, spec.name)
        for source in config.data.test
        for spec in config.strategies
        if model.group in spec.groups
    ]


def collect_cells(run_dir: Path, config: SpeedConfig) -> list[dict[str, Any]]:
    """Cells found in ``run_dir``, in config order (models, datasets, strategies)."""
    cells = []
    for model in config.models:
        for dataset, strategy in planned_cells(config, model):
            path = cell_path(run_dir, cell_key(model.name, dataset, strategy))
            if path.exists():
                cell = json.loads(path.read_text(encoding="utf-8"))
                cell.setdefault("group", model.group)
                cell.setdefault("task", model.task)
                cells.append(cell)
    return cells


def write_report(run_logger: RunLogger, config: SpeedConfig, hardware: dict[str, Any]) -> None:
    cells = collect_cells(run_logger.run_dir, config)
    run_logger.write_json("results.json", {"hardware": hardware, "cells": cells})
    sections = [
        "# Inference speed\n",
        f"GPU: {hardware.get('gpu')} | precision: {hardware.get('precision')} | "
        f"CPU threads: {hardware.get('cpu_count')} | torch {hardware.get('torch')} | "
        f"transformers {hardware.get('transformers')}\n",
        "Latency: one question at a time, end to end (tokenise + retrieve + read + decode), after a warm-up. "
        "Forward ms = GPU time of the model forward alone. Q/s batched = several questions per pass. "
        "VRAM = peak allocated during the latency pass (weights included).\n",
    ]
    for dataset in dict.fromkeys(cell["dataset"] for cell in cells):
        sections.append(f"\n## {dataset}\n\n{cells_table_markdown(cells, dataset)}")
    (run_logger.run_dir / "results.md").write_text("\n".join(sections), encoding="utf-8")
    run_logger.info("Wrote results.md / results.json (%d cells) to %s", len(cells), run_logger.run_dir)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config: SpeedConfig = load_config(args.config, SpeedConfig, args.overrides)
    output_root = resolve_output_root(args.output_root, config.run.output_root)
    data_root = resolve_data_root(args.data_root or config.data.root)
    models_root = args.models_root or output_root

    run_logger = RunLogger(
        output_root,
        config.run.name,
        config=config,
        kind="bench",
        resume_dir=args.resume,
        use_tensorboard=False,
        install_signal_handlers=True,
    )
    run_logger.info("models root: %s | data root: %s", models_root, data_root)
    try:
        run(config, args, run_logger, data_root, Path(models_root))
    except BaseException as error:  # noqa: BLE001
        run_logger.info("Run failed: %r", error)
        run_logger.finish(status="failed")
        raise
    run_logger.finish()
    return 0


def run(
    config: SpeedConfig,
    args: argparse.Namespace,
    run_logger: RunLogger,
    data_root: Path,
    models_root: Path,
) -> None:
    set_seed(config.run.seed)
    device = select_device(args.device)
    hardware = hardware_info(device, config.precision)

    if args.report_only:
        write_report(run_logger, config, hardware)
        return

    only = {name.strip() for name in args.only_models.split(",")} if args.only_models else None
    options = config.options

    datasets: dict[str, list[QAExample]] = {}
    inputs: dict[str, Any] = {}
    for source in config.data.test:
        examples = load_examples(source, data_root)
        datasets[source.display_name] = examples
        inputs[source.display_name] = fingerprint(examples)
        run_logger.info("%s: %d questions %s", source.display_name, len(examples), inputs[source.display_name])
    run_logger.write_json("inputs.json", inputs)

    for model_config in config.models:
        if only is not None and model_config.name not in only:
            continue
        run_model(config, model_config, args, run_logger, models_root, datasets, hardware)
        gc.collect()  # the previous model must be gone before the next one is loaded
        if device.type == "cuda":
            torch.cuda.empty_cache()

    write_report(run_logger, config, hardware)


def run_model(
    config: SpeedConfig,
    model_config: SpeedModelConfig,
    args: argparse.Namespace,
    run_logger: RunLogger,
    models_root: Path,
    datasets: dict[str, list[QAExample]],
    hardware: dict[str, Any],
) -> None:
    """Load one model and measure every pending cell of it (locals are freed when this returns)."""
    options = config.options
    plan = planned_cells(config, model_config)
    pending = [
        (dataset, name)
        for dataset, name in plan
        if read_finished_cell(run_logger.run_dir, cell_key(model_config.name, dataset, name)) is None
    ]
    if not pending:
        run_logger.info("%s: all %d cells already finished", model_config.name, len(plan))
        return

    try:
        export_dir = resolve_export(models_root, model_config.export)
        bundle, precision_name, load_info = load_model_bundle(export_dir, args.device, config.precision)
    except Exception as error:  # noqa: BLE001
        run_logger.warning("%s: cannot load (%s: %s)", model_config.name, type(error).__name__, error)
        for dataset, name in pending:
            save_cell(
                run_logger,
                cell_key(model_config.name, dataset, name),
                {
                    "model": model_config.name,
                    "dataset": dataset,
                    "strategy": name,
                    "status": STATUS_ERROR,
                    "reason": f"cannot load: {type(error).__name__}: {str(error)[:200]}",
                },
                [],
            )
        return

    hardware["precision"] = precision_name
    run_logger.info(
        "%s: %s | %.0fM parameters | %s | %.2f GB weights | %.1f s to load | attention %s",
        model_config.name,
        export_dir.parent.name,
        load_info["parameters_m"],
        precision_name,
        load_info["weights_gb"],
        load_info["load_seconds"],
        load_info["attn_implementation"],
    )

    encoder = bundle.encoder
    if options.clear_encoder_cache and hasattr(encoder, "set_context_cache_size"):
        encoder.set_context_cache_size(0)
    probe = ForwardProbe(bundle.model, bundle.device).install()
    segmenter = getattr(encoder, "segmenter", None)
    segmenter_probe = SegmenterProbe(segmenter).install() if segmenter is not None else None
    context = CellContext(
        bundle=bundle,
        model_name=model_config.name,
        config=config,
        global_attention=bundle.meta.global_attention_on_question,
    )
    try:
        for dataset, name in pending:
            spec = next(item for item in config.strategies if item.name == name)
            batched = dataset in options.batched_datasets and (
                not options.batched_strategies or name in options.batched_strategies
            )
            started = time.perf_counter()
            cell, rows = run_cell(
                context, spec, dataset, datasets[dataset], batched, probe, segmenter_probe
            )
            cell.update(
                group=model_config.group,
                task=model_config.task,
                export=str(export_dir),
                run_id=export_dir.parent.name,
                precision=precision_name,
                cell_seconds=time.perf_counter() - started,
                **{f"model_{key}": value for key, value in load_info.items()},
            )
            save_cell(run_logger, cell_key(model_config.name, dataset, name), cell, rows)
            log_cell(run_logger, cell)
    finally:
        probe.remove()
        if segmenter_probe is not None:
            segmenter_probe.remove()


def log_cell(run_logger: RunLogger, cell: dict[str, Any]) -> None:
    head = f"{cell['model']} | {cell['dataset']} | {cell['strategy']}"
    if cell["status"] != "ok":
        run_logger.info("CELL %s | %s | %s", head, cell["status"].upper(), cell.get("reason", ""))
        return
    batched = cell.get("batched")
    batched_text = ""
    if batched:
        batched_text = (
            f" | batched {batched['q_per_s']:.2f} q/s"
            if "q_per_s" in batched
            else f" | batched {batched.get('status', 'failed').upper()}"
        )
    run_logger.info(
        "CELL %s | P50 %.1f ms | P95 %.1f ms | forward %.1f ms | %.2f q/s%s | VRAM %.2f GB | "
        "chunks %.1f | tokens %.0f | F1 %.2f | %.0f s",
        head,
        cell["e2e_ms"]["p50"],
        cell["e2e_ms"]["p95"],
        cell["forward_ms"]["mean"],
        cell["q_per_s_bs1"],
        batched_text,
        cell.get("vram_peak_allocated_gb", 0.0),
        cell["chunks_read"],
        cell["tokens_real"],
        cell["quality"]["f1"],
        cell["cell_seconds"],
    )


if __name__ == "__main__":
    sys.exit(main())
