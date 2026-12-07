#!/usr/bin/env python
"""Evaluate one trained checkpoint with several inference strategies on several test sets.

Covers: sliding-window ablation (E6-E11), retrieve-then-read (E12-E17), full-document reading with a
long encoder, cross-dataset evaluation, no-answer threshold, latency / VRAM measurement.

Example
-------
    python scripts/evaluate.py --config configs/eval/c_window_ablation.yaml \
        --ckpt runs/20261207-101500-b_viquad_xlmr_base/checkpoints/best

Outputs: ``results.json``, ``results.md``, ``tradeoff.png``, ``predictions/*.jsonl``, ``errors/*.json``
inside a new timestamped run folder.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from extqa.config import EvalConfig, load_config, resolve_data_root, resolve_output_root
from extqa.data.datasets import load_examples
from extqa.evaluation.bootstrap import paired_bootstrap_diff
from extqa.evaluation.error_analysis import analyze_errors
from extqa.evaluation.evaluator import EvalResult, QAEvaluator
from extqa.evaluation.reporting import (
    breakdown_table_markdown,
    plot_tradeoff,
    results_table_markdown,
)
from extqa.inference.bundle import load_bundle
from extqa.inference.pipeline import LongDocQAPipeline
from extqa.inference.retriever import Retriever, build_retriever
from extqa.training.run_logger import RunLogger


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument(
        "--ckpt", type=Path, required=True, help="bundle folder (checkpoints/best or export/)"
    )
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    parser.add_argument("--output-root")
    parser.add_argument("--data-root")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--fp32", action="store_true", help="keep fp32 weights on GPU (default: fp16 on GPU)"
    )
    return parser.parse_args()


def safe_name(text: str) -> str:
    return "".join(char if char.isalnum() or char in "-_." else "_" for char in text)


def main() -> int:
    args = parse_args()
    config: EvalConfig = load_config(args.config, EvalConfig, args.overrides)
    output_root = resolve_output_root(args.output_root, config.run.output_root)
    data_root = resolve_data_root(args.data_root or config.data.root)

    run_logger = RunLogger(
        output_root,
        config.run.name,
        config=config,
        kind="eval",
        use_tensorboard=False,
        install_signal_handlers=True,
    )
    run_logger.info("Checkpoint: %s | data root: %s", args.ckpt, data_root)
    try:
        run(config, args, run_logger, data_root)
    except BaseException as error:  # noqa: BLE001
        run_logger.info("Run failed: %r", error)
        run_logger.finish(status="failed")
        raise
    run_logger.finish()
    return 0


def run(
    config: EvalConfig, args: argparse.Namespace, run_logger: RunLogger, data_root: Path
) -> None:
    bundle = load_bundle(args.ckpt, device=args.device, half_on_gpu=not args.fp32)
    meta = bundle.meta
    run_logger.info(
        "Loaded %s | device %s | max positions %d | trained with no-answer: %s | stored threshold: %s",
        meta.base_model,
        bundle.device,
        bundle.model.max_sequence_length,
        meta.use_no_answer,
        meta.null_threshold,
    )

    options = config.options
    evaluator = QAEvaluator(options, seed=config.run.seed)
    retrievers: dict[tuple, Retriever] = {}
    thresholds: dict[str, float | None] = {}  # tuned once per strategy, reused for every test set
    results: list[EvalResult] = []

    for source in config.data.test:
        examples = load_examples(source, data_root)
        dataset_name = source.display_name
        run_logger.info("=== %s: %d examples ===", dataset_name, len(examples))

        dataset_results: dict[str, EvalResult] = {}
        for strategy in config.strategies:
            retriever = None
            if strategy.kind == "retrieve":
                key = (strategy.retriever, strategy.dense_model)
                if key not in retrievers:
                    retrievers[key] = build_retriever(
                        strategy.retriever, strategy.dense_model, str(bundle.device)
                    )
                retriever = retrievers[key]

            try:
                pipeline = LongDocQAPipeline(
                    bundle.model,
                    bundle.encoder,
                    strategy,
                    config.decoding,
                    bundle.device,
                    retriever=retriever,
                    autocast_dtype=bundle.autocast_dtype,
                    forward_batch_size=options.forward_batch_size,
                    global_attention_on_question=meta.global_attention_on_question,
                )
            except ValueError as error:
                run_logger.warning("Skipping strategy %s: %s", strategy.name, error)
                continue

            if strategy.name not in thresholds:
                thresholds[strategy.name] = resolve_threshold(
                    options.null_threshold,
                    meta.null_threshold,
                    evaluator,
                    pipeline,
                    config,
                    data_root,
                    run_logger,
                )
            threshold = thresholds[strategy.name]
            result = evaluator.evaluate(pipeline, examples, dataset_name, threshold)
            report(run_logger, result)
            save_artifacts(run_logger, result, examples, threshold)
            dataset_results[strategy.name] = result
            results.append(result)

        compare_with_baseline(
            run_logger, config, dataset_results, examples_titles=[e.title for e in examples]
        )

    write_summary(run_logger, results)


def resolve_threshold(setting, stored, evaluator, pipeline, config, data_root, run_logger):
    """``options.null_threshold``: number | "ckpt" (stored in the checkpoint) | "tune" (on dev) | None."""
    if setting is None:
        return None
    if setting == "ckpt":
        return stored
    if setting == "tune":
        dev_examples = []
        for source in config.data.dev:
            dev_examples.extend(load_examples(source, data_root))
        if not dev_examples:
            raise ValueError("null_threshold: tune needs data.dev in the config")
        predictions = pipeline.predict(
            dev_examples, examples_per_batch=evaluator.options.examples_per_batch
        )
        tuned = evaluator.tune_threshold(dev_examples, predictions)
        run_logger.info(
            "Tuned no-answer threshold on dev for %s: %.3f (dev F1 %.2f)",
            pipeline.strategy.name,
            tuned.threshold,
            tuned.f1,
        )
        return tuned.threshold
    return float(setting)


def report(run_logger: RunLogger, result: EvalResult) -> None:
    flat = {
        **result.metrics,
        **result.retrieval,
        **{f"latency_{k}": v for k, v in result.latency.items()},
        "peak_vram_gb": result.peak_vram_gb,
        "f1_ci_low": result.f1_ci["low"],
        "f1_ci_high": result.f1_ci["high"],
    }
    run_logger.log_eval(f"eval/{result.dataset}/{result.strategy}", 0, flat)


def save_artifacts(run_logger: RunLogger, result: EvalResult, examples, threshold) -> None:
    stem = f"{safe_name(result.dataset)}__{safe_name(result.strategy)}"
    if result.predictions:
        folder = run_logger.run_dir / "predictions"
        folder.mkdir(exist_ok=True)
        with open(folder / f"{stem}.jsonl", "w", encoding="utf-8") as handle:
            for prediction in result.predictions:
                row = prediction.to_dict()
                row["final_text"] = prediction.final_text(threshold)
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")

        counts, cases = analyze_errors(examples, result.predictions, threshold)
        run_logger.write_json(f"errors/{stem}.json", {"counts": counts, "cases": cases})
        run_logger.info("Error categories %s: %s", stem, {k: v for k, v in counts.items() if v})


def compare_with_baseline(run_logger, config, dataset_results, examples_titles) -> None:
    """Paired bootstrap of F1 difference against the configured baseline strategy."""
    if not config.baseline or config.baseline not in dataset_results:
        return
    base = dataset_results[config.baseline]
    groups = examples_titles if config.options.bootstrap_by == "title" else None
    for name, result in dataset_results.items():
        if name == config.baseline:
            continue
        diff = paired_bootstrap_diff(
            result.scores.f1 * 100,
            base.scores.f1 * 100,
            config.options.bootstrap_samples,
            seed=config.run.seed,
            groups=groups,
        )
        run_logger.info(
            "F1(%s) - F1(%s) on %s = %+.2f [95%% CI %+.2f, %+.2f]  P(diff<=0)=%.3f",
            name,
            config.baseline,
            result.dataset,
            diff.mean,
            diff.low,
            diff.high,
            diff.prob_not_positive,
        )
        result.metrics["f1_diff_vs_baseline"] = diff.mean
        result.metrics["f1_diff_ci_low"] = diff.low
        result.metrics["f1_diff_ci_high"] = diff.high


def write_summary(run_logger: RunLogger, results: list[EvalResult]) -> None:
    if not results:
        run_logger.warning("No results to summarise")
        return
    run_logger.write_json("results.json", [result.to_dict() for result in results])

    sections = ["# Evaluation results\n", results_table_markdown(results)]
    for result in results:
        for key in result.breakdown:
            if "|" in key:
                row_key, column_key = key.split("|", 1)
                table = breakdown_table_markdown(result, row_key, column_key)
                if table:
                    sections.append(
                        f"\n## F1 by {row_key} x {column_key}: {result.dataset} / {result.strategy}\n\n{table}"
                    )
    (run_logger.run_dir / "results.md").write_text("\n".join(sections), encoding="utf-8")

    for dataset in sorted({result.dataset for result in results}):
        subset = [result for result in results if result.dataset == dataset]
        if len(subset) > 1:
            plot_tradeoff(
                subset,
                run_logger.run_dir / f"tradeoff_{safe_name(dataset)}.png",
                title=f"F1 vs latency: {dataset}",
            )
    run_logger.info("Wrote results.md / results.json to %s", run_logger.run_dir)


if __name__ == "__main__":
    sys.exit(main())
