#!/usr/bin/env python
"""Fine-tune a span-prediction QA model.

Examples
--------
    python scripts/train.py --config configs/train/b_viquad_xlmr_base.yaml
    python scripts/train.py --config configs/train/b_viquad_xlmr_base.yaml \
        --set training.epochs=1 --set data.train.0.max_examples=500      # quick smoke test
    python scripts/train.py --resume runs/20261207-101500-b_viquad_xlmr_base   # after a VM reset

Outputs go to ``<output_root>/<YYYYMMDD-HHMMSS>-<run.name>/`` (see README).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

from extqa.config import (
    ExperimentConfig,
    EvalOptions,
    StrategyConfig,
    load_config,
    resolve_data_root,
    resolve_output_root,
)
from extqa.data.datasets import load_many
from extqa.data.features import QACollator, QAFeatureBuilder, QAFeatureDataset
from extqa.data.window_encoder import build_window_encoder
from extqa.evaluation.evaluator import DevEvaluator, QAEvaluator
from extqa.inference.bundle import BundleMeta, load_bundle, save_bundle
from extqa.inference.pipeline import LongDocQAPipeline
from extqa.models.span_qa import SpanQAModel
from extqa.training.checkpoint import CheckpointManager
from extqa.training.run_logger import RunLogger
from extqa.training.trainer import QATrainer
from extqa.utils.runtime import resolve_precision, select_device, set_seed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, help="YAML config (not needed with --resume)")
    parser.add_argument(
        "--set",
        dest="overrides",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="override a config value, e.g. training.epochs=1 (repeatable)",
    )
    parser.add_argument(
        "--output-root", help="where run folders are created (default: $EXTQA_RUNS_ROOT or config)"
    )
    parser.add_argument(
        "--data-root", help="dataset folder (default: $EXTQA_DATA_ROOT or /content/work/data)"
    )
    parser.add_argument("--resume", type=Path, help="existing run folder to continue")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.resume and args.overrides:
        sys.exit("--set cannot be combined with --resume: a resumed run keeps its original config")

    config_path = args.config
    if args.resume:
        config_path = args.resume / "config.yaml"  # the run keeps the configuration it started with
    if config_path is None:
        sys.exit("Give --config (new run) or --resume RUN_DIR")
    config: ExperimentConfig = load_config(config_path, ExperimentConfig, args.overrides)

    output_root = resolve_output_root(args.output_root, config.run.output_root)
    data_root = resolve_data_root(args.data_root or config.data.root)
    run_logger = RunLogger(
        output_root, config.run.name, config=config, kind="train", resume_dir=args.resume
    )
    run_logger.info("Data root: %s", data_root)

    try:
        summary = run(config, run_logger, data_root, args.device, resuming=args.resume is not None)
    except KeyboardInterrupt:
        run_logger.info("Interrupted: resume with --resume %s", run_logger.run_dir)
        run_logger.finish(status="interrupted")
        raise
    except BaseException as error:  # noqa: BLE001 - we re-raise after recording the failure
        run_logger.info("Run failed: %r", error)
        run_logger.finish(status="failed")
        raise
    run_logger.finish(extra=summary)
    return 0


def run(
    config: ExperimentConfig,
    run_logger: RunLogger,
    data_root: Path,
    device_spec: str,
    resuming: bool,
) -> dict:
    set_seed(config.run.seed)
    device = select_device(device_spec)
    autocast_dtype, _ = resolve_precision(config.training.precision, device)

    # ---- data ------------------------------------------------------------
    train_examples = load_many(config.data.train, data_root)
    dev_examples = load_many(config.data.dev, data_root)
    run_logger.info("Train examples: %d | dev examples: %d", len(train_examples), len(dev_examples))

    encoder = build_window_encoder(config.tokenizer)
    model = SpanQAModel.from_pretrained_encoder(
        config.model.name, config.model.head_dropout, config.model.attn_implementation
    )
    if config.features.max_length > model.max_sequence_length:
        raise ValueError(
            f"features.max_length={config.features.max_length} exceeds the model limit {model.max_sequence_length}"
        )

    builder = QAFeatureBuilder(
        encoder,
        config.features.max_length,
        config.features.stride,
        negative_keep_prob=config.features.negative_keep_prob,
        seed=config.run.seed,
    )
    dataset = QAFeatureDataset(builder.build_train_features(train_examples))
    collator = QACollator(
        encoder.pad_token_id, global_attention_on_question=config.model.global_attention_on_question
    )

    # ---- trainer ---------------------------------------------------------
    checkpoints = CheckpointManager(run_logger.checkpoint_dir)
    meta = BundleMeta(
        encoder=encoder.describe(),
        base_model=config.model.name,
        max_length=config.features.max_length,
        stride=config.features.stride,
        max_answer_length=config.decoding.max_answer_length,
        n_best=config.decoding.n_best,
        use_no_answer=config.use_no_answer,
        global_attention_on_question=config.model.global_attention_on_question,
    )

    def save_best(best_model: SpanQAModel, metrics: dict) -> None:
        meta.metrics = metrics
        meta.null_threshold = metrics.get("threshold")
        save_bundle(
            best_model, encoder, meta, checkpoints.best_dir
        )  # fp32 copy, used for the final test

    evaluator = None
    if dev_examples:
        evaluator = DevEvaluator(
            dev_examples,
            encoder,
            config.features,
            config.decoding,
            device,
            autocast_dtype,
            use_no_answer=config.use_no_answer,
            batch_size=config.training.eval_batch_size,
            global_attention_on_question=config.model.global_attention_on_question,
        )

    trainer = QATrainer(
        model,
        dataset,
        collator,
        config.training,
        run_logger,
        checkpoints,
        device,
        seed=config.run.seed,
        evaluator=evaluator,
        on_new_best=save_best,
    )
    if resuming:
        trainer.resume_if_possible()
    summary = trainer.fit()
    run_logger.write_json("train_summary.json", summary)

    # ---- final test + export --------------------------------------------
    if not summary["completed"]:
        run_logger.info("Training stopped early; skipping final test and export")
        return summary

    if checkpoints.best_exists():
        evaluate_best_on_test(config, run_logger, checkpoints, data_root, device, summary)
        export_dir = run_logger.run_dir / "export"
        best = load_bundle(checkpoints.best_dir, device="cpu", half_on_gpu=False)
        save_bundle(best.model, best.encoder, best.meta, export_dir, dtype=torch.float16)
        run_logger.info("Exported fp16 model + tokenizer to %s", export_dir)
    return summary


def evaluate_best_on_test(config, run_logger, checkpoints, data_root, device, summary) -> None:
    """Load the best checkpoint and score every test set with the training window settings."""
    if not config.data.test:
        return
    best = load_bundle(checkpoints.best_dir, device=str(device), half_on_gpu=False)
    autocast_dtype, _ = resolve_precision(config.training.precision, device)
    strategy = StrategyConfig(
        name="sliding_window",
        kind="sliding_window",
        max_length=config.features.max_length,
        stride=config.features.stride,
    )
    evaluator = QAEvaluator(
        EvalOptions(examples_per_batch=config.training.eval_batch_size), seed=config.run.seed
    )

    results = {}
    for source in config.data.test:
        examples = load_many([source], data_root)
        pipeline = LongDocQAPipeline(
            best.model,
            best.encoder,
            strategy,
            config.decoding,
            best.device,
            autocast_dtype=autocast_dtype,
            forward_batch_size=config.training.eval_batch_size,
            global_attention_on_question=config.model.global_attention_on_question,
        )
        result = evaluator.evaluate(
            pipeline, examples, source.display_name, best.meta.null_threshold
        )
        run_logger.log_eval(
            f"test/{source.display_name}",
            summary["global_step"],
            {**result.metrics, **result.retrieval},
        )
        results[source.display_name] = result.to_dict()
    run_logger.write_json("test_metrics.json", results)


if __name__ == "__main__":
    sys.exit(main())
