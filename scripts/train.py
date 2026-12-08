#!/usr/bin/env python
"""Fine-tune a span-prediction QA model.

Examples
--------
    python scripts/train.py --config configs/train/b_viquad_xlmr_base.yaml
    python scripts/train.py --config configs/train/b_viquad_xlmr_base.yaml \
        --set training.epochs=1 --set data.train.0.max_examples=500      # quick smoke test
    python scripts/train.py --resume runs/20261207-101500-b_viquad_xlmr_base   # after a VM reset
    python scripts/train.py --config ... --local-ckpt-dir /content/work/ckpt  # stage checkpoints locally
    python scripts/train.py --config ... --no-checkpoint --set training.max_steps=100   # benchmark

Outputs go to ``<output_root>/<YYYYMMDD-HHMMSS>-<run.name>/`` (see README).
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path

import torch

from extqa.config import (
    EvalOptions,
    ExperimentConfig,
    StrategyConfig,
    load_config,
    resolve_data_root,
    resolve_local_checkpoint_dir,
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
    parser.add_argument(
        "--local-ckpt-dir",
        help="fast local folder: checkpoints are written there first and copied to the run "
        "folder in the background (default: $EXTQA_LOCAL_CKPT_DIR or training.local_checkpoint_dir)",
    )
    parser.add_argument(
        "--no-checkpoint",
        action="store_true",
        help="benchmark mode: write no checkpoint, best model, test results or export",
    )
    parser.add_argument("--resume", type=Path, help="existing run folder to continue")
    parser.add_argument("--device", default="auto")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.resume and (args.overrides or args.no_checkpoint):
        sys.exit(
            "--set / --no-checkpoint cannot be combined with --resume: a resumed run keeps its config"
        )
    overrides = list(args.overrides)
    if args.no_checkpoint:
        overrides.append("training.save_checkpoints=false")

    config_path = args.config
    if args.resume:
        config_path = args.resume / "config.yaml"  # the run keeps the configuration it started with
    if config_path is None:
        sys.exit("Give --config (new run) or --resume RUN_DIR")
    config: ExperimentConfig = load_config(config_path, ExperimentConfig, overrides)

    output_root = resolve_output_root(args.output_root, config.run.output_root)
    data_root = resolve_data_root(args.data_root or config.data.root)
    local_root = resolve_local_checkpoint_dir(
        args.local_ckpt_dir, config.training.local_checkpoint_dir
    )
    run_logger = RunLogger(
        output_root,
        config.run.name,
        config=config,
        kind="train",
        resume_dir=args.resume,
        install_signal_handlers=True,
    )
    run_logger.info("Data root: %s", data_root)

    staging_dir = local_root / run_logger.run_id if local_root else None
    checkpoints = CheckpointManager(
        run_logger.checkpoint_dir, staging_dir, export_dir=run_logger.run_dir / "export"
    )
    if not config.training.save_checkpoints:
        run_logger.info("save_checkpoints is off: benchmark mode, nothing will be saved")
    elif staging_dir:
        run_logger.info(
            "Checkpoints are staged in %s and copied to the run in the background", staging_dir
        )

    try:
        summary = run(
            config,
            run_logger,
            checkpoints,
            data_root,
            args.device,
            resuming=args.resume is not None,
        )
    except KeyboardInterrupt:
        run_logger.info("Interrupted: resume with --resume %s", run_logger.run_dir)
        run_logger.finish(status="interrupted")
        raise
    except BaseException as error:  # noqa: BLE001 - we re-raise after recording the failure
        run_logger.info("Run failed: %r", error)
        run_logger.finish(status="failed")  # becomes "interrupted" after SIGTERM / SIGINT
        raise
    run_logger.finish(extra=summary)
    return 0


def run(
    config: ExperimentConfig,
    run_logger: RunLogger,
    checkpoints: CheckpointManager,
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
    if config.model.global_attention_on_question:
        model.require_global_attention()  # fail now, not at the first dev evaluation
    # Batches are padded to a multiple of 8 (tensor cores) and of the Longformer window / BigBird block.
    collator = QACollator(
        encoder.pad_token_id,
        pad_to_multiple_of=math.lcm(8, model.length_multiple),
        global_attention_on_question=config.model.global_attention_on_question,
    )

    # ---- trainer ---------------------------------------------------------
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
        """fp32 copy of the best model, used for the final test and export."""
        meta.metrics = metrics
        meta.null_threshold = metrics.get("threshold")
        save_bundle(best_model, encoder, meta, checkpoints.best_write_dir)
        checkpoints.publish_best()  # background copy to the run folder when staging is on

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

    if resuming and not trainer.resume_if_possible():
        previous = read_json(run_logger.run_dir / "train_summary.json")
        if not previous.get("completed"):
            raise RuntimeError(f"Nothing to resume: no checkpoint found for {run_logger.run_dir}")
        run_logger.info("This run had already completed; training is not repeated")
        summary = previous
    else:
        summary = trainer.fit()
        run_logger.write_json("train_summary.json", summary)

    # ---- final test + export --------------------------------------------
    if not summary["completed"]:
        run_logger.info("Training stopped early; skipping final test and export")
        checkpoints.flush()
        return summary
    if not config.training.save_checkpoints:
        run_logger.info("Benchmark mode: skipping final test and export")
        return summary

    already_exported = (checkpoints.export_dir / "model.safetensors").exists()
    if resuming and already_exported:
        run_logger.info("The export already exists; nothing left to do")
        return summary

    finalize(config, run_logger, checkpoints, data_root, dev_examples, device, summary)
    return summary


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


def finalize(config, run_logger, checkpoints, data_root, dev_examples, device, summary) -> None:
    """Final test, fp16 export, export check, wait for copies, drop ``last``.

    None of this counts as training time (``train_seconds`` is fixed before this point).
    """
    if not checkpoints.best_exists():
        run_logger.warning("No best checkpoint was saved (no dev set?); nothing to test or export")
        checkpoints.flush()
        return

    evaluate_best_on_test(config, run_logger, checkpoints, data_root, device, summary)

    tick = time.time()
    best = load_bundle(checkpoints.best_read_dir(), device="cpu", half_on_gpu=False)
    save_bundle(
        best.model, best.encoder, best.meta, checkpoints.export_write_dir, dtype=torch.float16
    )
    checkpoints.publish_export()
    run_logger.info(
        "Exported fp16 model + tokenizer to %s (%.0f s)",
        checkpoints.export_write_dir,
        time.time() - tick,
    )
    del best
    gc.collect()

    check_export(config, run_logger, checkpoints, dev_examples, device, summary)

    checkpoints.flush()  # every copy finished and size-verified, or this raises
    if checkpoints.uses_staging:
        run_logger.info("All checkpoint copies finished and verified in %s", checkpoints.directory)
    if config.training.delete_last_checkpoint:
        checkpoints.delete_last()
        run_logger.info("Deleted checkpoints/last (training finished; best + export are kept)")


def check_export(config, run_logger, checkpoints, dev_examples, device, summary) -> None:
    """Score the fp32 best and the fp16 export on the same dev examples (the export loses nothing?)."""
    limit = config.training.export_check_examples
    if limit <= 0 or not dev_examples:
        return

    subset = dev_examples[:limit]
    strategy = StrategyConfig(
        name="sliding_window",
        kind="sliding_window",
        max_length=config.features.max_length,
        stride=config.features.stride,
    )
    evaluator = QAEvaluator(
        EvalOptions(examples_per_batch=config.training.eval_batch_size, bootstrap_samples=10),
        seed=config.run.seed,
        show_progress=False,
    )

    training_autocast, _ = resolve_precision(config.training.precision, device)
    scores = {}
    for label, directory, half in (
        ("fp32_best", checkpoints.best_read_dir(), False),
        ("fp16_export", checkpoints.export_write_dir, True),
    ):
        bundle = load_bundle(directory, device=str(device), half_on_gpu=half)
        pipeline = LongDocQAPipeline(
            bundle.model,
            bundle.encoder,
            strategy,
            config.decoding,
            bundle.device,
            autocast_dtype=None if half else training_autocast,
            forward_batch_size=config.training.eval_batch_size,
            global_attention_on_question=config.model.global_attention_on_question,
        )
        result = evaluator.evaluate(
            pipeline, subset, f"dev[:{len(subset)}]", bundle.meta.null_threshold
        )
        scores[label] = {key: result.metrics[key] for key in ("exact_match", "f1")}
        run_logger.log_eval(f"export_check/{label}", summary["global_step"], scores[label])
        del bundle, pipeline
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    difference = {
        key: scores["fp16_export"][key] - scores["fp32_best"][key] for key in scores["fp32_best"]
    }
    run_logger.info(
        "EXPORT CHECK on %d dev examples | fp32 best: EM %.2f F1 %.2f | fp16 export: EM %.2f F1 %.2f | "
        "difference: EM %+.2f F1 %+.2f",
        len(subset),
        scores["fp32_best"]["exact_match"],
        scores["fp32_best"]["f1"],
        scores["fp16_export"]["exact_match"],
        scores["fp16_export"]["f1"],
        difference["exact_match"],
        difference["f1"],
    )
    run_logger.write_json(
        "export_check.json", {"examples": len(subset), **scores, "difference": difference}
    )


def evaluate_best_on_test(config, run_logger, checkpoints, data_root, device, summary) -> None:
    """Load the best checkpoint and score every test set with the training window settings."""
    if not config.data.test:
        return
    best = load_bundle(checkpoints.best_read_dir(), device=str(device), half_on_gpu=False)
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
