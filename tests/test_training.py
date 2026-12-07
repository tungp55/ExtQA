"""Training loop, run folder contents, checkpoints and resume (tiny model, CPU)."""

import json

import pytest
import torch
import yaml

from extqa.config import DecodingConfig, ExperimentConfig, FeatureConfig, TrainingConfig
from extqa.data.features import QACollator, QAFeatureBuilder, QAFeatureDataset
from extqa.evaluation.evaluator import DevEvaluator
from extqa.inference.bundle import BundleMeta, save_bundle
from extqa.training.checkpoint import CheckpointManager
from extqa.training.run_logger import RunLogger, format_duration
from extqa.training.trainer import QATrainer, linear_warmup_decay

DEVICE = torch.device("cpu")


def make_trainer(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples, run_dir=None, **overrides
):
    """Build everything a training run needs, the way scripts/train.py does."""
    torch.manual_seed(0)
    settings = dict(
        epochs=2,
        batch_size=4,
        grad_accum_steps=1,
        learning_rate=3e-3,
        warmup_ratio=0.1,
        log_every_steps=1,
        num_workers=0,
        precision="fp32",
    )
    settings.update(overrides)
    training = TrainingConfig(**settings)
    config = ExperimentConfig(training=training)
    run_logger = RunLogger(
        tmp_path, "smoke", config=config, resume_dir=run_dir, console=False, use_tensorboard=True
    )
    features = QAFeatureBuilder(bert_encoder, 64, 16).build_train_features(examples)
    dataset = QAFeatureDataset(features)
    model = make_tiny_model(bert_tokenizer)
    checkpoints = CheckpointManager(run_logger.checkpoint_dir)

    evaluator = DevEvaluator(
        examples,
        bert_encoder,
        FeatureConfig(max_length=64, stride=16),
        DecodingConfig(max_answer_length=8),
        DEVICE,
        None,
        use_no_answer=False,
        batch_size=4,
    )

    def on_new_best(best_model, metrics):
        meta = BundleMeta(
            encoder=bert_encoder.describe(), max_length=64, stride=16, metrics=metrics
        )
        save_bundle(best_model, bert_encoder, meta, checkpoints.best_dir)

    trainer = QATrainer(
        model,
        dataset,
        QACollator(bert_encoder.pad_token_id),
        training,
        run_logger,
        checkpoints,
        DEVICE,
        seed=7,
        evaluator=evaluator,
        on_new_best=on_new_best,
    )
    return trainer, run_logger, checkpoints


@pytest.fixture()
def examples(short_examples):
    return short_examples * 3  # 18 examples -> 5 micro-batches of 4 per epoch


def test_linear_warmup_decay_schedule():
    multiplier = linear_warmup_decay(warmup_steps=10, total_steps=110)
    assert multiplier(0) == 0.0
    assert multiplier(5) == pytest.approx(0.5)
    assert multiplier(10) == pytest.approx(1.0)
    assert multiplier(60) == pytest.approx(0.5)
    assert multiplier(110) == 0.0
    assert multiplier(500) == 0.0  # never negative


def test_format_duration():
    assert format_duration(3725) == "01:02:05"
    assert format_duration(-3) == "00:00:00"


def test_run_folder_contains_the_proof_of_training(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
):
    trainer, run_logger, checkpoints = make_trainer(
        tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
    )
    summary = trainer.fit()
    run_logger.finish(extra=summary)

    run_dir = run_logger.run_dir
    assert run_dir.parent == tmp_path
    assert run_dir.name.endswith("-smoke") and run_dir.name[8] == "-" and run_dir.name[:8].isdigit()

    for name in ("train.log", "metrics.jsonl", "config.yaml", "run.json", "nvidia-smi.txt"):
        assert (run_dir / name).stat().st_size > 0, name
    assert list((run_dir / "tensorboard").glob("events.out.tfevents.*"))
    assert yaml.safe_load((run_dir / "config.yaml").read_text())["training"]["epochs"] == 2

    run_json = json.loads((run_dir / "run.json").read_text())
    assert {
        "git_commit",
        "gpu",
        "pip_freeze",
        "start_time",
        "end_time",
        "python",
        "torch",
        "config_hash",
    } <= set(run_json)
    assert run_json["status"] == "completed" and run_json["end_time"]
    assert any(
        line.startswith("torch==") or line.startswith("torch @") for line in run_json["pip_freeze"]
    )
    assert run_json["gpu"]["available"] is False

    log = (run_dir / "train.log").read_text()
    assert "samples/s" in log and "VRAM" in log and "ETA" in log and "lr " in log and "loss " in log
    assert log.count("EVAL dev") == 2  # evaluated after every epoch
    assert log.splitlines()[0][:4].isdigit()  # lines start with a timestamp

    records = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    train_records = [r for r in records if r["split"] == "train"]
    assert len(train_records) >= 8 and {"loss", "lr", "samples_per_s", "eta_s"} <= set(
        train_records[0]
    )
    assert train_records[-1]["loss"] < train_records[0]["loss"]
    assert [r for r in records if r["split"] == "dev"]

    # exactly one latest and one best checkpoint
    assert checkpoints.last_file.exists() and checkpoints.best_exists()
    assert sorted(p.name for p in checkpoints.directory.iterdir()) == ["best", "last"]
    assert not list(checkpoints.directory.rglob("*.tmp"))
    assert summary["completed"] and summary["best_metric"] is not None


def test_resume_after_epoch_matches_uninterrupted_run(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
):
    # Reference: two epochs without interruption.
    reference, ref_logger, _ = make_trainer(
        tmp_path / "ref", bert_encoder, bert_tokenizer, make_tiny_model, examples
    )
    reference.fit()
    ref_logger.finish()

    # Interrupted: stop after the first epoch (max_steps = steps in one epoch), then resume.
    first, first_logger, _ = make_trainer(
        tmp_path / "cut", bert_encoder, bert_tokenizer, make_tiny_model, examples, max_steps=5
    )
    assert first.steps_per_epoch == 5
    summary = first.fit()
    assert summary["completed"] is False and summary["epochs_completed"] == 1
    run_dir = first_logger.run_dir
    first_logger.finish(status="interrupted")

    second, second_logger, _ = make_trainer(
        tmp_path / "cut", bert_encoder, bert_tokenizer, make_tiny_model, examples, run_dir=run_dir
    )
    assert second.resume_if_possible()
    assert second.progress.epoch == 1 and second.progress.global_step == 5
    final = second.fit()
    second_logger.finish()

    assert final["completed"] and final["global_step"] == reference.progress.global_step == 10
    for name, tensor in reference.model.state_dict().items():
        assert torch.allclose(tensor, second.model.state_dict()[name], atol=1e-6), name

    run_json = json.loads((run_dir / "run.json").read_text())
    assert len(run_json["resumes"]) == 1 and run_json["status"] == "completed"
    log = (run_dir / "train.log").read_text()
    assert "RESUMING" in log and "Resumed from checkpoint" in log


def test_resume_in_the_middle_of_an_epoch(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
):
    reference, ref_logger, _ = make_trainer(
        tmp_path / "ref", bert_encoder, bert_tokenizer, make_tiny_model, examples
    )
    reference.fit()
    ref_logger.finish()

    first, first_logger, _ = make_trainer(
        tmp_path / "cut", bert_encoder, bert_tokenizer, make_tiny_model, examples, max_steps=2
    )
    first.fit()  # stops after 2 of 5 steps of epoch 1 and writes a resumable checkpoint
    assert first.progress.global_step == 2 and first.progress.epoch == 0
    run_dir = first_logger.run_dir
    first_logger.finish(status="interrupted")

    second, second_logger, _ = make_trainer(
        tmp_path / "cut", bert_encoder, bert_tokenizer, make_tiny_model, examples, run_dir=run_dir
    )
    assert second.resume_if_possible()
    assert second.progress.batches_done_in_epoch == 2
    second.fit()
    second_logger.finish()

    for name, tensor in reference.model.state_dict().items():
        assert torch.allclose(tensor, second.model.state_dict()[name], atol=1e-6), name


def test_gradient_accumulation_changes_step_count(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
):
    # 18 windows / micro-batch 4 = 5 micro-batches; accumulating 2 gives ceil(5 / 2) = 3 steps per epoch,
    # the last step uses the single remaining micro-batch.
    trainer, run_logger, _ = make_trainer(
        tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples, grad_accum_steps=2
    )
    assert trainer.batches_per_epoch == 5 and trainer.steps_per_epoch == 3
    summary = trainer.fit()
    run_logger.finish()
    assert summary["global_step"] == 6
    assert "effective batch 8" in (run_logger.run_dir / "train.log").read_text()


def test_best_checkpoint_is_loadable_for_inference(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
):
    from extqa.inference.bundle import load_bundle

    trainer, run_logger, checkpoints = make_trainer(
        tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
    )
    trainer.fit()
    run_logger.finish()

    bundle = load_bundle(checkpoints.best_dir, device="cpu")
    assert bundle.meta.metrics["f1"] >= 0
    assert bundle.model.max_sequence_length == 128
