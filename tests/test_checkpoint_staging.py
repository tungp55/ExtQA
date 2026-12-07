"""Local staging of checkpoints, verified background copies, time accounting, benchmark mode."""

import os
import threading
import time

import pytest
import torch

from extqa.config import DecodingConfig, ExperimentConfig, FeatureConfig, TrainingConfig
from extqa.data.features import QACollator, QAFeatureBuilder, QAFeatureDataset
from extqa.evaluation.evaluator import DevEvaluator
from extqa.training import checkpoint as checkpoint_module
from extqa.training.checkpoint import (
    BackgroundCopier,
    CheckpointManager,
    TrainProgress,
    copy_verified,
)
from extqa.training.run_logger import RunLogger
from extqa.training.trainer import QATrainer

DEVICE = torch.device("cpu")


# --------------------------------------------------------------------------- #
# copy_verified / BackgroundCopier
# --------------------------------------------------------------------------- #


def test_copy_verified_copies_and_leaves_no_temporary_file(tmp_path):
    source = tmp_path / "a.bin"
    source.write_bytes(os.urandom(100_000))
    destination = tmp_path / "drive" / "sub" / "a.bin"
    assert copy_verified(source, destination) == 100_000
    assert destination.read_bytes() == source.read_bytes()
    assert not list(destination.parent.glob("*.copying"))


def test_copy_verified_rejects_an_incomplete_copy(tmp_path, monkeypatch):
    source = tmp_path / "a.bin"
    source.write_bytes(b"x" * 5000)

    def truncated_copy(reader, writer, length=0):
        writer.write(reader.read(10))  # the connection "dies" after 10 bytes

    monkeypatch.setattr(checkpoint_module.shutil, "copyfileobj", truncated_copy)
    destination = tmp_path / "out" / "a.bin"
    with pytest.raises(OSError, match="incomplete"):
        copy_verified(source, destination)
    assert not destination.exists()  # the half copy never replaces / creates the real file
    assert not list((tmp_path / "out").glob("*.copying"))


def test_copier_runs_one_copy_at_a_time_and_never_the_same_file_twice(tmp_path, monkeypatch):
    """Copies are serialised; a queued copy of a file is replaced by a newer request for it."""
    started, finished = [], []
    gate = threading.Event()
    running = {"now": 0, "max": 0}

    def slow_copy(source, destination):
        running["now"] += 1
        running["max"] = max(running["max"], running["now"])
        started.append((source.name, destination.name))
        gate.wait(timeout=5)
        running["now"] -= 1
        finished.append(destination.name)
        return 1

    monkeypatch.setattr(checkpoint_module, "copy_verified", slow_copy)
    copier = BackgroundCopier()
    copier.submit(tmp_path / "state_v1", tmp_path / "out" / "state")  # starts and blocks
    while not started:
        time.sleep(0.01)
    copier.submit(tmp_path / "state_v2", tmp_path / "out" / "state")  # queued behind v1
    copier.submit(tmp_path / "state_v3", tmp_path / "out" / "state")  # replaces the queued v2
    copier.submit(tmp_path / "meta", tmp_path / "out" / "meta")
    assert copier.busy
    assert copier._thread is not None and copier._thread.daemon is False

    gate.set()
    copier.wait()
    assert running["max"] == 1  # never two copies at once, hence never the same file twice
    assert started == [("state_v1", "state"), ("state_v3", "state"), ("meta", "meta")]
    assert not copier.busy


def test_copier_reports_failures_when_waiting(tmp_path):
    copier = BackgroundCopier()
    copier.submit(tmp_path / "does_not_exist", tmp_path / "out" / "x")
    with pytest.raises(RuntimeError, match="copy failed"):
        copier.wait()
    copier.wait()  # the error was reported once; the queue is usable again


# --------------------------------------------------------------------------- #
# CheckpointManager with staging
# --------------------------------------------------------------------------- #


def tiny_state(make_tiny_model, tokenizer):
    model = make_tiny_model(tokenizer)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1.0)
    return model, optimizer, scheduler


def test_staged_checkpoint_is_copied_to_the_run_and_size_matches(
    tmp_path, bert_tokenizer, make_tiny_model
):
    run = tmp_path / "run"
    manager = CheckpointManager(run / "checkpoints", staging_dir=tmp_path / "local" / "run")
    model, optimizer, scheduler = tiny_state(make_tiny_model, bert_tokenizer)

    manager.save_last(model, optimizer, scheduler, None, TrainProgress(global_step=7))
    staged = manager.last_write_dir / "training_state.pt"
    assert staged.exists() and staged.parent == tmp_path / "local" / "run" / "last"
    manager.flush()
    assert manager.last_file.parent == run / "checkpoints" / "last"
    assert manager.last_file.stat().st_size == staged.stat().st_size

    # a newer save replaces both copies; only one last checkpoint exists in each place
    manager.save_last(model, optimizer, scheduler, None, TrainProgress(global_step=9))
    manager.flush()
    assert manager.load_last()["progress"]["global_step"] == 9
    assert [p.name for p in manager.last_dir.iterdir()] == ["training_state.pt"]
    assert not list(run.rglob("*.copying"))


def test_resume_prefers_the_newer_staged_file_and_falls_back_to_the_run_copy(
    tmp_path, bert_tokenizer, make_tiny_model
):
    manager = CheckpointManager(tmp_path / "run" / "checkpoints", staging_dir=tmp_path / "local")
    model, optimizer, scheduler = tiny_state(make_tiny_model, bert_tokenizer)
    manager.save_last(model, optimizer, scheduler, None, TrainProgress(global_step=3))
    manager.flush()

    # kill -9 right after a newer save was staged but before it reached the run folder
    manager.save_last(model, optimizer, scheduler, None, TrainProgress(global_step=8))
    manager.flush()
    final = manager.last_file
    older = final.stat().st_mtime - 100
    os.utime(final, (older, older))
    assert manager.load_last()["progress"]["global_step"] == 8  # staged (newer) file wins

    # new VM: the local staging folder is gone, the run folder copy is used
    fresh = CheckpointManager(tmp_path / "run" / "checkpoints", staging_dir=tmp_path / "other")
    assert fresh.has_last() and fresh.load_last()["progress"]["global_step"] == 8


def test_interrupted_copies_are_cleaned_up_on_start(tmp_path):
    run_checkpoints = tmp_path / "run" / "checkpoints"
    (run_checkpoints / "last").mkdir(parents=True)
    leftover = run_checkpoints / "last" / "training_state.pt.copying"
    leftover.write_bytes(b"half")
    stale_tmp = run_checkpoints / "last" / "training_state.pt.tmp"
    stale_tmp.write_bytes(b"half")
    CheckpointManager(run_checkpoints, staging_dir=tmp_path / "local")
    assert not leftover.exists() and not stale_tmp.exists()


def test_best_and_export_are_published_weights_first_metadata_last(tmp_path):
    manager = CheckpointManager(tmp_path / "run" / "checkpoints", staging_dir=tmp_path / "local")
    best = manager.best_write_dir
    best.mkdir(parents=True)
    for name, size in (("extqa_meta.json", 10), ("config.json", 20), ("model.safetensors", 3000)):
        (best / name).write_bytes(b"x" * size)

    submitted = []
    manager.copier.submit = lambda source, destination: submitted.append(destination.name)
    manager.publish_best()
    assert submitted == ["model.safetensors", "config.json", "extqa_meta.json"]

    del manager.copier.submit  # back to the real method
    manager.publish_best()
    manager.flush()
    assert sorted(p.name for p in manager.best_dir.iterdir()) == sorted(os.listdir(best))
    assert manager.best_read_dir() == best  # local copy is preferred for reading
    assert manager.best_exists()


def test_delete_last_removes_run_and_staged_copies(tmp_path, bert_tokenizer, make_tiny_model):
    manager = CheckpointManager(tmp_path / "run" / "checkpoints", staging_dir=tmp_path / "local")
    model, optimizer, scheduler = tiny_state(make_tiny_model, bert_tokenizer)
    manager.save_last(model, optimizer, scheduler, None, TrainProgress())
    manager.flush()
    manager.delete_last()
    assert not manager.last_dir.exists() and not manager.last_write_dir.exists()
    assert not manager.has_last()


# --------------------------------------------------------------------------- #
# Trainer: time accounting, staging, benchmark mode
# --------------------------------------------------------------------------- #


def build_trainer(tmp_path, encoder, tokenizer, make_tiny_model, examples, run_dir=None, **options):
    torch.manual_seed(0)
    staging = options.pop("staging", None)
    evaluator_delay = options.pop("evaluator_delay", 0.0)
    settings = dict(
        epochs=2,
        batch_size=4,
        learning_rate=3e-3,
        log_every_steps=1,
        num_workers=0,
        precision="fp32",
    )
    settings.update(options)
    training = TrainingConfig(**settings)
    run_logger = RunLogger(
        tmp_path,
        "t",
        config=ExperimentConfig(training=training),
        console=False,
        use_tensorboard=False,
        resume_dir=run_dir,
    )
    dataset = QAFeatureDataset(QAFeatureBuilder(encoder, 64, 16).build_train_features(examples))
    checkpoints = CheckpointManager(run_logger.checkpoint_dir, staging_dir=staging)
    dev = DevEvaluator(
        examples,
        encoder,
        FeatureConfig(max_length=64, stride=16),
        DecodingConfig(max_answer_length=8),
        DEVICE,
        None,
        use_no_answer=False,
        batch_size=4,
    )

    def slow_dev(model):
        time.sleep(evaluator_delay)
        return dev(model)

    saved_best = []
    trainer = QATrainer(
        make_tiny_model(tokenizer),
        dataset,
        QACollator(encoder.pad_token_id),
        training,
        run_logger,
        checkpoints,
        DEVICE,
        seed=7,
        evaluator=slow_dev,
        on_new_best=lambda model, metrics: saved_best.append(metrics),
    )
    return trainer, run_logger, checkpoints, saved_best


@pytest.fixture()
def examples(short_examples):
    return short_examples * 3


def test_train_seconds_exclude_evaluation_and_checkpoint_time(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
):
    trainer, run_logger, checkpoints, _ = build_trainer(
        tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples, evaluator_delay=0.4
    )
    original_save = checkpoints.save_last

    def slow_save(*args, **kwargs):
        time.sleep(0.3)
        return original_save(*args, **kwargs)

    checkpoints.save_last = slow_save
    summary = trainer.fit()
    run_logger.finish()

    assert summary["eval_seconds"] >= 0.8  # two epochs x 0.4 s
    assert summary["checkpoint_seconds"] >= 0.6  # two saves x 0.3 s
    assert summary["train_seconds"] < 0.5 * summary["eval_seconds"]  # pure training is much shorter
    log = (run_logger.run_dir / "train.log").read_text()
    assert "elapsed 00:00:00" in log  # the logged elapsed time ignores the sleeps


def test_throughput_does_not_include_mid_epoch_checkpoint_time(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
):
    trainer, run_logger, checkpoints, _ = build_trainer(
        tmp_path,
        bert_encoder,
        bert_tokenizer,
        make_tiny_model,
        examples,
        save_every_steps=1,
        epochs=1,
    )
    original_save = checkpoints.save_last

    def slow_save(*args, **kwargs):
        time.sleep(0.25)
        return original_save(*args, **kwargs)

    checkpoints.save_last = slow_save
    trainer.fit()
    run_logger.finish()

    import json

    records = [
        json.loads(line) for line in (run_logger.run_dir / "metrics.jsonl").read_text().splitlines()
    ]
    train = [r for r in records if r["split"] == "train"]
    # 4 samples per step in ~0.01 s of work: if the 0.25 s saves were counted this would be < 20
    assert max(r["samples_per_s"] for r in train) > 100
    assert all(r["eta_s"] < 5 for r in train)


def test_benchmark_mode_writes_no_checkpoint_at_all(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
):
    trainer, run_logger, checkpoints, saved_best = build_trainer(
        tmp_path,
        bert_encoder,
        bert_tokenizer,
        make_tiny_model,
        examples,
        save_checkpoints=False,
        max_steps=3,
        save_every_steps=1,
    )
    summary = trainer.fit()  # stops after 3 steps in the middle of the epoch
    run_logger.finish()

    assert summary["global_step"] == 3 and summary["completed"] is False
    assert not run_logger.checkpoint_dir.exists()  # no folder, no file
    assert saved_best == []

    # and a normal run of the same setup does save
    trainer, run_logger, checkpoints, saved_best = build_trainer(
        tmp_path / "normal", bert_encoder, bert_tokenizer, make_tiny_model, examples, max_steps=3
    )
    trainer.fit()
    run_logger.finish()
    assert checkpoints.last_file.exists()


def test_training_with_staging_resumes_from_the_run_copy_on_a_new_vm(
    tmp_path, bert_encoder, bert_tokenizer, make_tiny_model, examples
):
    first, logger_one, manager_one, _ = build_trainer(
        tmp_path / "runs",
        bert_encoder,
        bert_tokenizer,
        make_tiny_model,
        examples,
        staging=tmp_path / "vm1_local",
        max_steps=2,
    )
    first.fit()
    manager_one.flush()  # the copy to the "Drive" run folder finishes
    run_dir = logger_one.run_dir
    logger_one.finish(status="interrupted")
    assert (run_dir / "checkpoints" / "last" / "training_state.pt").exists()

    # "VM lost": a different local staging folder, nothing of the old one is available
    second, logger_two, _, _ = build_trainer(
        tmp_path / "runs",
        bert_encoder,
        bert_tokenizer,
        make_tiny_model,
        examples,
        staging=tmp_path / "vm2_local",
        run_dir=run_dir,
    )
    assert second.resume_if_possible()
    assert second.progress.global_step == 2
    second.fit()
    logger_two.finish()
    assert second.progress.global_step == second.total_steps
