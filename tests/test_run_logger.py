"""RunLogger robustness: strict JSON, TensorBoard flushing, signals, unclean stops, git diff."""

import json
import math
import signal
import subprocess

import numpy as np
import pytest

from extqa.config import ExperimentConfig
from extqa.training.run_logger import RunLogger
from extqa.utils.jsonio import dumps_strict, sanitize_for_json


def strict_loads(text: str):
    """Parse JSON the way a strict reader does: ``Infinity`` / ``NaN`` are errors."""

    def refuse(token):
        raise ValueError(f"invalid JSON constant {token}")

    return json.loads(text, parse_constant=refuse)


def make_logger(tmp_path, **kwargs):
    kwargs.setdefault("use_tensorboard", False)
    return RunLogger(tmp_path, "unit", config=ExperimentConfig(), console=False, **kwargs)


def test_sanitize_replaces_non_finite_numbers_and_numpy_values():
    data = {
        "grad_norm": float("inf"),
        "loss": float("nan"),
        "ok": 1.5,
        "nested": [float("-inf"), {"x": np.float32("inf")}, np.int64(3)],
        "array": np.array([1.0, np.inf]),
    }
    clean = sanitize_for_json(data)
    assert clean["grad_norm"] is None and clean["loss"] is None and clean["ok"] == 1.5
    assert (
        clean["nested"][0] is None and clean["nested"][1]["x"] is None and clean["nested"][2] == 3
    )
    assert clean["array"] == [1.0, None]
    strict_loads(dumps_strict(data))  # does not raise


def test_metrics_jsonl_is_strict_json_even_with_fp16_overflow(tmp_path):
    logger = make_logger(tmp_path)
    logger.log_train_step(10, {"loss": 2.5, "grad_norm": float("inf"), "lr": 1e-5})
    logger.log_eval("dev", 10, {"f1": float("nan"), "exact_match": 50.0})
    logger.write_json("extra.json", {"value": float("inf")})
    logger.finish()

    lines = (logger.run_dir / "metrics.jsonl").read_text().splitlines()
    records = [strict_loads(line) for line in lines]  # no bare Infinity / NaN anywhere
    assert records[0]["grad_norm"] is None and records[0]["loss"] == 2.5
    assert records[1]["f1"] is None and records[1]["exact_match"] == 50.0
    assert strict_loads((logger.run_dir / "extra.json").read_text()) == {"value": None}
    strict_loads((logger.run_dir / "run.json").read_text())
    assert "Infinity" not in (logger.run_dir / "train.log").read_text()


class RecordingWriter:
    """Stands in for the TensorBoard SummaryWriter."""

    def __init__(self):
        self.events = []

    def add_scalar(self, tag, value, step):
        self.events.append(("scalar", tag, value, step))

    def flush(self):
        self.events.append(("flush",))

    def close(self):
        self.events.append(("close",))


def test_tensorboard_is_flushed_on_every_log_call_and_skips_non_finite(tmp_path):
    logger = make_logger(tmp_path)
    logger._tensorboard = RecordingWriter()
    logger.log_train_step(5, {"loss": 1.0, "grad_norm": float("inf")})
    logger.log_eval("dev", 5, {"f1": 80.0})

    events = logger._tensorboard.events
    assert ("scalar", "train/loss", 1.0, 5) in events
    assert not any(event[0] == "scalar" and event[1] == "train/grad_norm" for event in events)
    flushes = [index for index, event in enumerate(events) if event == ("flush",)]
    assert len(flushes) == 2 and flushes[0] < events.index(("scalar", "dev/f1", 80.0, 5))
    logger._tensorboard = None
    logger.close()


def test_sigterm_marks_the_run_interrupted_and_stops(tmp_path):
    previous = signal.getsignal(signal.SIGTERM)
    logger = make_logger(tmp_path, install_signal_handlers=True)
    assert signal.getsignal(signal.SIGTERM) != previous

    with pytest.raises(SystemExit) as stop:
        signal.raise_signal(signal.SIGTERM)
    assert stop.value.code == 128 + signal.SIGTERM

    info = json.loads((logger.run_dir / "run.json").read_text())
    assert info["status"] == "interrupted" and info["interrupted_by"] == "SIGTERM"
    assert info["end_time"]

    logger.finish(status="failed")  # what an `except BaseException` handler would pass
    assert json.loads((logger.run_dir / "run.json").read_text())["status"] == "interrupted"
    assert signal.getsignal(signal.SIGTERM) == previous  # restored on close


def test_sigint_raises_keyboard_interrupt_and_marks_interrupted(tmp_path):
    logger = make_logger(tmp_path, install_signal_handlers=True)
    with pytest.raises(KeyboardInterrupt):
        signal.raise_signal(signal.SIGINT)
    assert json.loads((logger.run_dir / "run.json").read_text())["status"] == "interrupted"
    logger.finish(status="interrupted")


def test_resume_notes_a_previous_unclean_stop(tmp_path):
    first = make_logger(tmp_path)  # never finished: like kill -9 or a lost VM
    first.close()
    assert json.loads((first.run_dir / "run.json").read_text())["status"] == "running"

    second = make_logger(tmp_path, resume_dir=first.run_dir)
    info = json.loads((second.run_dir / "run.json").read_text())
    assert info["resumes"][0]["previous_status"] == "running"
    assert info["resumes"][0]["unclean_stop"] is True
    assert "did not stop cleanly" in (second.run_dir / "train.log").read_text()
    second.finish()

    third = make_logger(tmp_path, resume_dir=first.run_dir)
    info = json.loads((third.run_dir / "run.json").read_text())
    assert info["resumes"][1]["previous_status"] == "completed"
    assert info["resumes"][1]["unclean_stop"] is False
    third.finish()


def git(repo, *args):
    subprocess.run(
        ["git", "-c", "user.name=t", "-c", "user.email=t@example.com", "-C", str(repo), *args],
        check=True,
        capture_output=True,
    )


def test_dirty_git_tree_is_saved_as_a_patch(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    (repo / "model.py").write_text("LEARNING_RATE = 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", "init")

    clean = make_logger(tmp_path / "clean_runs", repo_dir=repo)
    clean.finish()
    assert json.loads((clean.run_dir / "run.json").read_text())["git_dirty"] is False
    assert not (clean.run_dir / "git_diff.patch").exists()

    (repo / "model.py").write_text("LEARNING_RATE = 2\n")  # uncommitted change
    (repo / "notes.txt").write_text("untracked")
    dirty = make_logger(tmp_path / "dirty_runs", repo_dir=repo)
    dirty.finish()
    info = json.loads((dirty.run_dir / "run.json").read_text())
    assert info["git_dirty"] is True and "notes.txt" in info["git_untracked"]
    patch = (dirty.run_dir / "git_diff.patch").read_text()
    assert "-LEARNING_RATE = 1" in patch and "+LEARNING_RATE = 2" in patch
    assert math.isfinite(info["duration_seconds"])
