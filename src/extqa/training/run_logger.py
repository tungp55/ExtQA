"""Run folder + logging: the "proof of training" produced by every run.

``RunLogger`` creates ``<output_root>/<YYYYMMDD-HHMMSS>-<name>/`` containing::

    train.log         human-readable log: timestamp | level | message (kept line by line)
    metrics.jsonl     one JSON object per logged step / evaluation (for plotting)
    config.yaml       the fully resolved configuration
    run.json          git commit, GPU, python / torch versions, pip freeze, start / end time
    nvidia-smi.txt    GPU state at start and end
    tensorboard/      TensorBoard event files
    checkpoints/      written by the trainer (``last/`` and ``best/``)

Everything is flushed line by line, so a VM that gets reclaimed leaves a usable log behind.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import platform
import signal
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from extqa.config import config_to_dict, dump_config_yaml
from extqa.utils.jsonio import dumps_strict
from extqa.utils.runtime import native_bf16_supported

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def _run_command(command: list[str], cwd: Path | None = None, timeout: int = 60) -> str | None:
    """Run a command and return stdout, or ``None`` if it is missing / fails."""
    try:
        completed = subprocess.run(
            command, cwd=cwd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return completed.stdout if completed.returncode == 0 else None


def pip_freeze() -> list[str]:
    """Installed packages as ``name==version`` lines.

    Uses ``pip freeze`` when pip is available; environments without pip (e.g. ``uv venv``)
    fall back to ``importlib.metadata``, which lists the same distributions.
    """
    output = _run_command([sys.executable, "-m", "pip", "freeze"], timeout=120)
    if output and output.strip():
        return output.strip().splitlines()

    from importlib import metadata

    packages = {
        distribution.metadata["Name"]: distribution.version
        for distribution in metadata.distributions()
        if distribution.metadata["Name"]
    }
    return [
        f"{name}=={version}"
        for name, version in sorted(packages.items(), key=lambda kv: kv[0].lower())
    ]


def format_duration(seconds: float) -> str:
    """``3725`` -> ``01:02:05``."""
    seconds = max(0, int(seconds))
    hours, remainder = divmod(seconds, 3600)
    minutes, secs = divmod(remainder, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


class RunLogger:
    """Owns the run directory and every file written into it (except checkpoints)."""

    def __init__(
        self,
        output_root: Path,
        name: str,
        config: Any | None = None,
        kind: str = "train",
        resume_dir: Path | None = None,
        repo_dir: Path | None = None,
        use_tensorboard: bool = True,
        console: bool = True,
        install_signal_handlers: bool = False,
    ) -> None:
        """
        Args:
            output_root: Parent folder of all runs (a Drive path on the VM).
            name: Short run name appended to the timestamp.
            config: Config dataclass to store as ``config.yaml``.
            kind: ``train`` / ``eval`` / ``eda`` ... stored in ``run.json``.
            resume_dir: Existing run folder to continue (logs are appended).
            repo_dir: Git repository used to record the commit SHA.
            install_signal_handlers: Catch SIGINT / SIGTERM, stamp ``status: interrupted`` and the
                end time into ``run.json`` right away, then stop (scripts turn this on).
        """
        self.kind = kind
        self.name = name
        self.repo_dir = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[3]
        self.resumed = resume_dir is not None
        self.interrupted_by: str | None = None
        self._previous_signal_handlers: dict[int, Any] = {}

        if resume_dir is not None:
            self.run_dir = Path(resume_dir)
            if not self.run_dir.is_dir():
                raise FileNotFoundError(f"Cannot resume: {self.run_dir} does not exist")
        else:
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            self.run_dir = Path(output_root) / f"{stamp}-{name}"
            self.run_dir.mkdir(parents=True, exist_ok=False)

        self.run_id = self.run_dir.name
        self.checkpoint_dir = self.run_dir / "checkpoints"
        self._started_at = time.time()
        self._metrics_file = open(self.run_dir / "metrics.jsonl", "a", encoding="utf-8")
        self._tensorboard = self._open_tensorboard() if use_tensorboard else None

        # Handlers sit on the package logger, so messages from every extqa module (data
        # loaders, pipeline, ...) land in train.log too, not only the trainer's own lines.
        self._package_logger = logging.getLogger("extqa")
        self._package_logger.setLevel(logging.INFO)
        self._handlers: list[logging.Handler] = []
        self._install_handlers(console)
        self.logger = logging.getLogger("extqa.run")

        if config is not None and not self.resumed:
            dump_config_yaml(config, self.run_dir / "config.yaml")
        self._write_run_json(config)
        self._write_nvidia_smi("start" if not self.resumed else "resume")
        if install_signal_handlers:
            self._install_signal_handlers()

        self.info("Run directory: %s", self.run_dir)
        if self.resumed:
            self.info("RESUMING run %s", self.run_id)
            self._report_previous_stop()

    # ------------------------------------------------------------------ logging

    def info(self, message: str, *args: Any) -> None:
        self.logger.info(message, *args)

    def warning(self, message: str, *args: Any) -> None:
        self.logger.warning(message, *args)

    def log_train_step(self, step: int, fields: dict[str, float]) -> None:
        """Record training scalars (loss, lr, throughput ...) to JSONL and TensorBoard."""
        self._write_metric({"split": "train", "step": step, **fields})
        self._write_tensorboard("train", step, fields)

    def log_eval(self, split: str, step: int, metrics: dict[str, Any]) -> None:
        """Record evaluation metrics (``split`` is e.g. ``dev`` or ``test/xquad``)."""
        self._write_metric({"split": split, "step": step, **metrics})
        self.info("EVAL %s | step %d | %s", split, step, dumps_strict(metrics, ensure_ascii=False))
        self._write_tensorboard(split, step, metrics)

    def write_json(self, filename: str, data: Any) -> Path:
        """Write an auxiliary JSON result file (strict JSON) into the run folder."""
        path = self.run_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps_strict(data, indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    # ------------------------------------------------------------------ lifecycle

    def finish(self, status: str = "completed", extra: dict[str, Any] | None = None) -> None:
        """Stamp the end time into ``run.json`` and close all files.

        A run that was stopped by a signal always ends as ``interrupted``, whatever status the
        caller passes (the exception that unwinds the stack would otherwise say ``failed``).
        """
        if self.interrupted_by is not None:
            status = "interrupted"
        info = self._read_run_json()
        info["end_time"] = datetime.now().isoformat(timespec="seconds")
        info["status"] = status
        info["duration_seconds"] = round(
            time.time() - self._started_at + info.get("duration_seconds", 0.0), 1
        )
        if extra:
            info.setdefault("summary", {}).update(extra)
        self._save_run_json(info)
        self._write_nvidia_smi("end")
        self.info("Run finished with status=%s", status)
        self.close()

    def close(self) -> None:
        self._restore_signal_handlers()
        if self._tensorboard is not None:
            self._tensorboard.flush()
            self._tensorboard.close()
            self._tensorboard = None
        if not self._metrics_file.closed:
            self._metrics_file.close()
        for handler in self._handlers:
            handler.flush()
            handler.close()
            self._package_logger.removeHandler(handler)
        self._handlers = []

    # ------------------------------------------------------------------ internals

    def _install_handlers(self, console: bool) -> None:
        formatter = logging.Formatter(LOG_FORMAT, DATE_FORMAT)
        file_handler = logging.FileHandler(self.run_dir / "train.log", mode="a", encoding="utf-8")
        file_handler.setFormatter(formatter)
        self._handlers.append(file_handler)
        if console:
            console_handler = logging.StreamHandler(sys.stdout)
            console_handler.setFormatter(formatter)
            self._handlers.append(console_handler)
        for handler in self._handlers:
            self._package_logger.addHandler(handler)

    def _open_tensorboard(self):
        try:
            from torch.utils.tensorboard import SummaryWriter

            return SummaryWriter(log_dir=str(self.run_dir / "tensorboard"))
        except Exception:  # tensorboard not installed: the JSONL file still has everything
            return None

    def _write_metric(self, record: dict[str, Any]) -> None:
        record = {"time": datetime.now().isoformat(timespec="seconds"), **record}
        self._metrics_file.write(dumps_strict(record, ensure_ascii=False) + "\n")
        self._metrics_file.flush()

    def _write_tensorboard(self, prefix: str, step: int, values: dict[str, Any]) -> None:
        """Add the finite numeric entries as scalars and flush, so nothing is lost on a crash."""
        if self._tensorboard is None:
            return
        for key, value in values.items():
            is_number = isinstance(value, (int, float)) and not isinstance(value, bool)
            if is_number and math.isfinite(value):
                self._tensorboard.add_scalar(f"{prefix}/{key}", value, step)
        self._tensorboard.flush()

    def _read_run_json(self) -> dict[str, Any]:
        path = self.run_dir / "run.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _save_run_json(self, info: dict[str, Any]) -> None:
        (self.run_dir / "run.json").write_text(
            dumps_strict(info, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def _write_run_json(self, config: Any | None) -> None:
        """Create ``run.json`` (or append a resume entry to the existing one)."""
        info = self._read_run_json()
        now = datetime.now().isoformat(timespec="seconds")

        if info:  # resuming
            previous = info.get("status")
            info.setdefault("resumes", []).append(
                {
                    "time": now,
                    "command": sys.argv,
                    "previous_status": previous,
                    # "running" means the old process never wrote an end state (kill -9, VM lost)
                    "unclean_stop": previous == "running",
                }
            )
            info["status"] = "running"
            info.pop("end_time", None)
            self._save_run_json(info)
            self._previous_status = previous
            return

        commit = _run_command(["git", "rev-parse", "HEAD"], cwd=self.repo_dir)
        dirty = _run_command(["git", "status", "--porcelain"], cwd=self.repo_dir)
        config_text = (
            json.dumps(config_to_dict(config), sort_keys=True, default=str)
            if config is not None
            else ""
        )

        info = {
            "run_id": self.run_id,
            "name": self.name,
            "kind": self.kind,
            "project": "btl_nlp",
            "status": "running",
            "start_time": now,
            "end_time": None,
            "command": sys.argv,
            "git_commit": commit.strip() if commit else None,
            "git_dirty": bool(dirty.strip()) if dirty is not None else None,
            "git_untracked": self._git_untracked(),
            "config_hash": hashlib.sha256(config_text.encode()).hexdigest()[:16]
            if config_text
            else None,
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": self._gpu_info(),
            "pip_freeze": pip_freeze(),
        }
        self._save_run_json(info)
        if info["git_dirty"]:
            self._save_git_diff()

    def _git_untracked(self) -> list[str]:
        output = _run_command(
            ["git", "ls-files", "--others", "--exclude-standard"], cwd=self.repo_dir
        )
        return output.split()[:50] if output else []

    def _save_git_diff(self) -> None:
        """Store uncommitted changes next to the run, so a dirty-tree run stays reproducible."""
        diff = _run_command(["git", "diff", "HEAD"], cwd=self.repo_dir)
        if diff:
            (self.run_dir / "git_diff.patch").write_text(diff, encoding="utf-8")

    def _report_previous_stop(self) -> None:
        previous = getattr(self, "_previous_status", None)
        if previous == "running":
            self.warning(
                "The previous process of this run did not stop cleanly (run.json still said "
                "'running': killed or VM lost). Continuing from the last checkpoint."
            )
        elif previous:
            self.info("The previous process of this run ended with status=%s", previous)

    # ------------------------------------------------------------------ signals

    def _install_signal_handlers(self) -> None:
        """Turn SIGINT / SIGTERM into a clean 'interrupted' record plus an exception."""
        for signum in (signal.SIGINT, signal.SIGTERM):
            try:
                self._previous_signal_handlers[signum] = signal.signal(signum, self._on_signal)
            except ValueError:  # not in the main thread (e.g. under a test runner thread)
                return

    def _restore_signal_handlers(self) -> None:
        for signum, handler in self._previous_signal_handlers.items():
            try:
                signal.signal(signum, handler)
            except (ValueError, TypeError):
                pass
        self._previous_signal_handlers = {}

    def _on_signal(self, signum: int, frame: Any) -> None:
        name = signal.Signals(signum).name
        self.interrupted_by = name
        info = self._read_run_json()
        info["status"] = "interrupted"
        info["interrupted_by"] = name
        info["end_time"] = datetime.now().isoformat(timespec="seconds")
        self._save_run_json(info)
        self.warning(
            "Received %s: run marked as interrupted; resume with --resume %s", name, self.run_dir
        )
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    @staticmethod
    def _gpu_info() -> dict[str, Any]:
        if not torch.cuda.is_available():
            return {"available": False}
        properties = torch.cuda.get_device_properties(0)
        return {
            "available": True,
            "name": properties.name,
            "total_memory_gb": round(properties.total_memory / 1024**3, 2),
            "compute_capability": f"{properties.major}.{properties.minor}",
            "bf16_supported": native_bf16_supported(0),
            "count": torch.cuda.device_count(),
        }

    def _write_nvidia_smi(self, label: str) -> None:
        """Append the output of ``nvidia-smi`` (or a note if it is missing) to nvidia-smi.txt."""
        output = _run_command(["nvidia-smi"], timeout=30)
        stamp = datetime.now().strftime(DATE_FORMAT)
        with open(self.run_dir / "nvidia-smi.txt", "a", encoding="utf-8") as handle:
            handle.write(f"===== {label} @ {stamp} =====\n")
            handle.write(output if output else "nvidia-smi not available on this machine\n")
            handle.write("\n")
