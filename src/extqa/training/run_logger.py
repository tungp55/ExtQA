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
import platform
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import torch

from extqa.config import config_to_dict, dump_config_yaml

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
    ) -> None:
        """
        Args:
            output_root: Parent folder of all runs (a Drive path on the VM).
            name: Short run name appended to the timestamp.
            config: Config dataclass to store as ``config.yaml``.
            kind: ``train`` / ``eval`` / ``eda`` ... stored in ``run.json``.
            resume_dir: Existing run folder to continue (logs are appended).
            repo_dir: Git repository used to record the commit SHA.
        """
        self.kind = kind
        self.name = name
        self.repo_dir = Path(repo_dir) if repo_dir else Path(__file__).resolve().parents[3]
        self.resumed = resume_dir is not None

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

        self.info("Run directory: %s", self.run_dir)
        if self.resumed:
            self.info("RESUMING run %s", self.run_id)

    # ------------------------------------------------------------------ logging

    def info(self, message: str, *args: Any) -> None:
        self.logger.info(message, *args)

    def warning(self, message: str, *args: Any) -> None:
        self.logger.warning(message, *args)

    def log_train_step(self, step: int, fields: dict[str, float]) -> None:
        """Record training scalars (loss, lr, throughput ...) to JSONL and TensorBoard."""
        self._write_metric({"split": "train", "step": step, **fields})
        if self._tensorboard is not None:
            for key, value in fields.items():
                if isinstance(value, (int, float)):
                    self._tensorboard.add_scalar(f"train/{key}", value, step)

    def log_eval(self, split: str, step: int, metrics: dict[str, Any]) -> None:
        """Record evaluation metrics (``split`` is e.g. ``dev`` or ``test/xquad``)."""
        self._write_metric({"split": split, "step": step, **metrics})
        self.info(
            "EVAL %s | step %d | %s",
            split,
            step,
            json.dumps(metrics, ensure_ascii=False, default=float),
        )
        if self._tensorboard is not None:
            for key, value in metrics.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    self._tensorboard.add_scalar(f"{split}/{key}", value, step)

    def write_json(self, filename: str, data: Any) -> Path:
        """Write an auxiliary JSON result file into the run folder."""
        path = self.run_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False, default=float), encoding="utf-8"
        )
        return path

    # ------------------------------------------------------------------ lifecycle

    def finish(self, status: str = "completed", extra: dict[str, Any] | None = None) -> None:
        """Stamp the end time into ``run.json`` and close all files."""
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
        self._metrics_file.write(json.dumps(record, ensure_ascii=False, default=float) + "\n")
        self._metrics_file.flush()

    def _read_run_json(self) -> dict[str, Any]:
        path = self.run_dir / "run.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}

    def _save_run_json(self, info: dict[str, Any]) -> None:
        (self.run_dir / "run.json").write_text(
            json.dumps(info, indent=2, ensure_ascii=False, default=str), encoding="utf-8"
        )

    def _write_run_json(self, config: Any | None) -> None:
        """Create ``run.json`` (or append a resume entry to the existing one)."""
        info = self._read_run_json()
        now = datetime.now().isoformat(timespec="seconds")

        if info:  # resuming
            info.setdefault("resumes", []).append({"time": now, "command": sys.argv})
            info["status"] = "running"
            info.pop("end_time", None)
            self._save_run_json(info)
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
            "project": "BTL_NLP",
            "status": "running",
            "start_time": now,
            "end_time": None,
            "command": sys.argv,
            "git_commit": commit.strip() if commit else None,
            "git_dirty": bool(dirty.strip()) if dirty is not None else None,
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
            "bf16_supported": torch.cuda.is_bf16_supported(),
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
