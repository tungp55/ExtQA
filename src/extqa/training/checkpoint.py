"""Checkpoint management: keep exactly one *latest* and one *best* checkpoint.

* ``checkpoints/last/training_state.pt``: everything needed to resume training exactly where
  it stopped (model, optimizer, LR scheduler, grad scaler, progress counters, RNG state).
* ``checkpoints/best/``: a full inference bundle (see :mod:`extqa.inference.bundle`) of the
  checkpoint with the best development score.
* ``export/``: the fp16 bundle written at the end of training.

Staging on a local disk
-----------------------
Writing a 3 GB file straight into a Google Drive mount stalls training for minutes (the GPU is
billed while idle). With a *staging directory* (a fast local disk of the VM) every checkpoint is
first written there, then copied to the run folder by a background thread:

* only one copy runs at a time, so the same file is never copied twice concurrently;
* a request for a file whose previous copy has not started yet replaces that request (only the
  newest version is worth copying);
* a copy goes to ``<name>.copying`` and is renamed only after its size was verified, so the run
  folder never contains a half-written checkpoint;
* the copy thread is not a daemon thread, so Python waits for it before the process exits;
  :meth:`CheckpointManager.flush` waits explicitly and raises if a copy failed.

Without a staging directory files are written directly (and synchronously) to the run folder.
"""

from __future__ import annotations

import logging
import os
import shutil
import threading
from collections import OrderedDict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

STATE_FILE = "training_state.pt"
BEST_MARKER = "model.safetensors"  # present once a bundle is complete
META_FILE = "extqa_meta.json"
COPY_SUFFIX = ".copying"
COPY_BLOCK_BYTES = 16 * 1024 * 1024


@dataclass
class TrainProgress:
    """Where training is. Saved with every checkpoint."""

    epoch: int = 0  # epoch in progress (0-based)
    batches_done_in_epoch: int = 0  # micro-batches already processed in that epoch
    global_step: int = 0  # optimizer steps so far
    samples_seen: int = 0
    best_metric: float | None = None
    best_epoch: int | None = None
    elapsed_seconds: float = 0.0  # pure training time before the current process started
    eval_seconds: float = 0.0  # time spent evaluating (excluded from elapsed_seconds)
    checkpoint_seconds: float = 0.0  # time spent writing checkpoints (excluded as well)


# --------------------------------------------------------------------------- #
# Background copy
# --------------------------------------------------------------------------- #


def copy_verified(source: Path, destination: Path) -> int:
    """Copy ``source`` to ``destination`` through a temporary name and verify the size.

    The source is opened once and read through that handle, so if a newer checkpoint replaces
    the file while the (slow) copy is running, this copy still reads one consistent version.

    Returns:
        The number of bytes copied.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.name + COPY_SUFFIX)
    with open(source, "rb") as reader:
        expected = os.fstat(reader.fileno()).st_size
        with open(temporary, "wb") as writer:
            shutil.copyfileobj(reader, writer, COPY_BLOCK_BYTES)

    copied = temporary.stat().st_size
    if copied != expected:
        temporary.unlink(missing_ok=True)
        raise OSError(f"Copy of {source} is incomplete: {copied} of {expected} bytes")
    temporary.replace(destination)

    final_size = destination.stat().st_size
    if final_size != expected:
        raise OSError(f"{destination} has {final_size} bytes after the copy, expected {expected}")
    return expected


class BackgroundCopier:
    """Copies files one at a time in a background thread (see module docstring)."""

    def __init__(self) -> None:
        self._condition = threading.Condition()
        self._pending: OrderedDict[Path, Path] = OrderedDict()  # destination -> source
        self._running: Path | None = None  # destination being copied right now
        self._thread: threading.Thread | None = None
        self.errors: list[str] = []
        self.bytes_copied = 0

    def submit(self, source: Path, destination: Path) -> None:
        """Queue a copy. A queued, not yet started copy to the same destination is replaced."""
        with self._condition:
            self._pending[Path(destination)] = Path(source)
            if self._thread is None:
                # Not a daemon: the interpreter waits for running copies before it exits.
                self._thread = threading.Thread(target=self._work, name="checkpoint-copy")
                self._thread.start()

    def wait(self) -> None:
        """Block until every queued copy is finished. Raises if any copy failed."""
        with self._condition:
            self._condition.wait_for(lambda: not self._pending and self._running is None)
            errors, self.errors = self.errors, []
        if errors:
            raise RuntimeError("Background checkpoint copy failed: " + "; ".join(errors))

    @property
    def busy(self) -> bool:
        with self._condition:
            return bool(self._pending) or self._running is not None

    def _work(self) -> None:
        while True:
            with self._condition:
                if not self._pending:
                    self._thread = None
                    self._condition.notify_all()
                    return
                destination, source = self._pending.popitem(last=False)
                self._running = destination

            try:
                size = copy_verified(source, destination)
                self.bytes_copied += size
                logger.info("Copied %s (%.1f MB) to %s", source.name, size / 1e6, destination)
            except Exception as error:  # noqa: BLE001 - reported by wait()
                logger.error("Copy %s -> %s failed: %r", source, destination, error)
                self.errors.append(f"{source} -> {destination}: {error!r}")
            finally:
                with self._condition:
                    self._running = None
                    self._condition.notify_all()


# --------------------------------------------------------------------------- #
# Checkpoint manager
# --------------------------------------------------------------------------- #


class CheckpointManager:
    """Reads and writes the ``last`` / ``best`` checkpoints and the ``export`` of one run."""

    def __init__(
        self,
        directory: Path,
        staging_dir: Path | None = None,
        export_dir: Path | None = None,
    ) -> None:
        """
        Args:
            directory: ``<run>/checkpoints`` (the final location, usually on Drive).
            staging_dir: Fast local folder for this run. ``None`` writes directly to ``directory``.
            export_dir: Final location of the fp16 export (default ``<run>/export``).
        """
        self.directory = Path(directory)
        self.last_dir = self.directory / "last"
        self.best_dir = self.directory / "best"
        self.export_dir = Path(export_dir) if export_dir else self.directory.parent / "export"

        self.staging_dir = Path(staging_dir) if staging_dir else None
        self.copier = BackgroundCopier() if self.staging_dir else None
        self._clean_interrupted_copies()

    # ------------------------------------------------------------------ locations

    @property
    def uses_staging(self) -> bool:
        return self.staging_dir is not None

    @property
    def last_write_dir(self) -> Path:
        return self.staging_dir / "last" if self.staging_dir else self.last_dir

    @property
    def best_write_dir(self) -> Path:
        return self.staging_dir / "best" if self.staging_dir else self.best_dir

    @property
    def export_write_dir(self) -> Path:
        return self.staging_dir / "export" if self.staging_dir else self.export_dir

    @property
    def last_file(self) -> Path:
        """The final (run folder) location of the latest checkpoint."""
        return self.last_dir / STATE_FILE

    def _clean_interrupted_copies(self) -> None:
        """Remove half-written ``*.copying`` / ``*.tmp`` files left by a killed process."""
        roots = [self.directory, self.export_dir] + ([self.staging_dir] if self.staging_dir else [])
        for root in roots:
            if not root.exists():
                continue
            for pattern in (f"*{COPY_SUFFIX}", "*.tmp"):
                for leftover in root.rglob(pattern):
                    leftover.unlink(missing_ok=True)

    # ------------------------------------------------------------------ last

    def _latest_last_file(self) -> Path | None:
        """Newest complete ``training_state.pt`` (the staged copy can be newer than Drive's)."""
        candidates = [self.last_write_dir / STATE_FILE, self.last_file]
        existing = [path for path in dict.fromkeys(candidates) if path.exists()]
        return max(existing, key=lambda path: path.stat().st_mtime) if existing else None

    def has_last(self) -> bool:
        return self._latest_last_file() is not None

    def save_last(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: Any,
        progress: TrainProgress,
    ) -> None:
        """Atomically replace the latest checkpoint (locally first, then copied to the run folder)."""
        target_dir = self.last_write_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        state = {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None and scaler.is_enabled() else None,
            "progress": asdict(progress),
            "rng": {
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        target = target_dir / STATE_FILE
        temporary = target.with_suffix(".pt.tmp")
        torch.save(state, temporary)
        temporary.replace(target)
        logger.info("Saved latest checkpoint (step %d) to %s", progress.global_step, target)

        if self.copier is not None:
            self.copier.submit(target, self.last_file)

    def load_last(self, map_location: str | torch.device = "cpu") -> dict[str, Any]:
        """Load the latest checkpoint dictionary.

        ``weights_only=False`` is needed because the file also holds optimizer / RNG objects;
        it is our own file, written by :meth:`save_last`.
        """
        path = self._latest_last_file()
        if path is None:
            raise FileNotFoundError(
                f"No checkpoint found in {self.last_write_dir} or {self.last_dir}"
            )
        logger.info("Loading checkpoint %s", path)
        return torch.load(path, map_location=map_location, weights_only=False)

    @staticmethod
    def restore_rng(state: dict[str, Any]) -> None:
        """Put the saved torch RNG states back (dropout masks continue the same stream)."""
        rng = state.get("rng") or {}
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"].cpu())
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])

    # ------------------------------------------------------------------ best / export

    def best_exists(self) -> bool:
        return any((path / BEST_MARKER).exists() for path in (self.best_write_dir, self.best_dir))

    def best_read_dir(self) -> Path:
        """Folder to load the best bundle from (the local staged copy when there is one)."""
        if (self.best_write_dir / BEST_MARKER).exists():
            return self.best_write_dir
        return self.best_dir

    def publish_best(self) -> None:
        """Start copying the staged best bundle to the run folder (no-op without staging)."""
        self._publish(self.best_write_dir, self.best_dir)

    def publish_export(self) -> None:
        """Start copying the staged fp16 export to the run folder (no-op without staging)."""
        self._publish(self.export_write_dir, self.export_dir)

    def _publish(self, source_dir: Path, destination_dir: Path) -> None:
        if self.copier is None:
            return
        files = [path for path in source_dir.iterdir() if path.is_file()]
        # Weights first and the small metadata file last, so the metadata describes finished weights.
        files.sort(key=lambda path: (path.name != BEST_MARKER, path.name == META_FILE, path.name))
        for path in files:
            self.copier.submit(path, destination_dir / path.name)

    # ------------------------------------------------------------------ lifecycle

    def flush(self) -> None:
        """Wait until every background copy is finished (and verified). Raises on failure."""
        if self.copier is not None:
            self.copier.wait()

    def delete_last(self) -> None:
        """Remove the resumable checkpoint (call after :meth:`flush` on a successful run)."""
        for directory in {self.last_dir, self.last_write_dir}:
            if directory.exists():
                shutil.rmtree(directory)
                logger.info("Deleted %s", directory)
