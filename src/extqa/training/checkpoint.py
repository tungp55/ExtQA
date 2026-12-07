"""Checkpoint management: keep exactly one *latest* and one *best* checkpoint.

* ``checkpoints/last/training_state.pt``: everything needed to resume training exactly where
  it stopped (model, optimizer, LR scheduler, grad scaler, progress counters, RNG state).
* ``checkpoints/best/``: a full inference bundle (see :mod:`extqa.inference.bundle`) of the
  checkpoint with the best development score.

Files are written to a temporary name and then renamed, so a VM that is reclaimed in the
middle of a save never leaves a corrupt checkpoint behind.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch

logger = logging.getLogger(__name__)

STATE_FILE = "training_state.pt"


@dataclass
class TrainProgress:
    """Where training is. Saved with every checkpoint."""

    epoch: int = 0  # epoch in progress (0-based)
    batches_done_in_epoch: int = 0  # micro-batches already processed in that epoch
    global_step: int = 0  # optimizer steps so far
    samples_seen: int = 0
    best_metric: float | None = None
    best_epoch: int | None = None
    elapsed_seconds: float = 0.0  # training time spent before the current process started


class CheckpointManager:
    """Reads and writes the ``last`` / ``best`` checkpoints of one run."""

    def __init__(self, directory: Path) -> None:
        self.directory = Path(directory)
        self.last_dir = self.directory / "last"
        self.best_dir = self.directory / "best"

    # ------------------------------------------------------------------ last

    @property
    def last_file(self) -> Path:
        return self.last_dir / STATE_FILE

    def has_last(self) -> bool:
        return self.last_file.exists()

    def save_last(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        scaler: Any,
        progress: TrainProgress,
    ) -> None:
        """Atomically replace the latest checkpoint."""
        self.last_dir.mkdir(parents=True, exist_ok=True)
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
        temporary = self.last_file.with_suffix(".pt.tmp")
        torch.save(state, temporary)
        temporary.replace(self.last_file)
        logger.info("Saved latest checkpoint (step %d) to %s", progress.global_step, self.last_file)

    def load_last(self, map_location: str | torch.device = "cpu") -> dict[str, Any]:
        """Load the latest checkpoint dictionary.

        ``weights_only=False`` is needed because the file also holds optimizer / RNG objects;
        it is our own file, written by :meth:`save_last`.
        """
        return torch.load(self.last_file, map_location=map_location, weights_only=False)

    @staticmethod
    def restore_rng(state: dict[str, Any]) -> None:
        """Put the saved torch RNG states back (dropout masks continue the same stream)."""
        rng = state.get("rng") or {}
        if rng.get("torch") is not None:
            torch.set_rng_state(rng["torch"].cpu())
        if rng.get("cuda") is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([s.cpu() for s in rng["cuda"]])

    # ------------------------------------------------------------------ best

    def best_exists(self) -> bool:
        return (self.best_dir / "model.safetensors").exists()
