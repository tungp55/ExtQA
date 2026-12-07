"""Plain PyTorch training loop for span-prediction QA (no ``Trainer`` class).

What :class:`QATrainer` does, step by step:

1. Shuffle the training windows (a different but *reproducible* order every epoch).
2. For every micro-batch: forward under autocast (bf16 on L4 / fp16 on T4), divide the loss by
   ``grad_accum_steps``, backward.
3. After ``grad_accum_steps`` micro-batches: unscale (fp16), clip the gradient norm, optimizer
   step, linear warmup/decay LR step.
4. Every ``log_every_steps``: write a full log line (loss, lr, throughput, VRAM, ETA).
5. At the end of each epoch: evaluate on the dev set, keep the best model, save a resumable
   "last" checkpoint. ``--resume`` continues from it, also in the middle of an epoch.
"""

from __future__ import annotations

import math
import time
from contextlib import contextmanager
from typing import Callable, Iterator

import torch
from torch.utils.data import DataLoader

from extqa.config import TrainingConfig
from extqa.data.features import QACollator, QAFeatureDataset
from extqa.models.span_qa import SpanQAModel
from extqa.training.checkpoint import CheckpointManager, TrainProgress
from extqa.training.run_logger import RunLogger, format_duration
from extqa.utils.runtime import gpu_memory_gb, resolve_precision

Evaluator = Callable[[SpanQAModel], dict]
BestCallback = Callable[[SpanQAModel, dict], None]


def linear_warmup_decay(warmup_steps: int, total_steps: int) -> Callable[[int], float]:
    """LR multiplier: 0 -> 1 linearly during warmup, then 1 -> 0 linearly until the end."""

    def multiplier(step: int) -> float:
        if step < warmup_steps:
            return step / max(1, warmup_steps)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))

    return multiplier


class QATrainer:
    """Fine-tunes a :class:`SpanQAModel` on a list of training windows."""

    def __init__(
        self,
        model: SpanQAModel,
        dataset: QAFeatureDataset,
        collator: QACollator,
        config: TrainingConfig,
        run_logger: RunLogger,
        checkpoints: CheckpointManager,
        device: torch.device,
        seed: int = 42,
        evaluator: Evaluator | None = None,
        on_new_best: BestCallback | None = None,
    ) -> None:
        """
        Args:
            evaluator: Called as ``evaluator(model) -> metrics dict`` at the end of every epoch.
            on_new_best: Called as ``on_new_best(model, metrics)`` whenever the dev metric improves
                (the caller saves the best bundle there).
        """
        self.model = model.to(device)
        self.dataset = dataset
        self.collator = collator
        self.config = config
        self.logger = run_logger
        self.checkpoints = checkpoints
        self.device = device
        self.seed = seed
        self.evaluator = evaluator
        self.on_new_best = on_new_best

        self.autocast_dtype, use_scaler = resolve_precision(config.precision, device)
        self.scaler = self._make_scaler(use_scaler)

        self.batches_per_epoch = math.ceil(len(dataset) / config.batch_size)
        self.steps_per_epoch = math.ceil(self.batches_per_epoch / config.grad_accum_steps)
        self.total_steps = self.steps_per_epoch * config.epochs
        warmup_steps = int(config.warmup_ratio * self.total_steps)

        self.optimizer = self._build_optimizer()
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lr_lambda=linear_warmup_decay(warmup_steps, self.total_steps)
        )
        self.progress = TrainProgress()

        # Training time excludes evaluation and checkpoint writing (see _excluded_from_training).
        self._process_start = time.time()
        self._base_elapsed = 0.0
        self._excluded_seconds = 0.0

        if config.gradient_checkpointing:
            self.model.encoder.gradient_checkpointing_enable()

    # ------------------------------------------------------------------ setup

    def _make_scaler(self, enabled: bool):
        try:
            return torch.amp.GradScaler("cuda", enabled=enabled)
        except (AttributeError, TypeError):  # torch < 2.3
            return torch.cuda.amp.GradScaler(enabled=enabled)

    def _build_optimizer(self) -> torch.optim.Optimizer:
        """AdamW with no weight decay on biases and normalisation weights."""
        decay, no_decay = [], []
        for name, parameter in self.model.named_parameters():
            if not parameter.requires_grad:
                continue
            is_bias_or_norm = name.endswith(".bias") or "norm" in name.lower()
            (no_decay if is_bias_or_norm else decay).append(parameter)

        groups = [
            {"params": decay, "weight_decay": self.config.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ]
        return torch.optim.AdamW(groups, lr=self.config.learning_rate, betas=(0.9, 0.999), eps=1e-8)

    def _epoch_batches(self, epoch: int) -> list[list[int]]:
        """Deterministic shuffled micro-batches of dataset indices for one epoch."""
        generator = torch.Generator()
        generator.manual_seed(self.seed * 1_000_003 + epoch)
        order = torch.randperm(len(self.dataset), generator=generator).tolist()
        size = self.config.batch_size
        return [order[begin : begin + size] for begin in range(0, len(order), size)]

    # ------------------------------------------------------------------ resume

    def resume_if_possible(self) -> bool:
        """Load the latest checkpoint if the run folder has one. Returns whether it did."""
        if not self.checkpoints.has_last():
            return False

        state = self.checkpoints.load_last(map_location=self.device)
        self.model.load_state_dict(state["model"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        if state.get("scaler") is not None:
            self.scaler.load_state_dict(state["scaler"])
        self.progress = TrainProgress(**state["progress"])
        self.checkpoints.restore_rng(state)

        self.logger.info(
            "Resumed from checkpoint: epoch %d (batch %d), global step %d, best %s=%s",
            self.progress.epoch + 1,
            self.progress.batches_done_in_epoch,
            self.progress.global_step,
            self.config.metric_for_best,
            self.progress.best_metric,
        )
        return True

    # ------------------------------------------------------------------ main loop

    def fit(self) -> dict:
        """Run (or continue) training. Returns a small summary dict."""
        self._log_setup()
        self._process_start = time.time()
        self._base_elapsed = self.progress.elapsed_seconds
        self._excluded_seconds = 0.0

        stop_requested = False
        for epoch in range(self.progress.epoch, self.config.epochs):
            self.progress.epoch = epoch
            finished_epoch = self._train_epoch(epoch)
            if not finished_epoch:
                stop_requested = True  # max_steps reached in the middle of the epoch
                break

            self.progress.epoch = epoch + 1
            self.progress.batches_done_in_epoch = 0
            self.progress.elapsed_seconds = self._elapsed()
            self._end_of_epoch(epoch)

            if (
                self.config.max_steps is not None
                and self.progress.global_step >= self.config.max_steps
            ):
                stop_requested = True
                break

        if stop_requested:
            self.logger.info("Stopping early at step %d (max_steps)", self.progress.global_step)
        self.progress.elapsed_seconds = self._elapsed()
        return {
            "global_step": self.progress.global_step,
            "epochs_completed": self.progress.epoch,
            "best_metric": self.progress.best_metric,
            "best_epoch": self.progress.best_epoch,
            "train_seconds": self.progress.elapsed_seconds,
            "eval_seconds": self.progress.eval_seconds,
            "checkpoint_seconds": self.progress.checkpoint_seconds,
            "completed": not stop_requested,
        }

    def _elapsed(self) -> float:
        """Pure training time so far: wall clock minus evaluation and checkpoint writing."""
        wall = time.time() - self._process_start
        return self._base_elapsed + wall - self._excluded_seconds

    @contextmanager
    def _excluded_from_training(self, kind: str) -> Iterator["_Stopwatch"]:
        """Time a block that must not count as training time (``eval`` or ``checkpoint``).

        The duration is removed from ``train_seconds``, from the ETA and from throughput, and
        added to ``eval_seconds`` / ``checkpoint_seconds`` instead.
        """
        stopwatch = _Stopwatch()
        started = time.time()
        try:
            yield stopwatch
        finally:
            stopwatch.seconds = time.time() - started
            self._excluded_seconds += stopwatch.seconds
            if kind == "eval":
                self.progress.eval_seconds += stopwatch.seconds
            else:
                self.progress.checkpoint_seconds += stopwatch.seconds

    def _log_setup(self) -> None:
        cfg = self.config
        parameters = sum(p.numel() for p in self.model.parameters())
        self.logger.info("Model parameters: %.1fM", parameters / 1e6)
        self.logger.info(
            "Training windows: %d | micro-batch %d x accumulation %d = effective batch %d",
            len(self.dataset),
            cfg.batch_size,
            cfg.grad_accum_steps,
            cfg.batch_size * cfg.grad_accum_steps,
        )
        self.logger.info(
            "Steps: %d per epoch x %d epochs = %d total | lr %.2e | warmup %.0f%% | weight decay %g",
            self.steps_per_epoch,
            cfg.epochs,
            self.total_steps,
            cfg.learning_rate,
            100 * cfg.warmup_ratio,
            cfg.weight_decay,
        )
        precision = (
            "fp32"
            if self.autocast_dtype is None
            else str(self.autocast_dtype).replace("torch.", "")
        )
        self.logger.info(
            "Device: %s | precision: %s | gradient checkpointing: %s",
            self.device,
            precision,
            cfg.gradient_checkpointing,
        )

    # ------------------------------------------------------------------ one epoch

    def _train_epoch(self, epoch: int) -> bool:
        """Train one epoch (or its remainder after a resume). Returns False if stopped early."""
        cfg = self.config
        batches = self._epoch_batches(epoch)
        skip = self.progress.batches_done_in_epoch
        loader = DataLoader(
            self.dataset,
            batch_sampler=batches[skip:],
            collate_fn=self.collator,
            num_workers=cfg.num_workers,
            pin_memory=self.device.type == "cuda",
        )

        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        if self.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(self.device)

        interval = _IntervalStats(self.device)
        for micro_index, batch in enumerate(loader, start=skip):
            loss, tokens = self._forward_backward(batch)
            interval.add(loss.detach(), tokens, batch["input_ids"].shape[0])
            self.progress.batches_done_in_epoch = micro_index + 1
            self.progress.samples_seen += batch["input_ids"].shape[0]

            last_in_epoch = micro_index + 1 == len(batches)
            if (micro_index + 1) % cfg.grad_accum_steps != 0 and not last_in_epoch:
                continue

            grad_norm = self._optimizer_step()
            self.progress.global_step += 1
            step = self.progress.global_step

            if step % cfg.log_every_steps == 0 or step == self.total_steps:
                self._log_step(epoch, step, interval, grad_norm)
                interval = _IntervalStats(self.device)

            if cfg.save_every_steps and step % cfg.save_every_steps == 0 and not last_in_epoch:
                interval.started += self._save_last()  # saving time is not training time

            if cfg.max_steps is not None and step >= cfg.max_steps and not last_in_epoch:
                self._save_last()
                return False
        return True

    def _forward_backward(
        self, batch: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """One micro-batch: forward under autocast, scaled backward. Returns (loss, token count)."""
        batch = {name: tensor.to(self.device, non_blocking=True) for name, tensor in batch.items()}
        tokens = batch["attention_mask"].sum()

        use_autocast = self.autocast_dtype is not None
        with torch.autocast(
            device_type=self.device.type, dtype=self.autocast_dtype, enabled=use_autocast
        ):
            output = self.model(**batch)

        loss = output.loss
        self.scaler.scale(loss / self.config.grad_accum_steps).backward()
        return loss, tokens

    def _optimizer_step(self) -> torch.Tensor:
        """Unscale, clip, step the optimizer and the LR schedule. Returns the gradient norm."""
        self.scaler.unscale_(self.optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        self.scaler.step(self.optimizer)
        self.scaler.update()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)
        return grad_norm

    # ------------------------------------------------------------------ logging

    def _log_step(
        self, epoch: int, step: int, interval: "_IntervalStats", grad_norm: torch.Tensor
    ) -> None:
        stats = interval.summarize()
        if not math.isfinite(stats["loss"]):
            raise FloatingPointError(
                f"Loss became {stats['loss']} at step {step}; lower the learning rate"
            )

        learning_rate = self.scheduler.get_last_lr()[0]
        elapsed = self._elapsed()
        seconds_per_step = stats["seconds"] / max(
            1, stats["micro_batches"] / self.config.grad_accum_steps
        )
        eta = (self.total_steps - step) * seconds_per_step
        memory = gpu_memory_gb(self.device)

        self.logger.info(
            "epoch %d/%d | step %d/%d (%.1f%%) | loss %.4f | lr %.2e | grad_norm %.2f | "
            "%.1f samples/s %.0f tok/s | VRAM %.2f/%.1f GB (peak %.2f) | elapsed %s | ETA %s",
            epoch + 1,
            self.config.epochs,
            step,
            self.total_steps,
            100.0 * step / self.total_steps,
            stats["loss"],
            learning_rate,
            float(grad_norm),
            stats["samples_per_s"],
            stats["tokens_per_s"],
            memory["allocated"],
            memory["total"],
            memory["peak"],
            format_duration(elapsed),
            format_duration(eta),
        )
        self.logger.log_train_step(
            step,
            {
                "epoch": epoch + self.progress.batches_done_in_epoch / self.batches_per_epoch,
                "loss": stats["loss"],
                "lr": learning_rate,
                "grad_norm": float(grad_norm),
                "samples_per_s": stats["samples_per_s"],
                "tokens_per_s": stats["tokens_per_s"],
                "vram_allocated_gb": memory["allocated"],
                "vram_peak_gb": memory["peak"],
                "elapsed_s": elapsed,
                "eta_s": eta,
            },
        )

    # ------------------------------------------------------------------ end of epoch

    def _end_of_epoch(self, epoch: int) -> None:
        self.logger.info(
            "Epoch %d/%d finished | step %d | elapsed %s",
            epoch + 1,
            self.config.epochs,
            self.progress.global_step,
            format_duration(self.progress.elapsed_seconds),
        )

        if self.evaluator is not None:
            metrics = self._evaluate()
            self._update_best(epoch, metrics)
        self._save_last()

    def _evaluate(self) -> dict:
        with self._excluded_from_training("eval") as stopwatch:
            self.model.eval()
            metrics = self.evaluator(self.model)
            self.model.train()
        metrics = {**metrics, "eval_seconds": stopwatch.seconds}
        self.logger.log_eval("dev", self.progress.global_step, metrics)
        return metrics

    def _update_best(self, epoch: int, metrics: dict) -> None:
        key = self.config.metric_for_best
        if key not in metrics:
            raise KeyError(f"metric_for_best={key!r} not in evaluator output {sorted(metrics)}")

        value = metrics[key]
        best = self.progress.best_metric
        if best is None or value > best:
            self.progress.best_metric = float(value)
            self.progress.best_epoch = epoch + 1
            self.logger.info("New best dev %s = %.4f (epoch %d)", key, value, epoch + 1)
            if self.on_new_best is not None and self.config.save_checkpoints:
                with self._excluded_from_training("checkpoint"):
                    self.on_new_best(self.model, metrics)
        else:
            self.logger.info(
                "Dev %s = %.4f (best so far %.4f at epoch %s)",
                key,
                value,
                best,
                self.progress.best_epoch,
            )

    def _save_last(self) -> float:
        """Write the resumable checkpoint. Returns the seconds it took (0 when disabled)."""
        if not self.config.save_checkpoints:
            return 0.0
        self.progress.elapsed_seconds = self._elapsed()
        with self._excluded_from_training("checkpoint") as stopwatch:
            self.checkpoints.save_last(
                self.model, self.optimizer, self.scheduler, self.scaler, self.progress
            )
        return stopwatch.seconds


class _Stopwatch:
    """Filled in by :meth:`QATrainer._excluded_from_training` when its block ends."""

    seconds: float = 0.0


class _IntervalStats:
    """Accumulates loss / tokens / samples between two log lines without GPU syncs."""

    def __init__(self, device: torch.device) -> None:
        self.loss_sum = torch.zeros((), device=device)
        self.token_sum = torch.zeros((), device=device)
        self.micro_batches = 0
        self.samples = 0
        self.started = time.time()
        self.device = device

    def add(self, loss: torch.Tensor, tokens: torch.Tensor, samples: int) -> None:
        self.loss_sum += loss
        self.token_sum += tokens
        self.micro_batches += 1
        self.samples += samples

    def summarize(self) -> dict[str, float]:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        seconds = max(1e-9, time.time() - self.started)
        return {
            "loss": float(self.loss_sum) / max(1, self.micro_batches),
            "samples_per_s": self.samples / seconds,
            "tokens_per_s": float(self.token_sum) / seconds,
            "seconds": seconds,
            "micro_batches": self.micro_batches,
        }
