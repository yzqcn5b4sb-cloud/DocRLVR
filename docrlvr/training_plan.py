"""Preflight arithmetic for the published batch/epoch/warmup configuration."""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class TrainingPlan:
    num_rows: int
    batch_size: int
    epochs: int
    warmup_steps: int
    updates_per_epoch: int
    total_updates: int
    warmup_completed: bool
    peak_lr_fraction_at_end: float


def estimate_training_plan(
    num_rows: int,
    batch_size: int = 32,
    epochs: int = 1,
    warmup_steps: int = 200,
) -> TrainingPlan:
    """Estimate verl update count assuming its PPO dataloader drops last batch."""
    if num_rows <= 0:
        raise ValueError("num_rows must be positive")
    if batch_size <= 0 or epochs <= 0:
        raise ValueError("batch_size and epochs must be positive")
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")

    updates_per_epoch = num_rows // batch_size
    total_updates = updates_per_epoch * epochs
    if updates_per_epoch == 0:
        raise ValueError(
            f"Dataset has {num_rows} row(s), fewer than one full batch of {batch_size}"
        )
    warmup_completed = warmup_steps == 0 or total_updates >= warmup_steps
    if warmup_steps == 0:
        lr_fraction = 1.0
    else:
        lr_fraction = min(1.0, total_updates / float(warmup_steps))
    return TrainingPlan(
        num_rows=num_rows,
        batch_size=batch_size,
        epochs=epochs,
        warmup_steps=warmup_steps,
        updates_per_epoch=updates_per_epoch,
        total_updates=total_updates,
        warmup_completed=warmup_completed,
        peak_lr_fraction_at_end=lr_fraction,
    )
