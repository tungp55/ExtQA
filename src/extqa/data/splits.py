"""Deterministic, group-aware dataset splitting."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Hashable, Sequence, TypeVar

T = TypeVar("T")


def split_by_group(
    items: Sequence[T],
    fraction: float,
    seed: int,
    key: Callable[[T], Hashable],
) -> tuple[list[T], list[T]]:
    """Split ``items`` into ``(rest, held_out)`` so that no group is in both parts.

    Groups (e.g. Wikipedia article titles) are shuffled with ``seed`` and moved to the held-out
    part until it holds at least ``fraction`` of all items. Items keep their original relative
    order inside each part, so the result is fully deterministic for a given seed.

    Args:
        items: The sequence to split.
        fraction: Target size of the held-out part, in (0, 1).
        seed: Seed of the group shuffle.
        key: Function mapping an item to its group id.
    """
    if not 0.0 < fraction < 1.0:
        raise ValueError(f"fraction must be in (0, 1), got {fraction}")

    members: dict[Hashable, list[int]] = defaultdict(list)
    for index, item in enumerate(items):
        members[key(item)].append(index)

    groups = sorted(members, key=str)  # stable base order before shuffling
    random.Random(seed).shuffle(groups)

    target_size = fraction * len(items)
    held_out_indices: set[int] = set()
    for group in groups:
        if len(held_out_indices) >= target_size:
            break
        held_out_indices.update(members[group])

    rest = [item for index, item in enumerate(items) if index not in held_out_indices]
    held_out = [item for index, item in enumerate(items) if index in held_out_indices]
    return rest, held_out
