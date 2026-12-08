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


ALLOCATIONS = ("proportional", "equal")


def allocate_quotas(
    sizes: dict[Hashable, int],
    n: int,
    allocation: str = "proportional",
    min_per_stratum: int = 1,
    seed: int = 0,
) -> dict[Hashable, int]:
    """How many units each stratum contributes to a sample of ``n`` units.

    * ``proportional``: ``n * size / total`` per stratum (keeps the source distribution).
    * ``equal``: the same number per stratum, as far as the strata are big enough
      (small strata give everything they have and the others make up the difference).

    Every stratum gets at least ``min_per_stratum`` units (or all it has) as long as ``n`` is large
    enough for that. If ``n`` is smaller, the strata that get a unit are chosen with ``seed``.
    Remaining units go one at a time to the stratum that is furthest below its ideal share
    (ties: sorted order), so the result is deterministic.
    """
    if allocation not in ALLOCATIONS:
        raise ValueError(f"allocation must be one of {ALLOCATIONS}, got {allocation!r}")
    if n < 0:
        raise ValueError("n must be >= 0")
    total = sum(sizes.values())
    if n >= total:
        return dict(sizes)

    strata = sorted(sizes, key=str)
    base = {s: min(max(0, min_per_stratum), sizes[s]) for s in strata}
    quota = {s: 0 for s in strata}

    if sum(base.values()) > n:  # not enough budget for the floor: random strata get their floor
        order = list(strata)
        random.Random(f"{seed}:strata").shuffle(order)
        remaining = n
        for stratum in order:
            take = min(base[stratum], remaining)
            quota[stratum] = take
            remaining -= take
            if remaining == 0:
                break
        return quota

    quota = dict(base)
    ideal = {
        s: (n / len(strata) if allocation == "equal" else n * sizes[s] / total) for s in strata
    }
    for _ in range(n - sum(quota.values())):
        open_strata = [s for s in strata if quota[s] < sizes[s]]
        best = max(open_strata, key=lambda s: ideal[s] - quota[s])  # first max = sorted order
        quota[best] += 1
    return quota


def stratified_sample_units(
    items: Sequence[T],
    n_units: int,
    seed: int,
    stratum_key: Callable[[T], Hashable],
    unit_key: Callable[[T], Hashable] | None = None,
    allocation: str = "proportional",
    min_per_stratum: int = 1,
) -> list[T]:
    """Sample ``n_units`` whole units, stratified by ``stratum_key`` (for example the article title).

    A *unit* is a group of items that always travel together: one question with all its
    ViQuAD-Long variants (``unit_key``). Without ``unit_key`` every item is its own unit.
    The stratum of a unit is the stratum of its first item.

    Compared with "the first N rows" (datasets are sorted by title, so the first rows cover very
    few articles) this covers as many titles as the budget allows, see :func:`allocate_quotas`.

    Deterministic for a given ``seed`` and independent of the order of ``items``: units are
    sorted by key before the seeded shuffle. The result is returned in a seeded random order
    (units are not contiguous by title), items of one unit keep their relative order. If
    ``n_units`` is at least the number of units, all items are returned (also shuffled).
    """
    members: dict[Hashable, list[T]] = {}
    for index, item in enumerate(items):
        members.setdefault(unit_key(item) if unit_key else index, []).append(item)

    by_stratum: dict[Hashable, list[Hashable]] = defaultdict(list)
    for unit, unit_items in members.items():
        by_stratum[stratum_key(unit_items[0])].append(unit)

    quotas = allocate_quotas(
        {s: len(units) for s, units in by_stratum.items()},
        n_units,
        allocation=allocation,
        min_per_stratum=min_per_stratum,
        seed=seed,
    )

    chosen: list[Hashable] = []
    for stratum in sorted(by_stratum, key=str):
        units = sorted(by_stratum[stratum], key=str)
        random.Random(f"{seed}:{stratum}").shuffle(units)
        chosen.extend(units[: quotas[stratum]])

    chosen.sort(key=str)
    random.Random(f"{seed}:order").shuffle(chosen)
    return [item for unit in chosen for item in members[unit]]
