"""In-memory, randomized region growth without replacement."""

from dataclasses import dataclass
from numbers import Integral

import numpy as np


@dataclass(frozen=True)
class SamplingResult:
    labels: np.ndarray
    seeds: np.ndarray  # (row, column), in patch ID order (IDs start at 1)
    pixel_counts: np.ndarray
    patch_areas: np.ndarray
    target_area: float
    sampled_area: float
    reference_area: float
    eligible_area: float

    @property
    def actual_percentage(self) -> float:
        return 100 * self.sampled_area / self.reference_area


def sample_patches(
    eligible: np.ndarray,
    n: int,
    percentage: float,
    *,
    seed: int | None = None,
    connectivity: int = 4,
    pixel_area: float | np.ndarray = 1.0,
    reference_area: float | None = None,
) -> SamplingResult:
    """Choose n uniform distinct seeds, then randomly grow connected patches.

    At each step choose a random eligible frontier cell and assign it to a
    random neighboring patch. Stop upon reaching the target area; overshoot
    is less than one final cell's area. Each label remains connected. Distinct
    labels may touch, but never overlap. NoData/nonforest cells must be False.

    pixel_area can be scalar or broadcastable to eligible (e.g. rows x 1).
    reference_area defaults to eligible area. Uniform seed sampling is by cell,
    not weighted by physical area. Disconnected landscapes may make the target
    unreachable from the chosen seeds; in that case raise ValueError.
    """
    eligible = np.asarray(eligible, dtype=bool)
    if eligible.ndim != 2 or eligible.size == 0:
        raise ValueError("eligible must be a nonempty two-dimensional mask")
    if isinstance(n, bool) or not isinstance(n, Integral) or n < 1:
        raise ValueError("n must be a positive integer")
    if not np.isfinite(percentage) or not 0 < percentage <= 100:
        raise ValueError("percentage must be greater than 0 and at most 100")
    if connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")
    if seed is not None and (
        isinstance(seed, bool) or not isinstance(seed, Integral) or seed < 0
    ):
        raise ValueError("seed must be a nonnegative integer")
    cells = np.flatnonzero(eligible)
    if n > len(cells):
        raise ValueError(f"Requested {n} seeds but only {len(cells)} eligible cells exist")
    try:
        areas = np.broadcast_to(np.asarray(pixel_area, dtype=float), eligible.shape)
    except ValueError as exc:
        raise ValueError("pixel_area must be broadcastable to the mask shape") from exc
    eligible_areas = areas[eligible]
    if not np.all(np.isfinite(eligible_areas) & (eligible_areas > 0)):
        raise ValueError("Eligible pixel areas must be finite and positive")
    eligible_area = float(eligible_areas.sum())
    reference = eligible_area if reference_area is None else float(reference_area)
    if not np.isfinite(reference) or reference <= 0:
        raise ValueError("reference_area must be finite and positive")
    target = reference * (percentage / 100)
    tolerance = 16 * np.finfo(float).eps * max(target, eligible_area)
    if target > eligible_area + tolerance:
        raise ValueError("Target area exceeds eligible forest area; reduce percentage")

    rng = np.random.default_rng(seed)
    chosen = rng.choice(cells, size=n, replace=False)
    rows, cols = eligible.shape
    seeds = np.column_stack(np.unravel_index(chosen, eligible.shape))
    labels = np.zeros(eligible.shape, dtype=np.uint32)
    labels.flat[chosen] = np.arange(1, n + 1, dtype=np.uint32)
    counts = np.ones(n, dtype=np.int64)
    patch_areas = areas[seeds[:, 0], seeds[:, 1]].copy()
    sampled = float(patch_areas.sum())
    if sampled > target + tolerance:
        raise ValueError("The n seed cells exceed the target area; reduce n or increase percentage")

    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]

    def neighbors(cell: int):
        row, col = divmod(int(cell), cols)
        for dr, dc in offsets:
            rr, cc = row + dr, col + dc
            if 0 <= rr < rows and 0 <= cc < cols:
                yield rr * cols + cc

    # Random-access bag with swap/pop gives O(1) random removal. The queued
    # mask prevents duplicate frontier entries without a per-cell Python dict.
    frontier: list[int] = []
    queued = np.zeros(eligible.shape, dtype=bool)
    flat_labels, flat_eligible, flat_queued = labels.ravel(), eligible.ravel(), queued.ravel()

    def extend(cell: int):
        for neighbor in neighbors(cell):
            if flat_eligible[neighbor] and not flat_labels[neighbor] and not flat_queued[neighbor]:
                frontier.append(neighbor)
                flat_queued[neighbor] = True

    for cell in chosen:
        extend(int(cell))
    compensation = 0.0
    while sampled + tolerance < target and frontier:
        index = int(rng.integers(len(frontier)))
        cell = frontier[index]
        frontier[index] = frontier[-1]
        frontier.pop()
        # Uniform among adjacent patch IDs, independent of repeated contacts.
        owners = sorted({int(flat_labels[v]) for v in neighbors(cell) if flat_labels[v]})
        owner = owners[int(rng.integers(len(owners)))]
        flat_labels[cell] = owner
        area = float(areas[divmod(cell, cols)])
        counts[owner - 1] += 1
        patch_areas[owner - 1] += area
        # Compensated summation prevents accumulated rounding from making a
        # reachable 100% target appear unreachable on large/fractional grids.
        increment = area - compensation
        updated = sampled + increment
        compensation = (updated - sampled) - increment
        sampled = updated
        extend(cell)

    if sampled + tolerance < target:
        raise ValueError(
            f"Target is unreachable from the sampled seeds: reached {100 * sampled / reference:.6g}% "
            f"of the reference area, requested {percentage:g}%. "
            "Try more seeds, a different random seed, 8-connectivity, or a lower percentage."
        )
    return SamplingResult(labels, seeds, counts, patch_areas, target, sampled, reference, eligible_area)
