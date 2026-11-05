from collections import deque

import numpy as np
import pytest

from flcrd_iso_sampler import sample_patches


def assert_connected(labels, patch, connectivity=4):
    coordinates = set(map(tuple, np.argwhere(labels == patch)))
    reached = {next(iter(coordinates))}
    queue = deque(reached)
    offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    if connectivity == 8:
        offsets += [(-1, -1), (-1, 1), (1, -1), (1, 1)]
    while queue:
        row, col = queue.popleft()
        for dr, dc in offsets:
            neighbor = (row + dr, col + dc)
            if neighbor in coordinates and neighbor not in reached:
                reached.add(neighbor)
                queue.append(neighbor)
    assert reached == coordinates


@pytest.mark.parametrize("connectivity", [4, 8])
@pytest.mark.parametrize("seed", [0, 1, 19, 100])
def test_growth_area_seeds_and_connectivity(seed, connectivity):
    forest = np.ones((20, 30), dtype=bool)
    forest[4:10, 8:12] = False
    result = sample_patches(forest, 7, 23.4, seed=seed, connectivity=connectivity, pixel_area=900)
    selected = result.labels > 0
    assert not np.any(selected & ~forest)
    assert result.target_area <= result.sampled_area < result.target_area + 900
    assert result.pixel_counts.sum() == selected.sum()
    assert result.patch_areas.sum() == pytest.approx(result.sampled_area)
    assert len(set(map(tuple, result.seeds))) == 7
    assert set(np.unique(result.labels)) == set(range(8))
    for patch, (row, col) in enumerate(result.seeds, start=1):
        assert result.labels[row, col] == patch
        assert_connected(result.labels, patch, connectivity)


def test_reproducible_without_changing_global_rng():
    forest = np.ones((20, 20), dtype=bool)
    np.random.seed(42)
    expected = np.random.random()
    np.random.seed(42)
    first = sample_patches(forest, 3, 30, seed=123)
    assert np.random.random() == expected
    second = sample_patches(forest, 3, 30, seed=123)
    other = sample_patches(forest, 3, 30, seed=124)
    np.testing.assert_array_equal(first.labels, second.labels)
    assert not np.array_equal(first.labels, other.labels)


def test_full_coverage_and_one_cell_seed():
    full = sample_patches(np.ones((12, 13), bool), 4, 100, seed=1)
    assert full.actual_percentage == 100
    assert np.all(full.labels)
    single = sample_patches(np.ones((1, 1), bool), 1, 100, seed=1)
    assert single.labels.tolist() == [[1]]


def test_variable_cell_area():
    forest = np.ones((10, 10), dtype=bool)
    areas = np.linspace(1, 10, 10)[:, None]
    result = sample_patches(forest, 3, 25, seed=2, pixel_area=areas)
    measured = np.broadcast_to(areas, forest.shape)[result.labels > 0].sum()
    assert result.sampled_area == pytest.approx(measured)
    assert result.target_area <= measured < result.target_area + areas.max()


def test_fractional_area_full_coverage_does_not_accumulate_roundoff():
    result = sample_patches(np.ones((100, 100), bool), 5, 100, seed=0, pixel_area=0.7)
    assert np.count_nonzero(result.labels) == 10000
    assert result.sampled_area == pytest.approx(7000)


def test_disconnected_target_fails_and_diagonal_connectivity_works():
    forest = np.eye(5, dtype=bool)
    with pytest.raises(ValueError, match="unreachable"):
        sample_patches(forest, 1, 100, seed=1)
    result = sample_patches(forest, 1, 100, seed=1, connectivity=8)
    assert np.count_nonzero(result.labels) == 5
    assert_connected(result.labels, 1, 8)


@pytest.mark.parametrize("kwargs,match", [
    ({"n": 0}, "positive integer"),
    ({"n": 1.5}, "positive integer"),
    ({"n": True}, "positive integer"),
    ({"n": 101}, "eligible cells"),
    ({"percentage": 0}, "percentage"),
    ({"percentage": 101}, "percentage"),
    ({"percentage": float("nan")}, "percentage"),
    ({"percentage": 1}, "seed cells exceed"),
    ({"seed": -1}, "nonnegative"),
    ({"connectivity": 6}, "connectivity"),
    ({"pixel_area": -1}, "positive"),
    ({"pixel_area": np.ones((3, 4))}, "broadcastable"),
    ({"reference_area": 1000}, "exceeds eligible"),
])
def test_invalid_parameters(kwargs, match):
    parameters = dict(n=2, percentage=30, seed=0)
    parameters.update(kwargs)
    with pytest.raises(ValueError, match=match):
        sample_patches(np.ones((10, 10), bool), **parameters)


def test_empty_and_invalid_mask():
    with pytest.raises(ValueError, match="eligible cells"):
        sample_patches(np.zeros((2, 2), bool), 1, 10)
    with pytest.raises(ValueError, match="two-dimensional"):
        sample_patches(np.ones(5, bool), 1, 10)
