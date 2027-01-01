"""Neighbor lists and particle distances against a direct test of all pairs."""
import jax.numpy as jnp
import numpy as np
import pytest

from jfsd import main, shear, utils  # main sets the precision of matrix products

FAR_CUTOFF = np.sqrt(-np.log(1e-3)) / 0.5  # error_tolerance 1e-3, ewald_xi 0.5
NEAR_CUTOFF = 3.99


def wrap(d, side, xy=0.0):
    """Move by periods of a box whose image above is shifted by xy*side along x."""
    d = d - np.round(d[:, 1:2] / side) * side * np.array([xy, 1.0, 0.0])
    return d - side * np.round(d * np.array([1.0, 0.0, 1.0]) / side)


def pairs_by_testing_all(positions, side, cutoff, xy=0.0):
    i, j = np.triu_indices(len(positions), 1)
    d = wrap(positions[i] - positions[j], side, xy)
    near = np.sqrt((d ** 2).sum(1)) < cutoff
    return set(zip(i[near].tolist(), j[near].tolist()))


def pairs_in_list(nlist, n):
    i, j = np.asarray(nlist)
    used = (i < n) & (j < n)  # unused entries are masked with the number of particles
    pairs = [(min(a, b), max(a, b)) for a, b in zip(i[used].tolist(), j[used].tolist())]
    assert len(pairs) == len(set(pairs))  # no pair twice
    return set(pairs)


def test_lists_hold_all_pairs():
    """Boxes of one to nearly six cells on a side; the last cell of a row must not be narrower than the others."""
    rng = np.random.default_rng(1)
    for side in (11.0, 14.0, 16.0, 20.0, 21.7, 23.0, 26.0, 29.0, 32.0, 43.0):
        n = round(0.042 * side ** 3)
        x = rng.uniform(-side / 2, side / 2, (n, 3))
        _, far, near, _, _ = utils.cpu_nlist(x, np.full(3, side), FAR_CUTOFF, NEAR_CUTOFF, 2.1, 0.0)
        assert pairs_in_list(far, n) == pairs_by_testing_all(x, side, FAR_CUTOFF), side
        assert pairs_in_list(near, n) == pairs_by_testing_all(x, side, NEAR_CUTOFF), side


@pytest.mark.parametrize("xy", [0.05, 0.25, 0.5, -0.5])
def test_lists_hold_all_pairs_in_tilted_boxes(xy):
    """Shear shifts the image above the box, and thereby the cells next to each other across this face."""
    rng = np.random.default_rng(4)
    for side in (14.0, 16.0, 23.0, 29.0, 34.0, 43.0):
        n = round(0.042 * side ** 3)
        x = rng.uniform(-side / 2, side / 2, (n, 3))
        x[:, 0] += xy * x[:, 1]
        _, far, near, _, _ = utils.cpu_nlist(x, np.full(3, side), FAR_CUTOFF, NEAR_CUTOFF, 2.1, xy)
        assert pairs_in_list(far, n) == pairs_by_testing_all(x, side, FAR_CUTOFF, xy), side
        assert pairs_in_list(near, n) == pairs_by_testing_all(x, side, NEAR_CUTOFF, xy), side


def test_distances_in_single_precision():
    """With matrix products in reduced precision the error was about 1e-2 from 512 particles on."""
    rng, side = np.random.default_rng(2), 23.0
    for n in (3, 100, 512, 4096):
        x = jnp.asarray(rng.uniform(-side / 2, side / 2, (n, 3)), jnp.float32)
        i, j = rng.integers(0, n, (2, 100000))
        d = utils.displacement_fn(x[i], x[j], jnp.asarray(np.eye(3) * side, jnp.float32))
        r = np.sqrt((np.asarray(d, float) ** 2).sum(1))
        y = np.asarray(x, float)
        e = y[j] - y[i]
        e -= side * np.round(e / side)
        assert np.abs(r - np.sqrt((e ** 2).sum(1))).max() < 1e-4, n


@pytest.mark.parametrize("strain", [0.0, 0.01])
def test_lists_are_rebuilt_in_time(strain):
    """Particles move at random and with a shear flow; lists and box are updated as in the time loops of main.py."""
    rng, side, n = np.random.default_rng(3), 29.0, 1024
    l, xy, box = np.full(3, side), 0.0, jnp.asarray(np.eye(3) * side, jnp.float32)
    x = rng.uniform(-side / 2, side / 2, (n, 3))
    unique, far, _, _, margin = utils.cpu_nlist(x, l, FAR_CUTOFF, NEAR_CUTOFF, 2.1, xy)
    built_for, box_then, builds, lengths = jnp.asarray(x, jnp.float32), box, 1, {unique.shape}
    for step in range(200):
        x = x + 0.1 * rng.normal(size=x.shape)
        x[:, 0] += strain * x[:, 1]
        x = wrap(x, side, xy)
        p = jnp.asarray(x, jnp.float32)
        far, _, _, some_masked = utils.update_neighborlist(n, p, FAR_CUTOFF, NEAR_CUTOFF, 2.1, unique, box)
        if not some_masked or utils.lists_are_outdated(p, built_for, box, box_then, FAR_CUTOFF, margin):
            unique, far, _, _, margin = utils.cpu_nlist(x, l, FAR_CUTOFF, NEAR_CUTOFF, 2.1, xy)
            built_for, box_then, builds = p, box, builds + 1
            lengths.add(unique.shape)
        assert not pairs_by_testing_all(x, side, FAR_CUTOFF - 1e-4, xy) - pairs_in_list(far, n)
        if strain != 0:
            xy = float(shear.update_box_tilt_factor(1.0, strain, xy, step, 0.0))
            box = jnp.array([[side, side * xy, 0.0], [0.0, side, 0.0], [0.0, 0.0, side]])
    assert 1 < builds < 100
    assert len(lengths) <= 2  # functions that were compiled for these lengths are used again


def test_entries_that_fill_the_lists_up():
    """They are no pairs: they do not count as overlaps, nor as masked pairs when none of the true pairs is masked."""
    x, box = jnp.array([[0.0, 0.0, 0.0], [1.9, 0.0, 0.0], [0.0, 2.5, 0.0]]), jnp.eye(3) * 20.0
    unique, _, _, _, _ = utils.cpu_nlist(x, np.full(3, 20.0), FAR_CUTOFF, NEAR_CUTOFF, 2.1, 0.0)
    assert pairs_in_list(unique, 3) == {(0, 1), (0, 2), (1, 2)}
    assert utils.find_overlaps(x, 2.0, 3, unique, box) == 1
    assert not utils.update_neighborlist(3, x, FAR_CUTOFF, NEAR_CUTOFF, 2.1, unique, box)[3]
