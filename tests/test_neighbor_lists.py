"""Neighbor lists and particle distances against a direct test of all pairs."""
import jax.numpy as jnp
import numpy as np

from jfsd import main, utils  # main sets the precision of matrix products

FAR_CUTOFF = np.sqrt(-np.log(1e-3)) / 0.5  # error_tolerance 1e-3, ewald_xi 0.5
NEAR_CUTOFF = 3.99


def pairs_by_testing_all(positions, side, cutoff):
    i, j = np.triu_indices(len(positions), 1)
    d = positions[i] - positions[j]
    d -= side * np.round(d / side)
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


def test_lists_are_rebuilt_in_time():
    """Particles move at random; the lists are updated and rebuilt as in the time loops of main.py."""
    rng, side, n = np.random.default_rng(3), 29.0, 1024
    l, box = np.full(3, side), jnp.asarray(np.eye(3) * side, jnp.float32)
    x = rng.uniform(-side / 2, side / 2, (n, 3))
    unique, _, near, _, margin = utils.cpu_nlist(x, l, FAR_CUTOFF, NEAR_CUTOFF, 2.1, 0.0)
    built_for, builds = jnp.asarray(x, jnp.float32), 1
    for _ in range(200):
        x = x + 0.1 * rng.normal(size=x.shape)
        x -= side * np.round(x / side)
        p = jnp.asarray(x, jnp.float32)
        _, near, _, some_masked = utils.update_neighborlist(n, p, FAR_CUTOFF, NEAR_CUTOFF, 2.1, unique, box)
        if not some_masked or utils.lists_are_outdated(p, built_for, box, box, margin):
            unique, _, near, _, margin = utils.cpu_nlist(x, l, FAR_CUTOFF, NEAR_CUTOFF, 2.1, 0.0)
            built_for, builds = p, builds + 1
        missing = pairs_by_testing_all(x, side, NEAR_CUTOFF - 1e-4) - pairs_in_list(near, n)
        assert not missing
    assert 1 < builds < 100
