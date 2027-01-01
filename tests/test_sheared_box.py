"""Sheared suspensions: the tilt of the box has to fit the positions in every part of a time step."""
import jax.numpy as jnp
import numpy as np
import pytest

from jfsd import main


def separate_spheres(n, side, rng):
    """Random positions in a box of this side, no two closer than 2.1 radii."""
    x = rng.uniform(-side / 2, side / 2, (1, 3))
    while len(x) < n:
        y = rng.uniform(-side / 2, side / 2, 3)
        d = x - y
        d -= side * np.round(d / side)
        if (d ** 2).sum(1).min() > 2.1 ** 2:
            x = np.vstack([x, y])
    return x


@pytest.mark.parametrize("hydrodynamics", [1, 2])
def test_velocities_do_not_depend_on_the_origin(hydrodynamics):
    """A shift of all spheres along the velocity gradient changes nothing but the frame.

    The first step is done in an upright box, the second one in a tilted box. If distances to the grid nodes belong to
    another tilt than the nodes themselves, the far field is that of displaced spheres, and how far they are displaced
    depends on their height in the box.
    """
    n, side = 64, 16.0
    x = separate_spheres(n, side, np.random.default_rng(6))
    velocities = []
    for shift in (0.0, 0.3 * side):
        y = x + np.array([0.0, shift, 0.0])
        y -= side * np.round(y / side)
        _, _, v, _ = main.main(
            2, 1, 0.01, side, side, side, n, 0.5,
            0., 1, 0.5, 0.001, 0., 0, 0.,
            jnp.array(y),
            0, 0, 0, 0, 1.0, 0.,
            None, 0, 1, 0, jnp.zeros((n, 3)).at[:, 2].set(1.0), jnp.zeros((n, 3)),
            hydrodynamics, 0, 0, 0., 0.)
        velocities.append(np.asarray(v, float)[:, :, :3])
    speed = np.sqrt((velocities[0] ** 2).sum(-1).mean())
    for step in (0, 1):
        difference = velocities[1][step] - velocities[0][step]
        assert np.sqrt((difference ** 2).sum(-1).mean()) < 3e-3 * speed, step
