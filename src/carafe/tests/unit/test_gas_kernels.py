"""The compiled gas-dynamics kernel against its NumPy version."""

import cunumpy as xp
import numpy as np
import pytest

from carafe.kernels.gas_sweep import kernel as gas_sweep
from carafe.kernels.mhd_sweep import LIMITER_CODES

GAMMA = 5.0 / 3.0


def _lines(seed=2):
    """Primitive variables of 7 lines of 12 cells, in normal form, some supersonic."""
    rng = np.random.default_rng(seed)
    q = rng.normal(size=(6, 12, 7))
    q[0] = rng.uniform(0.5, 2.0, (12, 7))
    q[1] = rng.uniform(0.0, 0.3, (12, 7))
    q[5] = rng.uniform(0.5, 1.0, (12, 7))
    q[2, :, 3] += 20.0  # supersonic both ways along the line
    q[2, :, 5] -= 20.0
    return q


def test_the_compiled_kernel_is_used():
    assert gas_sweep.selected() == "pyccel"


@pytest.mark.parametrize("limiter", range(len(LIMITER_CODES) - 1))
def test_sweep_matches_numpy(limiter):
    q = _lines()
    results = []
    for implementation in ("pyccel", "numpy"):
        with xp.kernels.use_host_kernel_implementation(
            implementation, package="carafe"
        ):
            flux = np.full((6, 9, 7), np.nan)
            gas_sweep(q, limiter, GAMMA, flux)
            results.append(flux)
    compiled, numpy = results
    assert np.all(np.isfinite(compiled))
    np.testing.assert_allclose(compiled, numpy, rtol=1e-12, atol=1e-11)


def test_central_slopes_match_numpy_on_smooth_lines():
    """``"none"`` (central slopes) on lines whose reconstruction stays positive."""
    x = np.linspace(0.0, 1.0, 12)
    q = np.empty((6, 12, 3))
    for line in range(3):
        q[0, :, line] = 1.0 + 0.1 * np.sin(2 * np.pi * x + line)
        q[1, :, line] = 0.05 + 0.01 * np.cos(2 * np.pi * x)
        q[2, :, line] = 0.3 * np.sin(4 * np.pi * x)
        q[3, :, line] = 0.1 * line
        q[4, :, line] = -0.2
        q[5, :, line] = 1.0 + 0.2 * np.cos(2 * np.pi * x)
    results = []
    for implementation in ("pyccel", "numpy"):
        with xp.kernels.use_host_kernel_implementation(
            implementation, package="carafe"
        ):
            flux = np.full((6, 9, 3), np.nan)
            gas_sweep(q, LIMITER_CODES.index("none"), GAMMA, flux)
            results.append(flux)
    np.testing.assert_allclose(results[0], results[1], rtol=1e-12, atol=1e-13)
