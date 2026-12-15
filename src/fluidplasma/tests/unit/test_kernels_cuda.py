"""The CUDA versions of fluidplasma's kernels against the Pyccel ones.

Each kernel is run on the host (Pyccel) and on the device (CUDA) with the same
arguments and the results compared: the sweeps, the primitive variables and the
bad-cell count, the rates, the resistive and conductive terms and the CT-contact
field. Skipped without CuPy and a GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("cupy")
import cupy as cp  # noqa: E402

from fluidplasma.kernels.ct_contact import kernel as ct_contact  # noqa: E402
from fluidplasma.kernels.gas_sweep import kernel as gas_sweep  # noqa: E402
from fluidplasma.kernels.mhd_conductive import kernel as mhd_conductive  # noqa: E402
from fluidplasma.kernels.mhd_primitive import kernel as mhd_primitive  # noqa: E402
from fluidplasma.kernels.mhd_rate import kernel as mhd_rate  # noqa: E402
from fluidplasma.kernels.mhd_resistive import kernel as mhd_resistive  # noqa: E402
from fluidplasma.kernels.mhd_sweep import kernel as mhd_sweep  # noqa: E402

GAMMA = 5.0 / 3.0
SHAPE = (13, 9)


def _block(seed=1):
    """Primitive variables of a haloed block with a near-vacuum cell and a zero B_n."""
    rng = np.random.default_rng(seed)
    nx, ny = SHAPE
    prim = rng.normal(size=(8, nx, ny))
    prim[0] = rng.uniform(0.5, 2.0, SHAPE)
    prim[4] = rng.uniform(0.1, 1.0, SHAPE)
    prim[1, :, 6] += 30.0  # supersonic rows, both ways along y
    prim[2, 8, :] -= 30.0
    prim[4, 5, 3] = 1.0e-3  # its slopes would give a negative pressure
    bxf = rng.normal(size=(nx + 1, ny))
    byf = rng.normal(size=(nx, ny + 1))
    bxf[4, 2] = byf[2, 4] = 0.0
    return prim, bxf, byf


def _conserved(seed=3):
    """Conserved fields and nodal A_z of a haloed block with a positive pressure."""
    rng = np.random.default_rng(seed)
    nx, ny = SHAPE
    rho = rng.uniform(0.5, 2.0, SHAPE)
    momenta = [rng.normal(size=SHAPE) * rho for _ in range(3)]
    bz = rng.normal(size=SHAPE)
    az = 0.1 * rng.normal(size=(nx + 1, ny + 1))
    energy = 20.0 + rng.uniform(size=SHAPE)
    return [rho, *momenta, energy, bz], az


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


def _device(*arrays):
    return [cp.asarray(array) for array in arrays]


@pytest.mark.parametrize("limiter", range(4))
@pytest.mark.parametrize("axis", [0, 1])
def test_mhd_sweep_matches_the_host(axis, limiter):
    prim, bxf, byf = _block()
    nx, ny = SHAPE
    shape = (7, nx - 3, ny) if axis == 0 else (7, nx, ny - 3)
    bn = (bxf, byf)[axis]
    host = np.full(shape, np.nan)
    mhd_sweep(prim, bn, axis, limiter, GAMMA, host)
    device = cp.full(shape, np.nan)
    mhd_sweep(*_device(prim, bn), axis, limiter, GAMMA, device)
    assert np.all(np.isfinite(cp.asnumpy(device)))
    np.testing.assert_allclose(cp.asnumpy(device), host, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("limiter", range(4))
def test_gas_sweep_matches_the_host(limiter):
    q = _lines()
    host = np.full((6, 9, 7), np.nan)
    gas_sweep(q, limiter, GAMMA, host)
    device = cp.full((6, 9, 7), np.nan)
    gas_sweep(*_device(q), limiter, GAMMA, device)
    np.testing.assert_allclose(cp.asnumpy(device), host, rtol=1e-12, atol=1e-11)


def test_ct_contact_matches_the_host():
    rng = np.random.default_rng(2)
    nx, ny = SHAPE
    fx = rng.normal(size=(7, nx - 3, ny))
    fy = rng.normal(size=(7, nx, ny - 3))
    fx[0, 3, 4] = fy[0, 2, 5] = 0.0  # no mass flux: the mean of both sides
    ecc = rng.normal(size=SHAPE)
    shape = (nx - 3, ny - 3)
    host = np.full(shape, np.nan)
    ct_contact(fx[5], fy[5], fx[0], fy[0], ecc, host)
    device = cp.full(shape, np.nan)
    ct_contact(*_device(fx[5], fy[5], fx[0], fy[0], ecc), device)
    np.testing.assert_allclose(cp.asnumpy(device), host, rtol=0, atol=1e-14)


@pytest.mark.parametrize("seed", [3, 4])
def test_mhd_primitive_matches_the_host(seed):
    fields, az = _conserved(seed)
    nx, ny = SHAPE
    host = [
        np.full((8, nx, ny), np.nan),
        np.full((nx + 1, ny), np.nan),
        np.full((nx, ny + 1), np.nan),
        np.full(SHAPE, np.nan),
    ]
    host_bad = np.zeros(1, dtype=np.int64)
    mhd_primitive(*fields, az, 0.1, 0.2, 0.3, -0.4, GAMMA, *host, host_bad)
    device = [cp.full(array.shape, np.nan) for array in host]
    device_bad = cp.zeros(1, dtype=cp.int64)
    mhd_primitive(
        *_device(*fields, az), 0.1, 0.2, 0.3, -0.4, GAMMA, *device, device_bad
    )
    assert int(cp.asnumpy(device_bad)[0]) == int(host_bad[0]) == 0
    for a, b in zip(host, device, strict=True):
        np.testing.assert_allclose(cp.asnumpy(b), a, rtol=1e-14, atol=1e-14)


@pytest.mark.parametrize(
    ("row", "value"),
    [(0, -1.0), (4, -1.0e3), (1, np.inf), (2, np.nan), (5, -np.inf), (0, np.nan)],
)
def test_mhd_primitive_counts_the_bad_cells(row, value):
    fields, az = _conserved()
    fields[row][3, 4] = value  # a cell with a bad density, pressure or momentum
    fields[row][7, 1] = value
    nx, ny = SHAPE
    host = [
        np.empty((8, nx, ny)),
        np.empty((nx + 1, ny)),
        np.empty((nx, ny + 1)),
        np.empty(SHAPE),
    ]
    host_bad = np.zeros(1, dtype=np.int64)
    mhd_primitive(*fields, az, 0.1, 0.2, 0.3, -0.4, GAMMA, *host, host_bad)
    device = [cp.empty(array.shape) for array in host]
    device_bad = cp.zeros(1, dtype=cp.int64)
    mhd_primitive(
        *_device(*fields, az), 0.1, 0.2, 0.3, -0.4, GAMMA, *device, device_bad
    )
    assert int(cp.asnumpy(device_bad)[0]) == int(host_bad[0]) == 2


def test_mhd_rate_matches_the_host():
    fields, az = _conserved()
    host = np.zeros(2)
    host[1] = np.inf
    mhd_rate(*fields, az, 2, 0.1, 0.2, 0.3, -0.4, GAMMA, host)
    device = cp.array([0.0, np.inf])
    mhd_rate(*_device(*fields, az), 2, 0.1, 0.2, 0.3, -0.4, GAMMA, device)
    values = cp.asnumpy(device)
    np.testing.assert_allclose(values, host, rtol=1e-14)
    assert values[1] == np.min(fields[0][2:-2, 2:-2])


def test_mhd_resistive_matches_the_host():
    prim, bxf, byf = _block()
    nx, ny = SHAPE
    rng = np.random.default_rng(4)
    fx0 = rng.normal(size=(7, nx - 3, ny))
    fy0 = rng.normal(size=(7, nx, ny - 3))
    ez0 = rng.normal(size=(nx - 3, ny - 3))
    host_fx, host_fy, host_ez = fx0.copy(), fy0.copy(), ez0.copy()
    mhd_resistive(prim, bxf, byf, 0.1, 0.2, 0.05, host_fx, host_fy, host_ez)
    device_fx, device_fy, device_ez = (cp.asarray(array) for array in (fx0, fy0, ez0))
    mhd_resistive(
        *_device(prim, bxf, byf), 0.1, 0.2, 0.05, device_fx, device_fy, device_ez
    )
    for device, host, start in zip(
        (device_fx, device_fy, device_ez),
        (host_fx, host_fy, host_ez),
        (fx0, fy0, ez0),
        strict=True,
    ):
        assert not np.allclose(cp.asnumpy(device), start)
        np.testing.assert_allclose(cp.asnumpy(device), host, rtol=1e-13, atol=1e-13)


def test_mhd_conductive_matches_the_host():
    prim, bxf, byf = _block()
    prim[5:8, 6, 4] = 0.0  # a cell without field
    bxf[6:8, 4] = byf[6, 4:6] = 0.0
    nx, ny = SHAPE
    rng = np.random.default_rng(5)
    fx0 = rng.normal(size=(7, nx - 3, ny))
    fy0 = rng.normal(size=(7, nx, ny - 3))
    host_fx, host_fy = fx0.copy(), fy0.copy()
    mhd_conductive(prim, bxf, byf, 0.1, 0.2, 0.3, 0.01, host_fx, host_fy)
    device_fx, device_fy = cp.asarray(fx0), cp.asarray(fy0)
    mhd_conductive(*_device(prim, bxf, byf), 0.1, 0.2, 0.3, 0.01, device_fx, device_fy)
    for device, host, start in zip(
        (device_fx, device_fy), (host_fx, host_fy), (fx0, fy0), strict=True
    ):
        assert not np.allclose(cp.asnumpy(device)[4], start[4])
        np.testing.assert_array_equal(
            np.delete(cp.asnumpy(device), 4, axis=0), np.delete(start, 4, axis=0)
        )
        np.testing.assert_allclose(cp.asnumpy(device), host, rtol=1e-13, atol=1e-13)
