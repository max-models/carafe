"""The 3D drift fluid: the 2D model recovered, the mobility tensor, the E x B drift, Poisson.

The rates and transport coefficients are synthetic; the tests check the numerics.
"""

from __future__ import annotations

import numpy as np
import pytest

from fluidplasma.driftfluid2d import DriftFluid2D, exponential_field, spoke_report
from fluidplasma.driftfluid3d import (
    DriftFluid3D,
    arch_field,
    mobility_tensor,
    radial_field,
)

E_OVER_M = 1.602176634e-19 / 9.1093837015e-31
PROFILE_B = exponential_field(0.12, 0.006)
SPOKE = {
    "voltage": 260.0,
    "electron_temperature": None,
    "cathode_current_density": 0.5,
    "refill_rate": 1e5,
}


def _spoke_state(model2d: DriftFluid2D):
    """A spoke-like start: a density peak near the cathode, hot mid-gap, a y perturbation."""
    x, y = np.meshgrid(model2d.x, model2d.y, indexing="ij")
    density = 1e15 * np.exp(-(((x - 0.006) / 0.004) ** 2)) + 1e13
    density = density * (1.0 + 0.1 * np.cos(2 * np.pi * y / model2d.length_y))
    te = 3.0 + 2.0 * np.exp(-(((x - 0.01) / 0.005) ** 2))
    return density, te


def _compare(state2d, state3d, axis: int) -> float:
    """Largest relative difference between the 2D state and the 3D one along ``axis``."""
    pairs = [
        (state2d.electron_density, state3d.electron_density),
        (state2d.ion_density, state3d.ion_density),
        (state2d.potential, state3d.potential),
        (state2d.electron_temperature, state3d.electron_temperature),
        (state2d.gas_density, state3d.gas_density),
        (state2d.ion_velocity[0], state3d.ion_velocity[0]),
        (state2d.ion_velocity[1], state3d.ion_velocity[1 if axis == 2 else 2]),
    ]
    worst = 0.0
    for flat, full in pairs:
        expanded = np.expand_dims(flat, axis)
        scale = np.abs(flat).max() + 1e-300
        worst = max(worst, float(np.abs(full - expanded).max() / scale))
    return worst


def test_the_mobility_tensor_has_the_parallel_pedersen_and_hall_parts() -> None:
    field = np.array([0.01, -0.02, 0.03])
    nu = 2e7
    tensor = mobility_tensor(field, nu)
    b = field / np.linalg.norm(field)
    omega = E_OVER_M * np.linalg.norm(field)
    h = omega / nu
    mu_par = E_OVER_M / nu
    mu_perp = mu_par / (1 + h**2)
    e1 = np.cross(b, [1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(b, e1)
    assert tensor @ b == pytest.approx(mu_par * b, rel=1e-12)
    assert e1 @ tensor @ e1 == pytest.approx(mu_perp, rel=1e-12)  # Pedersen
    assert e2 @ tensor @ e1 == pytest.approx(mu_perp * h, rel=1e-12)  # Hall
    assert abs(b @ tensor @ e1) < 1e-12 * mu_par
    assert abs(e1 @ tensor @ b) < 1e-12 * mu_par
    # the E x B drift of the strongly magnetised limit: -M E -> E x B / B^2
    electric = 1e3 * e1
    drift = np.cross(electric, field) / (field @ field)
    exact = -mu_perp * electric - mu_perp * h * np.cross(b, electric)
    assert -tensor @ electric == pytest.approx(exact, rel=1e-12)
    error = 2.0 * np.linalg.norm(drift) / h  # the Pedersen part
    assert -tensor @ electric == pytest.approx(drift, abs=error)
    # b = z: the (x, y) block of DriftFluid2D, mu_perp [[1, -h], [h, 1]]
    along_z = mobility_tensor((0.0, 0.0, np.linalg.norm(field)), nu)
    expected = mu_perp * np.array([[1.0, -h], [h, 1.0]])
    assert along_z[:2, :2] == pytest.approx(expected, rel=1e-12)
    assert along_z[2, 2] == pytest.approx(mu_par, rel=1e-12)
    # no field: isotropic
    assert mobility_tensor((0.0, 0.0, 0.0), nu) == pytest.approx(mu_par * np.eye(3))
    # arrays of fields and frequencies
    many = mobility_tensor((np.zeros(5), np.zeros(5), np.full(5, 0.03)), np.full(5, nu))
    assert many.shape == (3, 3, 5)


@pytest.mark.parametrize("z_boundary", ["periodic", "closed"])
def test_a_z_uniform_state_in_a_field_along_z_reproduces_driftfluid2d(
    z_boundary: str,
) -> None:
    nx, ny, nz = 16, 8, 4
    model2d = DriftFluid2D(0.02, 0.016, nx, ny, magnetic_field=PROFILE_B, **SPOKE)
    # dz = 1 cm keeps the parallel diffusion of round-off z modes stable at the 2D step
    model3d = DriftFluid3D(
        0.02,
        0.016,
        0.04,
        nx,
        ny,
        nz,
        z_boundary=z_boundary,
        magnetic_field=radial_field(PROFILE_B),
        **SPOKE,
    )
    density, te = _spoke_state(model2d)
    state2d = model2d.initial_state(density, electron_temperature=te)
    state3d = model3d.initial_state(
        np.repeat(density[:, :, None], nz, axis=2),
        electron_temperature=np.repeat(te[:, :, None], nz, axis=2),
    )
    dt = model2d.suggest_timestep(state2d)
    start = state2d.electron_density.copy()
    for _ in range(12):
        state2d = model2d.step(state2d, dt)
        state3d = model3d.step(state3d, dt)
        assert _compare(state2d, state3d, axis=2) < 1e-12
    # the steps did something: the density moved by far more than the difference
    assert np.abs(state2d.electron_density - start).max() > 1e-3 * start.max()


def test_the_axes_turned_about_x_reproduce_driftfluid2d() -> None:
    # 2D (x, y, B_z) -> 3D (x, z, -B_y): the rotation y -> z, z -> -y
    nx, ny = 16, 8
    model2d = DriftFluid2D(0.02, 0.016, nx, ny, magnetic_field=PROFILE_B, **SPOKE)

    def field(x, z):
        b = PROFILE_B(x) + 0.0 * z
        return 0.0 * b, -b, 0.0 * b

    model3d = DriftFluid3D(
        0.02, 0.04, 0.016, nx, 4, ny, "periodic", magnetic_field=field, **SPOKE
    )
    density, te = _spoke_state(model2d)
    state2d = model2d.initial_state(density, electron_temperature=te)
    state3d = model3d.initial_state(
        np.repeat(density[:, None, :], 4, axis=1),
        electron_temperature=np.repeat(te[:, None, :], 4, axis=1),
    )
    dt = model2d.suggest_timestep(state2d)
    for _ in range(8):
        state2d = model2d.step(state2d, dt)
        state3d = model3d.step(state3d, dt)
    assert _compare(state2d, state3d, axis=1) < 1e-12
    assert np.abs(state3d.ion_velocity[1]).max() < 1e-10


def _arch_model(**kwargs) -> DriftFluid3D:
    settings = {
        "magnetic_field": arch_field(0.12, 0.006, 0.01),
        "electron_temperature": 5.0,
        "cathode_current_density": 0.5,
    }
    settings.update(kwargs)
    return DriftFluid3D(0.02, 0.016, 0.02, 16, 6, 8, **settings)


def _arch_density(model: DriftFluid3D) -> np.ndarray:
    x = model.x[:, None, None]
    z = model.z[None, None, :]
    peak = np.exp(-(((x - 0.006) / 0.004) ** 2) - ((z - 0.01) / 0.005) ** 2)
    return (1e15 * peak + 1e13) * np.ones((1, model.ny, 1))


def test_a_y_uniform_state_stays_uniform_in_the_arch() -> None:
    model = _arch_model(electron_temperature=None, bohm=0.5)
    state = model.initial_state(_arch_density(model))
    dt = 0.1 * model.suggest_timestep(state)
    for _ in range(10):
        state = model.step(state, dt)
    fields = (
        state.electron_density,
        state.ion_density,
        state.potential,
        state.ion_velocity[0],
        state.ion_velocity[2],
        state.electron_temperature,
    )
    for values in fields:
        spread = np.abs(values - values.mean(axis=1, keepdims=True)).max()
        assert spread <= 1e-12 * (np.abs(values).max() + 1.0)
    assert np.abs(state.ion_velocity[1]).max() < 1e-9


def test_a_passive_blob_drifts_at_exb_in_a_tilted_field() -> None:
    angle = np.deg2rad(30.0)
    b0 = 0.05
    field = (0.0, b0 * np.sin(angle), b0 * np.cos(angle))
    model = DriftFluid3D(
        0.02,
        0.048,
        0.048,
        12,
        48,
        48,
        "periodic",
        voltage=100.0,
        magnetic_field=field,
        momentum_rate=1e-20,  # almost collisionless: h >> 1
        electron_temperature=1e-3,
        diamagnetic=0.0,
    )
    x, y, z = np.meshgrid(model.x, model.y, model.z, indexing="ij")
    floor = 1e10
    centre = (0.01, 0.024, 0.024)
    blob = np.exp(
        -((x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2) / 0.006**2
    )
    density = 1e15 * blob + floor
    state = model.initial_state(density)
    v_exb = model.exb_velocity(state)[:, 6, 0, 0]
    expected = 1e5 * np.array([0.0, np.cos(angle), -np.sin(angle)])
    assert v_exb == pytest.approx(expected, abs=1e-6 * 1e5)
    faces, _ = model._fields(state.potential)
    rows, positive = model._transport(state.gas_density, faces)

    def rhs(n: np.ndarray) -> np.ndarray:
        gam, _, _ = model._electron_like_flux(
            n, state.electron_temperature, faces, rows, positive
        )
        gam[0][[0, -1]] = 0.0
        return -model._divergence(gam)

    duration = 2e-8
    steps = int(duration / (0.3 * model.dy / 1e5)) + 1
    dt = duration / steps
    n = density
    for _ in range(steps):
        k1 = n + dt * rhs(n)
        k2 = 0.75 * n + 0.25 * (k1 + dt * rhs(k1))
        n = n / 3.0 + 2.0 / 3.0 * (k2 + dt * rhs(k2))
    weight = n - floor
    for axis, coordinate, length in ((1, model.y, 0.048), (2, model.z, 0.048)):
        profile = weight.sum(axis=tuple(a for a in range(3) if a != axis))
        phase = np.angle((profile * np.exp(2j * np.pi * coordinate / length)).sum())
        shift = phase / (2 * np.pi) * length - centre[axis]
        shift = (shift + length / 2) % length - length / 2
        assert shift / duration == pytest.approx(expected[axis], rel=2e-3)
    cx = weight.sum(axis=(1, 2)) @ model.x / weight.sum()
    assert cx == pytest.approx(centre[0], abs=1e-5)


def test_the_poisson_equation_holds_for_the_new_densities() -> None:
    model = _arch_model(
        electron_temperature=None, cathode_absorbs=True, anode_sheath=True
    )
    state = model.initial_state(_arch_density(model))
    dt = model.suggest_timestep(state)
    u0 = model._pack(state)
    u1, phi = model._euler(u0, state.potential, dt)
    stage = model._unpack(u1, phi, dt)
    assert model.charge_residual(stage) < 1e-6
    # the stage left quasi-neutrality: the residual is not trivially small
    imbalance = np.abs(stage.ion_density - stage.electron_density) / stage.ion_density
    assert imbalance.max() > 1e-3


def test_closed_walls_conserve_the_particles() -> None:
    model = _arch_model(
        voltage=0.0,
        ionization_rate=lambda te: 0.0 * te,
        cathode_current_density=None,
        secondary_emission=0.0,
    )
    x = model.x[:, None, None]
    y = model.y[None, :, None]
    z = model.z[None, None, :]
    blob = np.exp(-(((x - 0.01) / 0.004) ** 2) - ((z - 0.012) / 0.006) ** 2)
    density = 1e15 * blob * (1.0 + 0.3 * np.cos(2 * np.pi * y / model.length_y))
    state = model.initial_state(density + 1e13)
    dt = model.suggest_timestep(state)
    # one Euler stage: the electrons change by what crosses the electrodes, nothing else
    te = state.electron_temperature
    lagged, _ = model._fields(state.potential)
    rows, _ = model._transport(model._collision_gas(state.gas_density, te), lagged)
    anode = model._anode_flux(state.electron_density, te, rows, lagged)
    u0 = model._pack(state)
    u1, _ = model._euler(u0, state.potential, dt)
    change = (u1["ne"] - u0["ne"]).sum()
    assert change == pytest.approx(-dt * anode.sum() / model.dx, rel=1e-9)
    assert anode.sum() > 0.0  # the open field lines reach the anode
    # ten steps: the ions do not reach the electrodes, the walls take nothing
    total = state.ion_density.sum()
    for _ in range(10):
        state = model.step(state, dt)
    assert model.floor_added == {"ne": 0.0, "ni": 0.0, "N": 0.0}
    assert state.ion_density.sum() == pytest.approx(total, rel=1e-10)
    gam = model.electron_flux(state)
    assert np.all(gam[2][:, :, [0, -1]] == 0.0)
    assert np.abs(gam[2]).max() > 0.0


def test_stationary_sources_hold_an_equilibrium() -> None:
    model = _arch_model(
        voltage=66.0, ionization_rate=lambda te: 0.0 * te, refill_rate=0.0
    )
    x = model.x[:, None, None]
    density = 1e16 * np.exp(-x / 0.01) * np.ones((1, model.ny, model.nz))
    state = model.step(model.initial_state(density), 1e-14)
    model.stationary_sources(state)
    after = state
    for _ in range(5):
        after = model.step(after, 1e-13)
    assert after.electron_density == pytest.approx(state.electron_density, rel=1e-5)
    assert after.ion_density == pytest.approx(state.ion_density, rel=1e-5)


def test_run_records_a_probe_and_the_diagnostics() -> None:
    model = _arch_model(anode_thermal_flux=True, cathode_absorbs=True)
    state = model.initial_state(_arch_density(model))
    run = model.run(state, "20 ps", record_every=5e-12)
    assert run.probe.shape == (len(run.times), model.ny)
    assert run.state.time == pytest.approx(2e-11)
    assert set(run.series) == {"density_cathode", "potential", "e_y", "v_exb_y"}
    report = spoke_report(run)
    assert report.mode >= 1
    final = run.state
    dataset = final.to_dataset()
    assert dataset.electron_density.dims == ("x", "y", "z")
    assert "ion_velocity_z" in dataset
    assert final.copy().electron_density is not final.electron_density
    assert model.electric_field(final).shape == (3, *model.n)
    assert model.exb_velocity(final).shape == (3, *model.n)
    flux = model.electron_flux(final)
    assert [f.shape for f in flux] == [(17, 6, 8), (16, 7, 8), (16, 6, 9)]
    cells = model.magnetic_field_cells()
    bx, _, bz = arch_field(0.12, 0.006, 0.01)(
        model.x[:, None, None], model.z[None, None, :]
    )
    assert cells[0] == pytest.approx(bx)
    assert cells[2] == pytest.approx(bz)


def test_a_fixed_axial_field_and_uniform_fields() -> None:
    model = DriftFluid3D(
        0.01,
        0.016,
        0.008,
        6,
        4,
        4,
        "periodic",
        magnetic_field=("0 T", "0 T", "20 mT"),
        field_bc=-2000.0,
        electron_temperature=5.0,
        external_sources={"ne": 1e20, "ni": 1e20},
    )
    state = model.initial_state("1e15 m^-3")
    assert model.electric_field(state)[0] == pytest.approx(-2000.0)
    after = model.step(state, 1e-11)
    assert np.all(np.isfinite(after.potential))
    assert after.potential[0, 0, 0] == pytest.approx(0.0, abs=1e-6)
    scalar = DriftFluid3D(0.01, 0.016, 0.008, 4, 4, 2, magnetic_field=0.02)
    assert scalar.magnetic_field_cells()[2] == pytest.approx(0.02)


def test_invalid_settings_raise() -> None:
    with pytest.raises(ValueError):
        DriftFluid3D(0.01, 0.01, 0.01, 3, 4, 4)
    with pytest.raises(ValueError):
        DriftFluid3D(0.01, 0.01, 0.01, 4, 4, 4, z_boundary="open")
    with pytest.raises(ValueError):
        DriftFluid3D(0.01, 0.01, 0.01, 4, 4, 1)
    with pytest.raises(ValueError):
        DriftFluid3D(0.01, 0.01, 0.01, 4, 4, 4, magnetic_field=(0.0, 0.02))
