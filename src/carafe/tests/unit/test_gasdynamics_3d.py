"""The gas model on patchwork hierarchies: 3D, the axes alike, refinement, conservation."""

from __future__ import annotations

import numpy as np
import pytest
from patchwork import AMRHierarchy

from carafe.gasdynamics import (
    Boundary,
    GasDynamics,
    IonExchange,
    ThermalRelaxation,
    VolumeSource,
)

P0, T0 = 1.0, 300.0
FACES = ("x", "y", "z")


def emitting_wall(**extra) -> Boundary:
    """A hot target that sputters, returns ions and takes metal and heat."""
    return Boundary.wall(
        500.0,
        accommodation=0.7,
        gas_return_flux=1e21,
        metal_flux=lambda x, y, *_: 2e21 * (1.0 + 0.5 * np.sin(2 * np.pi * y / 0.004)),
        metal_energy=5.0,
        metal_sticking=0.3,
        **extra,
    )


def add_volume_terms(model: GasDynamics) -> None:
    """Sources, sinks, the exchange with ions and the cooling, functions of space."""
    model.sources.append(
        VolumeSource(
            "metal",
            lambda x, *_: 1e22 * (1.0 + x / 0.01),
            temperature=1000.0,
            velocity=(20.0, 5.0, -3.0),
        )
    )
    model.sinks["gas"] = 5e21
    model.sink_frequencies["metal"] = lambda x, *_: 2e3 * (1.0 + 0.0 * x)
    model.exchange.append(
        IonExchange("gas", 1e4, ion_velocity=(0.0, 50.0, 10.0), ion_temperature=900.0)
    )
    model.relaxation.append(ThermalRelaxation(3e3, 350.0))


def check_budget(model: GasDynamics, steps: int, dt: float) -> None:
    """The totals change by what the budget says the boundaries and sources brought."""
    start, brought = model.totals(), dict(model.budget)
    for _ in range(steps):
        model.step(dt)
    end = model.totals()
    for name in end:
        scale = max(abs(end["gas"]), abs(end[name]))
        if name == "energy":
            scale = abs(end[name])
        if "momentum" in name:  # against the momentum of the sound speed
            scale = abs(end["gas"]) * 300.0
        assert end[name] - start[name] == pytest.approx(
            model.budget[name] - brought[name], abs=1e-12 * scale
        ), name
    assert model.budget["metal"] != 0.0 and model.budget["energy"] != 0.0


# -- three dimensions -----------------------------------------------------------------


def test_a_gas_uniform_along_z_is_the_two_dimensional_gas() -> None:
    def case(cells_z: int | None) -> GasDynamics:
        model = GasDynamics.uniform(
            0.01,
            16,
            cells_y=6,
            width=0.004,
            cells_z=cells_z,
            depth=0.003,
            diffusion=1.0,
            thermal_conductivity=0.05,
            boundaries={"x_lower": emitting_wall(), "x_upper": Boundary.inflow(P0, T0)},
        )
        model.set_uniform(P0, T0, metal_fraction=0.05)
        add_volume_terms(model)
        for _ in range(30):
            model.step(2.0e-8)
        return model

    two, three = case(None), case(3)
    a, b = two.state(), three.state()
    assert b.gas_density.shape == (16, 6, 3)
    for name in ("gas_density", "metal_density", "u", "v", "pressure"):
        for layer in range(3):
            assert getattr(b, name)[..., layer] == pytest.approx(
                getattr(a, name), rel=1e-10, abs=1e-10 * np.abs(getattr(a, name)).max()
            ), name
    assert np.abs(b.w - a.w[..., None]).max() < 1e-10 * np.abs(a.u).max()
    # 2D totals are per metre along z: the 3D ones are those times the depth
    for name, value in two.totals().items():
        assert three.totals()[name] == pytest.approx(
            value * 0.003, rel=1e-10, abs=1e-14 * abs(two.totals()["energy"])
        ), name


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_shock_tube_is_the_same_along_every_axis(axis: int) -> None:
    """Sod's tube with a shear across it, along x, y or z of a 3D box: the 1D answer."""
    cells = 64

    def setup(model: GasDynamics, along: int, across: int) -> None:
        def left(*points):
            return points[along] < 0.5

        def velocity(component):
            return lambda *points: (
                np.where(left(*points), 0.3, -0.2) * (component == across)
            )

        model.set_state(
            lambda *p: np.where(left(*p), 0.9, 0.1125),
            lambda *p: np.where(left(*p), 0.1, 0.0125),
            *(velocity(c) for c in range(3)),
            pressure=lambda *p: np.where(left(*p), 1.0, 0.1),
        )

    options = {"gamma": 1.4, "gas_mass": 1.0, "metal_mass": 1.0}
    line = GasDynamics.uniform(
        1.0,
        cells,
        boundaries={"x_lower": Boundary.outflow(), "x_upper": Boundary.outflow()},
        **options,
    )
    setup(line, 0, 1)
    dt = 0.1 / 80  # one step for both: the CFL of the box counts its other axes
    for _ in range(80):
        line.step(dt)
    reference = line.state()
    shape = [2, 2, 2]
    shape[axis] = cells
    bounds = [(0.0, 0.1), (0.0, 0.1), (0.0, 0.1)]
    bounds[axis] = (0.0, 1.0)
    periodic = [True] * 3
    periodic[axis] = False
    hierarchy = AMRHierarchy(tuple(shape), tuple(bounds), periodic=tuple(periodic))
    across = (axis + 1) % 3
    box = GasDynamics(
        hierarchy,
        boundaries={
            f"{FACES[axis]}_lower": Boundary.outflow(),
            f"{FACES[axis]}_upper": Boundary.outflow(),
        },
        **options,
    )
    setup(box, axis, across)
    for _ in range(80):
        box.step(dt)
    state = box.state()
    velocities = (state.u, state.v, state.w)
    for k in range(2):
        index = [k, k, k]
        index[axis] = slice(None)
        cut = tuple(index)
        for name in ("gas_density", "metal_density", "pressure"):
            assert getattr(state, name)[cut] == pytest.approx(
                getattr(reference, name), rel=1e-12
            )
        assert velocities[axis][cut] == pytest.approx(reference.u, abs=1e-12)
        assert velocities[across][cut] == pytest.approx(reference.v, abs=1e-12)


def test_a_smooth_wave_converges_at_second_order_in_three_dimensions() -> None:
    errors = []
    for cells in (8, 16):
        hierarchy = AMRHierarchy(
            (cells,) * 3, ((0.0, 1.0),) * 3, periodic=(True, True, True)
        )
        model = GasDynamics(
            hierarchy, gas_mass=1.0, metal_mass=1.0, limiter="none", cfl=0.3
        )

        def wave(x, y, z, t=0.0):
            return 1.0 + 0.2 * np.sin(2 * np.pi * (x + y + z - 3.0 * t))

        model.set_state(wave, u=1.0, v=1.0, w=1.0)
        state = model.run(1.0 / 3.0)
        x, y, z = np.meshgrid(*state.coordinates, indexing="ij")
        errors.append(np.mean(np.abs(state.gas_density - wave(x, y, z, 1.0 / 3.0))))
    assert np.log2(errors[0] / errors[1]) > 1.8, errors


# -- refinement ---------------------------------------------------------------------


def refined(ndim: int) -> AMRHierarchy:
    """A box 0.01 m along x with a refined patch at the target (x_lower)."""
    shape = (12, 4, 4)[:ndim]
    bounds = ((0.0, 0.01), (0.0, 0.004), (0.0, 0.004))[:ndim]
    hierarchy = AMRHierarchy(shape, bounds, periodic=(False, True, True)[:ndim])
    hierarchy.add_patch(1, ((0, 8), (2, 6), (0, 8))[:ndim])
    return hierarchy


@pytest.mark.parametrize("ndim", [2, 3])
def test_refined_hierarchies_conserve_with_walls_sources_and_diffusion(
    ndim: int,
) -> None:
    model = GasDynamics(
        refined(ndim),
        diffusion=lambda t, p: 2.0 * (t / T0) ** 1.5 / p,
        thermal_conductivity=0.05,
        boundaries={"x_lower": emitting_wall(), "x_upper": Boundary.inflow(P0, T0)},
    )
    model.set_uniform(P0, T0, metal_fraction=0.05)
    add_volume_terms(model)
    sinks = np.full(model.hierarchy.base_shape, 4e21)
    sinks[:3] = 6e21
    model.sinks["gas"] = sinks  # an array of the base level's shape
    check_budget(model, 25 if ndim == 2 else 8, 2.0e-8)
    # the coarse cells under the patch are the mean of the fine ones
    fine = model.state(level=1).gas_density
    coarse = model.state(level=0).gas_density
    assert np.isnan(fine).any()
    block = fine[(slice(0, 8), slice(2, 6), slice(0, 8))[:ndim]]
    pairs = [m for n in block.shape for m in (n // 2, 2)]
    means = block.reshape(pairs).mean(axis=tuple(range(1, 2 * ndim, 2)))
    under = coarse[(slice(0, 4), slice(1, 3), slice(0, 4))[:ndim]]
    assert under == pytest.approx(means, rel=1e-13)


def test_an_inflow_on_a_refined_hierarchy_conserves_with_diffusion() -> None:
    """The refined patch at the reservoir: the inflow brings what the budget says."""
    hierarchy = AMRHierarchy(
        (12, 4), ((0.0, 0.01), (0.0, 0.004)), periodic=(False, True)
    )
    hierarchy.add_patch(1, ((16, 24), (0, 8)))
    model = GasDynamics(
        hierarchy,
        diffusion=3.0,
        thermal_conductivity=lambda t: 0.05 * t / T0,
        boundaries={
            "x_lower": Boundary.wall(T0, metal_flux=5e21),
            "x_upper": Boundary.inflow(P0, 400.0),
        },
    )
    model.set_uniform(P0, T0, metal_fraction=0.1)
    check_budget(model, 25, 2.0e-8)


def test_the_implicit_diffusion_is_conservative_across_levels() -> None:
    """A metal perturbation in a periodic box with a refined band: the total metal stays to
    round-off and the amplitude decays at the diffusion rate, with steps far beyond the
    explicit limit of the fine cells."""
    d = 0.4
    hierarchy = AMRHierarchy(
        (32, 4), ((0.0, 0.01), (0.0, 0.004)), periodic=(True, True)
    )
    hierarchy.add_patch(1, ((16, 40), (0, 8)))
    model = GasDynamics(hierarchy, gas_mass=1e-25, metal_mass=1e-25, diffusion=d)
    k = 2 * np.pi / 0.01
    n = P0 / (1.380649e-23 * T0)

    def fraction(x, y):
        return 1e-2 * (1.0 + np.sin(k * x)) + 0.0 * y

    model.set_state(
        lambda x, y: n * 1e-25 * (1.0 - fraction(x, y)),
        lambda x, y: n * 1e-25 * fraction(x, y),
        pressure=P0,
    )
    start = model.totals()
    t_end = 1.0 / (d * k**2)
    steps = 5
    assert d * (t_end / steps) / (0.01 / 64) ** 2 > 10.0  # far beyond explicit
    for _ in range(steps):
        model.step(t_end / steps)
    end = model.totals()
    for name in ("gas", "metal", "energy"):
        assert end[name] == pytest.approx(start[name], rel=1e-13), name
    state = model.state()
    y = state.metal_density / (state.metal_density + state.gas_density)
    x = state.x
    amplitude = np.sum((y[:, 0] - y[:, 0].mean()) * np.sin(k * x)) * 2 / x.size
    # backward Euler over the steps
    expected = 1e-2 / (1.0 + d * k**2 * t_end / steps) ** steps
    assert amplitude == pytest.approx(expected, rel=0.01)


def test_regridding_keeps_the_totals() -> None:
    model = GasDynamics.uniform(
        0.01,
        16,
        cells_y=4,
        width=0.004,
        diffusion=1.0,
        boundaries={"x_lower": emitting_wall(), "x_upper": Boundary.inflow(P0, T0)},
    )
    model.set_uniform(P0, T0, metal_fraction=0.05)
    for _ in range(5):
        model.step(2.0e-8)
    before = model.totals()
    tags = np.zeros((16, 4), dtype=bool)
    tags[:4] = True
    model.regrid({0: tags})
    assert model.hierarchy.max_level == 1
    after = model.totals()
    for name, value in before.items():
        assert after[name] == pytest.approx(value, rel=1e-13, abs=1e-20), name
    check_budget(model, 5, 2.0e-8)


# -- inputs and outputs ---------------------------------------------------------------


def test_array_inputs_are_piecewise_constant_on_finer_patches() -> None:
    """A sink and a wall flux given on the base level remove and bring their totals."""
    model = GasDynamics(
        refined(2),
        boundaries={
            "x_lower": Boundary.wall(metal_flux=np.array([1e21, 2e21, 3e21, 4e21]))
        },
    )
    model.set_uniform(P0, T0)
    sinks = np.zeros((12, 4))
    sinks[:4, 1:3] = 1e22  # partly under the refined patch
    model.sinks["gas"] = sinks
    dt = 1e-8
    model.step(dt)
    cell = (0.01 / 12) * (0.004 / 4)
    mass = model.masses
    assert model.budget["gas"] == pytest.approx(
        -dt * mass["gas"] * sinks.sum() * cell, rel=1e-12
    )
    assert model.budget["metal"] == pytest.approx(
        dt * mass["metal"] * 1e22 * 0.001, rel=1e-12
    )


def test_states_and_datasets_of_each_level_and_dimension() -> None:
    line = GasDynamics.uniform(0.01, 8)
    line.set_uniform(P0, T0)
    state = line.state()
    assert state.gas_density.shape == (8,)
    with pytest.raises(AttributeError):
        _ = state.y
    assert list(line.dataset().dims) == ["x"]
    cube = GasDynamics.uniform(0.01, 4, cells_y=3, cells_z=2)
    cube.set_uniform(P0, T0)
    data = cube.dataset()
    assert dict(data.sizes) == {"x": 4, "y": 3, "z": 2}
    assert cube.state().z.size == 2
    assert data.w.attrs["units"] == "m/s"
    model = GasDynamics(refined(2))
    model.set_uniform(P0, T0)
    fine = model.dataset(level=1)
    assert fine.attrs["level"] == 1
    assert int(np.isfinite(fine.pressure.values).sum()) == 8 * 4


def test_steady_state_of_a_refined_gas() -> None:
    model = GasDynamics(
        refined(2),
        boundaries={"x_lower": Boundary.wall(T0), "x_upper": Boundary.inflow(P0, T0)},
    )
    model.set_uniform(P0, T0)
    state = model.steady_state(tolerance=1e-3, check_every=5, max_time=1e-3)
    assert state.pressure == pytest.approx(P0, rel=1e-9)


def test_invalid_hierarchies_and_inputs_are_rejected() -> None:
    with pytest.raises(NotImplementedError, match="r–z"):
        GasDynamics(AMRHierarchy((4, 4), geometry="cylindrical"))
    with pytest.raises(NotImplementedError, match="rectangle"):
        GasDynamics(
            AMRHierarchy((4, 4), base_boxes=[((0, 2), (0, 4)), ((2, 4), (0, 2))])
        )
    with pytest.raises(ValueError, match="cells_y"):
        GasDynamics.uniform(0.01, 4, cells_z=2)
    with pytest.raises(ValueError, match="two or three"):
        VolumeSource("gas", 1.0, velocity=(1.0, 2.0, 3.0, 4.0))
    model = GasDynamics.uniform(0.01, 4, cells_y=2)
    model.set_uniform(P0, T0)
    model.sinks["gas"] = np.ones(3)
    with pytest.raises(ValueError, match="base level's shape"):
        model.step(1e-9)
    model.sinks.clear()
    model.boundaries["x_lower"] = Boundary.wall(gas_return_flux=1e20)
    with pytest.raises(ValueError, match="needs a temperature"):
        model.step(1e-9)
    model.boundaries["x_lower"] = Boundary.wall()
    with pytest.raises(ValueError, match="dt > 0"):
        model.step(0.0)
    model.set_state(1e-6, pressure=lambda x, y: np.where(x < 0.005, 1.0, 1e-30))
    with pytest.raises(FloatingPointError):
        model.step(1e-3)
    with pytest.raises(ValueError, match="pressure > 0"):
        model.set_state(1e-6, pressure=-1.0)
