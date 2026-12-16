"""The spoke-resolved sputtering diagnostics: known travelling modulations and a short real run."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from globalplasma.magnetron import MATERIALS
from plasmacoll.surfaces import PowerLawYield

from fluidplasma.driftfluid2d import DriftFluid2D, exponential_field
from fluidplasma.spoke_sputtering import (
    TargetRecorder,
    excess_share,
    jensen_ratio,
    modulation_depth,
    phase_average,
    spoke_phase,
    sputtering_report,
    window_share,
)

LENGTH = 0.08
MODE = 3
SPEED = 4.0e3  # m/s along +y


def _wave(nt: int = 64, ny: int = 96, period: float = 1.0):
    """The phase ``k y - omega t`` of a mode-3 wave on ``nt`` records over ``period`` turns."""
    k = 2 * np.pi * MODE / LENGTH
    y = np.arange(ny) * LENGTH / ny
    t_turn = LENGTH / MODE / SPEED
    times = np.linspace(0.0, period * t_turn, nt, endpoint=False)
    return times, k * y[None, :] - k * SPEED * times[:, None] + 0.4


def _record(a: float, b: float, nt: int = 64, ny: int = 96) -> xr.Dataset:
    """A target record of one species with a modulated flux and energy."""
    times, psi = _wave(nt, ny)
    flux = 1e20 * (1 + a * np.cos(psi))
    energy = 300.0 * (1 + b * np.cos(psi))
    sputtered = energy / 300.0 * flux
    dims = ("time", "species", "y")
    return xr.Dataset(
        {
            "ion_flux": (dims, flux[:, None]),
            "ion_energy": (dims, energy[:, None]),
            "sputtered": (dims, sputtered[:, None]),
            "electron_density": (("time", "y"), 1e15 * (1 + 0.3 * np.cos(psi))),
        },
        coords={"time": times, "species": ["Ar+"]},
        attrs={"length_y": LENGTH},
    )


def test_a_travelling_wave_gives_its_mode_speed_amplitude_and_phase() -> None:
    """The mode, the phase velocity and the amplitude of a known wave; psi = k y - omega t."""
    times, psi = _wave()
    values = 1e15 * (1 + 0.25 * np.cos(psi) + 0.05 * np.cos(2 * psi / MODE))
    spoke = spoke_phase(values, times, LENGTH)
    assert spoke.mode == MODE
    assert spoke.phase_velocity == pytest.approx(SPEED, rel=1e-9)
    assert spoke.amplitude == pytest.approx(0.25, rel=1e-9)
    assert np.allclose(np.exp(1j * spoke.phase), np.exp(1j * psi))
    backwards = spoke_phase(values[::-1], times, LENGTH, mode=MODE)
    assert backwards.phase_velocity == pytest.approx(-SPEED, rel=1e-9)
    with pytest.raises(ValueError, match="mode must be"):
        spoke_phase(values, times, LENGTH, mode=0)
    assert np.isnan(spoke_phase(values[:2], times[:2], LENGTH).phase_velocity)


def test_modulation_and_shares_of_a_cosine() -> None:
    """Depth a; the share above the mean 1/2 + a/pi; the window share of a uniform field."""
    times, psi = _wave(ny=4000)
    a = 0.4
    flux = 1 + a * np.cos(psi)
    assert modulation_depth(flux) == pytest.approx(a, rel=1e-5)
    assert modulation_depth(np.ones((3, 8))) == 0.0
    share, area = excess_share(flux, flux)
    assert share == pytest.approx(0.5 + a / np.pi, abs=1e-3)
    assert area == pytest.approx(0.5, abs=1e-3)
    assert excess_share(np.ones((2, 4)), np.ones((2, 4))) == (0.0, 0.0)
    assert excess_share(flux, np.zeros_like(flux))[0] == 0.0
    inside, width = window_share(np.ones_like(psi), np.angle(np.exp(1j * psi)), 1.0)
    assert inside == pytest.approx(1.0 / np.pi, abs=1e-3)
    assert width == pytest.approx(1.0 / np.pi, abs=1e-3)
    assert window_share(np.zeros_like(psi), psi)[0] == 0.0


def test_phase_average_recovers_the_profile() -> None:
    """Binned in phase, 1 + a cos(psi) gives 1 + a cos at the bin centres (to the bin width)."""
    _, psi = _wave(ny=2000)
    phase = np.angle(np.exp(1j * psi))
    profile = phase_average(1 + 0.3 * np.cos(phase), phase, bins=32)
    centres = -np.pi + (np.arange(32) + 0.5) * 2 * np.pi / 32
    assert np.allclose(profile, 1 + 0.3 * np.cos(centres) * np.sinc(1 / 32), atol=2e-3)
    assert np.isnan(phase_average(np.ones(3), np.zeros(3), bins=4)[0])


def test_jensen_ratio_of_known_cases() -> None:
    """Linear yield: 1 + a b / 2; constant energy or yield: one; concave yield: below one."""
    _, psi = _wave()
    a, b = 0.5, 0.3
    flux = 1 + a * np.cos(psi)
    energy = 300 * (1 + b * np.cos(psi))
    linear = jensen_ratio(flux, energy, lambda e: 0.01 * e)
    assert linear.ratio == pytest.approx(1 + a * b / 2, rel=1e-9)
    assert linear.concavity == pytest.approx(1.0, rel=1e-9)
    assert linear.ratio == pytest.approx(linear.correlation * linear.concavity)
    flat = jensen_ratio(flux, np.full_like(flux, 300.0), PowerLawYield(0.1, 0.5))
    assert flat.ratio == pytest.approx(1.0, rel=1e-12)
    # a modulated energy with a uniform flux: only the concavity, below one for E^0.5
    concave = jensen_ratio(np.ones_like(flux), energy, PowerLawYield(0.1, 0.5))
    assert concave.correlation == pytest.approx(1.0, rel=1e-12)
    assert concave.concavity < 1.0
    expected = np.mean(np.sqrt(1 + b * np.cos(psi)))
    assert concave.ratio == pytest.approx(expected, rel=1e-9)
    assert np.isnan(jensen_ratio(np.zeros(4), np.ones(4), lambda e: e).ratio)


def test_sputtering_report_of_a_synthetic_record() -> None:
    """The report of a known record: mode, speed, depths, shares, the ratio 1 + a b / 2."""
    a, b = 0.4, 0.2
    record = _record(a, b, ny=400)
    report = sputtering_report(
        record, lambda name, e: np.asarray(e) / 300.0, window=(0.0, 1.0)
    )
    assert report.mode == MODE
    assert report.phase_velocity == pytest.approx(SPEED, rel=1e-9)
    assert report.field_modulation == pytest.approx(0.3, rel=1e-3)
    assert report.flux_modulation == pytest.approx(a, rel=1e-3)
    assert report.energy_modulation == pytest.approx(b, rel=1e-3)
    assert report.jensen.ratio == pytest.approx(1 + a * b / 2, rel=1e-9)
    assert report.jensen_by_species["Ar+"].ratio == pytest.approx(report.jensen.ratio)
    assert report.excess_area == pytest.approx(0.5, abs=0.01)
    assert report.excess_share > 0.5 + a / np.pi
    assert report.window_area == pytest.approx(0.5, abs=0.01)
    assert report.window_share == pytest.approx(report.excess_share, abs=0.01)
    crest = report.profiles["ion_flux"].sel(species="Ar+")
    assert int(crest.values.argmax()) in (7, 8)
    assert report.window[1] == 1.0
    default = sputtering_report(record, lambda name, e: np.asarray(e) / 300.0)
    assert default.window[0] == pytest.approx(0.5 * float(record.time[-1]))
    with pytest.raises(ValueError, match="at least 3"):
        sputtering_report(record, lambda n, e: e, window=(0.0, 0.0))


def test_a_uniform_target_has_no_modulation_and_unit_ratios() -> None:
    """Without a spoke: depths zero, nothing above the mean, all ratios one."""
    record = _record(0.0, 0.0)
    record["electron_density"] = record["electron_density"] * 0 + 1e15
    report = sputtering_report(record, lambda name, e: PowerLawYield(0.1, 0.5)(e))
    assert report.flux_modulation == 0.0
    assert report.sputtered_modulation == 0.0
    assert report.excess_share == 0.0
    assert report.jensen.ratio == pytest.approx(1.0, rel=1e-12)


def test_a_short_copper_run_records_the_modulated_target() -> None:
    """A copper run seeded with an m = 2 modulation: the record and its report are consistent."""
    model = DriftFluid2D(
        0.02,
        0.04,
        12,
        16,
        voltage=260.0,
        magnetic_field=exponential_field(0.12, 0.006),
        gas_density=1.45e20,
        electron_temperature=None,
        cathode_current_density=0.03,
        metal=MATERIALS["Cu"],
        metal_speed=4000.0,
    )
    x, y = np.meshgrid(model.x, model.y, indexing="ij")
    wave = 1 + 0.3 * np.cos(2 * np.pi * 2 * y / model.length_y)
    density = (1e15 * np.exp(-(((x - 0.006) / 0.004) ** 2)) + 1e13) * wave
    state = model.initial_state(density, electron_temperature=3.0)
    state.ion_velocity[0] = -2.0e3
    recorder = TargetRecorder(model)
    run = model.run(state, 2e-8, record_every=2e-9, callback=recorder)
    recorder(run.state)
    record = recorder.dataset()
    assert record.sizes["time"] == len(run.times)
    assert set(record.species.values) == {"Ar+", "M+", "M2+"}
    assert recorder.probe_x is not None
    budget = model.cathode_budget(run.state)
    assert np.allclose(record.sputtered.isel(time=-1), budget.sputtered)
    report = sputtering_report(record, model.metal.sputter_yield, mode=2)
    assert report.mode == 2
    assert report.flux_modulation > 0.05
    assert report.jensen.ratio == pytest.approx(
        report.jensen.correlation * report.jensen.concavity
    )
    assert report.profiles.sizes["phase"] == 16
    ionized = sputtering_report(record, model.metal.sputter_yield, "ionization")
    assert 1 <= ionized.mode <= model.ny // 2
    with pytest.raises(ValueError, match="nothing recorded"):
        TargetRecorder(model).dataset()
