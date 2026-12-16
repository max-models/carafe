"""Quantities in the setup of the models: converted once, numbers kept as they are."""

from __future__ import annotations

import warnings

import astropy.units as u
import numpy as np
import pytest
import xarray as xr
from globalplasma import (
    ELECTRON,
    Reaction,
    Species,
)
from plasmacoll.constants import BOLTZMANN, ELEMENTARY_CHARGE

from fluidplasma import (
    Boundary,
    DriftFluid2D,
    Fluid1D,
    FluidSpecies,
    PotentialBoundary,
)
from fluidplasma.dispersion import ColdIons, KineticIons, Plasma, scan_profile
from fluidplasma.driftfluid2d import exponential_field

KELVIN_IN_EV = BOLTZMANN / ELEMENTARY_CHARGE
ARGON = Species.atomic("Ar", 39.948)
ARGON_ION = Species.atomic("Ar+", 39.948, 1)
IONIZATION = Reaction(("e", "Ar"), ("e", "e", "Ar+"), 1.0e-14)


@pytest.fixture
def quiet():
    """Silence the placeholder warnings of the illustrative models."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        yield


# -- species and reactions -----------------------------------------------------------


# -- the global model ----------------------------------------------------------------


# -- the magnetron -------------------------------------------------------------------


# -- the 1D fluid --------------------------------------------------------------------


def test_fluid_species_and_boundaries():
    fluid = FluidSpecies(ARGON, diffusion="1 cm2 / s")
    assert fluid.diffusion == pytest.approx(1e-4)
    ions = FluidSpecies(ARGON_ION, mobility=100 * u.cm**2 / (u.V * u.s))
    assert ions.mobility == pytest.approx(1e-2)
    assert Boundary.density("1e10 cm^-3", "3 eV").value == pytest.approx(1e16)
    assert Boundary.density(1e16, 300 * u.K).temperature == pytest.approx(
        300 * KELVIN_IN_EV
    )
    assert Boundary.flux("1e12 cm^-2 s^-1").value == pytest.approx(1e16)
    assert Boundary.outflow("1 km / s").value == pytest.approx(1e3)
    assert Boundary.wall().value == 0.0
    assert PotentialBoundary.potential("10 V").value == 10.0
    assert PotentialBoundary.field("1 kV / m").value == pytest.approx(1e3)
    with pytest.raises(ValueError, match="value"):
        Boundary.flux("1 m / s")
    with pytest.raises(ValueError, match="mobility"):
        FluidSpecies(ARGON_ION, mobility="1 m")


def test_fluid1d_settings():
    model = Fluid1D(
        species=[FluidSpecies(ELECTRON, 1e3), FluidSpecies(ARGON_ION, 10.0)],
        reactions=[IONIZATION],
        length="5 cm",
        cells=10,
        fixed={"Ar": np.full(10, 1e21) * u.m**-3},
        gas_temperature="300 K",
        heating="2 W / cm3",
        sources={"Ar+": "1e14 cm^-3 s^-1"},
    )
    assert model.length == pytest.approx(0.05)
    assert model.gas_temperature == pytest.approx(300 * KELVIN_IN_EV)
    assert model.heating == pytest.approx(2e6)
    assert model.sources["Ar+"] == pytest.approx(1e20)
    assert isinstance(model.fixed["Ar"], np.ndarray)
    heating = np.linspace(1.0, 2.0, 10)
    plain = Fluid1D(
        model.species, [IONIZATION], 0.05, 10, {"Ar": 1e21}, heating=heating
    )
    assert plain.heating is heating
    packed = model.pack({"e": "1e9 cm^-3", "Ar+": 1e15}, "3 eV", 0.0 * u.V)
    assert np.allclose(packed, model.pack({"e": 1e15, "Ar+": 1e15}, 3.0, 0.0))
    with pytest.raises(ValueError, match="dt"):
        model.advance(packed, "1 ns", "1 m")
    with pytest.raises(ValueError, match="length"):
        Fluid1D(model.species, [IONIZATION], "5 s", 10, {"Ar": 1e21})


# -- the RF driver -------------------------------------------------------------------


# -- the neutralizer -----------------------------------------------------------------


# -- gas dynamics --------------------------------------------------------------------


# -- the dispersion relations and the 2D drift fluid ---------------------------------


def test_dispersion_settings():
    plasma = Plasma("1e11 cm^-3", "-2.2 kV/m", "6 mT", "11.4 eV", "-2.2 mm")
    assert plasma.density == pytest.approx(1e17)
    assert plasma.e_field == pytest.approx(-2200.0)
    assert plasma.b_field == pytest.approx(6e-3)
    assert plasma.density_length == pytest.approx(-2.2e-3)
    assert plasma.field_length == np.inf
    assert ColdIons("39.948 u", ["1 km/s", "0 m/s"]).flow == pytest.approx((1e3, 0.0))
    assert KineticIons(temperature="300 K").temperature == pytest.approx(
        300 * KELVIN_IN_EV
    )
    with pytest.raises(ValueError, match="b_field"):
        Plasma(1e17, -2200.0, "6 m", 11.4, -2.2e-3)
    x = np.linspace(0.0, 0.01, 3)
    profile = xr.Dataset(
        {
            "density": ("x", np.full(3, 1e15) * np.exp(-x / 0.003)),
            "e_field": ("x", np.full(3, -2200.0)),
            "b_field": ("x", np.full(3, 6e-3)),
            "electron_temperature": ("x", np.full(3, 11.4)),
        },
        coords={"x": x},
    )
    with pytest.raises(ValueError, match="ky"):
        scan_profile(profile, "1 m")


def test_drift_fluid_settings():
    model = DriftFluid2D(
        "2.5 cm",
        5 * u.cm,
        4,
        4,
        voltage="260 V",
        magnetic_field="20 mT",
        gas_density="1.45e14 cm^-3",
        electron_temperature="5 eV",
        momentum_rate="1e-7 cm3/s",
        ion_mass_u="39.948 u",
        ion_temperature="300 K",
    )
    assert model.length_x == pytest.approx(0.025)
    assert model.magnetic_field == pytest.approx(0.02)
    assert model.gas_density == pytest.approx(1.45e20)
    assert model.momentum_rate == pytest.approx(1e-13)
    assert model.ion_temperature == pytest.approx(300 * KELVIN_IN_EV)
    state = model.initial_state("1e9 cm^-3", "3 eV")
    assert state.electron_density[0, 0] == pytest.approx(1e15)
    assert state.electron_temperature[0, 0] == 3.0
    with pytest.raises(ValueError, match="probe_x"):
        model.run(state, "1 ns", probe_x="1 s")
    field = exponential_field("120 mT", 0.3 * 2.5 * u.cm)
    assert field(0.0) == pytest.approx(0.12)
    with pytest.raises(ValueError, match="voltage"):
        DriftFluid2D(0.025, 0.05, 4, 4, voltage="1 A")
