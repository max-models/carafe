"""The sputter wind from the gas dynamics."""

from __future__ import annotations

import numpy as np
import pytest
from globalplasma.magnetron import Magnetron

from fluidplasma.sputter_wind import sputter_wind_gas, wind_efficiency_from_gas_dynamics

pytestmark = pytest.mark.filterwarnings("ignore:.*placeholders, not data")


def test_the_wind_efficiency_from_the_gas_dynamics_matches_its_deficit() -> None:
    """``eta`` makes the 0D deficit the gas's mean deficit; a coarse, cheap gas."""
    magnetron = Magnetron()
    fluxes = (3.0e21, 3.0e22)

    def gas(flux: float):
        return sputter_wind_gas(magnetron, flux, cells=12)

    eta = wind_efficiency_from_gas_dynamics(magnetron, fluxes, gas=gas, tolerance=1e-3)
    assert eta.flux == fluxes
    deficits = np.array(eta.deficit)
    assert np.all((deficits > 0.0) & (deficits < 1.0))
    assert deficits[1] > deficits[0]  # more sputtering, more rarefaction
    assert eta.efficiency[1] < eta.efficiency[0]  # but less per sputtered atom
    for flux, deficit, value in zip(fluxes, deficits, eta.efficiency, strict=True):
        zero_d = value * magnetron.refill_time * flux
        zero_d /= magnetron.region_height * magnetron.gas_density
        assert zero_d == pytest.approx(deficit, rel=1e-12)
    # the gas: the target emits the flux into argon at the filling pressure
    model = gas(fluxes[0])
    assert model.boundaries["x_lower"].metal_flux == fluxes[0]
    assert model.boundaries["x_upper"].pressure == magnetron.pressure
    assert model.hierarchy.bounds[0][1] == magnetron.region_height
