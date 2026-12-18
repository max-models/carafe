"""The sputter wind from the gas dynamics: the gas in front of a magnetron target.

`sputter_wind_gas` builds the compressible gas (`gasdynamics.GasDynamics`) in front of
the target of a `globalplasma.magnetron.Magnetron` with a sputtered flux, and
`wind_efficiency_from_gas_dynamics` derives from it the wind efficiency ``eta(Gamma)``
(`globalplasma.magnetron.WindEfficiency`) that makes the 0D model's argon rarefaction the gas's.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from gasdynamics import ARGON_MASS, Boundary, ThermalRelaxation, binary_diffusion
from gasdynamics.model import GasDynamics
from globalplasma.magnetron import Magnetron, WindEfficiency
from methodcard import method
from plasma_params.units import to_array
from plasmacoll.constants import ATOMIC_MASS, BOLTZMANN, ELEMENTARY_CHARGE

__all__ = [
    "WIND_CHANNEL_WIDTH",
    "WIND_COLLISION_DIAMETER",
    "WIND_FLUXES",
    "WIND_GAS_CONDUCTIVITY",
    "sputter_wind_gas",
    "wind_efficiency_from_gas_dynamics",
]

E = ELEMENTARY_CHARGE

#: The mean hard-sphere diameter of argon and the metal atoms in the diffusion of the
#: metal through the gas, in m: PLACEHOLDER (argon 3.6, titanium 3.0 angstrom, unchecked).
WIND_COLLISION_DIAMETER = 3.3e-10
#: The heat conductivity of argon at 300 K in W/(m K): PLACEHOLDER, to check.
WIND_GAS_CONDUCTIVITY = 0.02
#: The width of the channel whose side walls cool the gas, in m: PLACEHOLDER (a free
#: molecular heat exchange with walls this far apart, of the order of a racetrack).
WIND_CHANNEL_WIDTH = 0.01
#: The sputtered fluxes (m^-2 s^-1) `wind_efficiency_from_gas_dynamics` evaluates by
#: default: about 0.5 to 150 A on the default target of 10 cm^2.
WIND_FLUXES = (1.0e21, 3.0e21, 1.0e22, 3.0e22, 1.0e23, 4.0e23)


def sputter_wind_gas(
    magnetron: Magnetron,
    flux: float,
    *,
    metal_energy: float | None = None,
    cells: int = 40,
) -> GasDynamics:
    """The gas in front of the target of a magnetron as a `fluidplasma.GasDynamics`.

    One dimension along the height of the ionization region (``region_height``): the
    target at ``x = 0`` emits ``flux`` sputtered atoms per m^2 and s, the far end is a
    reservoir of argon at the filling pressure and the gas temperature (the refill), and
    the side walls of a channel ``WIND_CHANNEL_WIDTH`` wide cool the gas. The atoms
    leave with ``metal_energy`` (eV; default ``2 k T_g``: cold atoms at the gas
    temperature, as the global model assumes). The diffusion of the metal (hard spheres
    of ``WIND_COLLISION_DIAMETER``), the conductivity ``WIND_GAS_CONDUCTIVITY`` and
    the channel width are placeholders. The gas starts at rest at the filling state.

    This is the continuum (Euler, with species diffusion) limit: at 1 Pa the mean free
    path of argon is a few mm, a Knudsen number of the region near 1, so a kinetic
    (DSMC) check is due.
    """
    temperature = magnetron.gas_temperature
    if metal_energy is None:
        metal_energy = 2.0 * BOLTZMANN * temperature / E
    metal_mass = magnetron.material.mass_u * ATOMIC_MASS

    def diffusion(t: np.ndarray, p: np.ndarray) -> np.ndarray:
        diameter = WIND_COLLISION_DIAMETER
        return np.asarray(binary_diffusion(ARGON_MASS, metal_mass, diameter, t, p))

    model = GasDynamics.uniform(
        magnetron.region_height,
        cells,
        metal_mass=metal_mass,
        diffusion=diffusion,
        thermal_conductivity=WIND_GAS_CONDUCTIVITY,
        boundaries={
            "x_lower": Boundary.wall(
                temperature, metal_flux=flux, metal_energy=metal_energy
            ),
            "x_upper": Boundary.inflow(magnetron.pressure, temperature),
        },
    )
    mean_speed = np.sqrt(8.0 * BOLTZMANN * temperature / (np.pi * ARGON_MASS))
    model.relaxation.append(
        ThermalRelaxation(2.0 * mean_speed / (3.0 * WIND_CHANNEL_WIDTH))
    )
    model.set_uniform(magnetron.pressure, temperature)
    return model


@method(
    equations={
        "argon": r"\frac{dn_\mathrm{Ar}}{dt} + \frac{dn_{\mathrm{Ar}^+}}{dt} = \frac{n_\mathrm{fill} - n_\mathrm{Ar}}{\tau} - \eta_w \frac{\Gamma A_t}{V} \;\Rightarrow\; \Delta_\mathrm{0D} = 1 - \frac{n_\mathrm{Ar}}{n_\mathrm{fill}} = \frac{\eta_w \tau \Gamma}{h_r n_\mathrm{fill}}",
        "efficiency": r"\eta_w(\Gamma_k) = \frac{\Delta_\mathrm{gas}(\Gamma_k)\, h_r n_\mathrm{fill}}{\tau \Gamma_k}, \qquad \Delta_\mathrm{gas} = 1 - \frac{\langle n_\mathrm{Ar} \rangle_x}{n_\mathrm{fill}}",
        "interpolation": r"\ln\eta_w(\Gamma) = \mathrm{PCHIP}_k(\ln\Gamma), \quad \text{constant outside } [\Gamma_1, \Gamma_K]",
    },
    assumptions=(
        r"the 0D argon budget at steady state: the ions return as neutrals and only neutrals flow out, so $n_\mathrm{Ar}$ follows from the wind alone (the seed adds $\tau S_\mathrm{seed}/n_\mathrm{fill} \lesssim 10^{-5}$)",
        r"the gas dynamics (`sputter_wind_gas`) is the continuum (Euler) limit at Knudsen numbers near 1: a DSMC check is due",
        r"cold sputtered atoms at the gas temperature, no return of the ions as neutrals and no ionization in the gas dynamics: $\eta_w$ is the wind alone",
        r"$\eta_w$ absorbs the placeholder refill time $\tau$ and height $h_r$: it holds for the magnetron it was derived for",
    ),
    references=(
        "Hecimovic and von Keudell, J. Phys. D 51, 453001 (2018)",
        "[Raadu et al., Plasma Sources Sci. Technol. 20, 065007 (2011)](https://doi.org/10.1088/0963-0252/20/6/065007)",
    ),
    components=(GasDynamics,),
)
def wind_efficiency_from_gas_dynamics(
    magnetron: Magnetron,
    fluxes: Sequence[float] = WIND_FLUXES,
    *,
    gas: Callable[[float], GasDynamics] | None = None,
    tolerance: float = 1.0e-4,
    max_time: float = 1.0e-2,
) -> WindEfficiency:
    """The wind efficiency ``eta(Gamma)`` that makes the global model's rarefaction the gas's.

    For each sputtered flux ``Gamma`` (m^-2 s^-1) the compressible gas in front of the
    target (``gas(Gamma)``, default `sputter_wind_gas` of ``magnetron``) is run to its
    steady state (`fluidplasma.GasDynamics.steady_state` with ``tolerance`` and
    ``max_time``), and its mean argon deficit ``Delta = 1 - <n_Ar> / n_fill`` sets
    ``eta``. In the global model's steady state the argon is fed and flows out on the
    refill time ``tau``, the ions return as neutrals, and the wind removes
    ``eta Gamma A_t / V``, so ``1 - n_Ar / n_fill = eta tau Gamma / (h_r n_fill)``
    whatever the plasma; equal deficits give

        eta(Gamma) = Delta(Gamma) h_r n_fill / (tau Gamma).

    The result interpolates between the fluxes (`WindEfficiency`) and is for this
    magnetron's refill time, height and pressure: pass it as its ``wind_efficiency``
    (``dataclasses.replace(magnetron, wind_efficiency=eta)``). Each flux takes a few
    seconds with the default gas.

    The gas dynamics is the continuum (Euler) limit. At 1 Pa the mean free path of
    argon is a few mm, so the Knudsen number of the ionization region is near 1 and a
    kinetic (DSMC) check of this rarefaction, and so of ``eta``, is still due; the
    diffusion coefficient, conductivity and side-wall cooling of the default gas are
    placeholders.
    """
    points = np.sort(np.asarray(to_array(fluxes, "m^-2 / s", "fluxes"), float).ravel())

    def default_gas(flux: float) -> GasDynamics:
        return sputter_wind_gas(magnetron, flux)

    build = default_gas if gas is None else gas

    fill = magnetron.gas_density
    scale = magnetron.region_height * fill / magnetron.refill_time
    deficits, efficiencies = [], []
    for flux in points:
        model = build(float(flux))
        state = model.steady_state(tolerance=tolerance, max_time=max_time)
        deficit = 1.0 - float(np.mean(state.gas_number)) / fill
        deficits.append(deficit)
        efficiencies.append(max(deficit, 0.0) * scale / flux)
    return WindEfficiency(tuple(points), tuple(efficiencies), tuple(deficits))
