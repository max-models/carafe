"""The 1D DC magnetron of Boeuf as a fluid: magnetized electrons, a cathode sheath, argon.

The axial profile of a DC magnetron between a cathode at ``x = 0`` and a grounded anode
at ``x = d``, in argon, with the magnetic field perpendicular to the discharge and
decaying away from the cathode, ``B(x) = B_0 exp(-x / (0.3 d))``: the 1D case of J. P.
Boeuf, *Spoke formation in low temperature E×B plasmas* (arXiv:2211.17051), a PIC
simulation (picnic's ``boeuf_dc_magnetron_1d`` example). `Magnetron1D` sets it up as a
`Fluid1D`:

- electrons as a drift-diffusion fluid with an energy equation, magnetized: the
  cross-field mobility of `CrossFieldTransport` with the momentum-transfer frequency of
  their collisions on the argon and an optional anomalous collision frequency (a closure,
  e.g. `HallParameter`; the paper's transport is classical, the default);
- Ar+ with momentum (unmagnetized, collisional through a constant mobility), so the
  cathode sheath forms;
- the cathode emits a fixed **net** electron current density ``j_e0`` (Boeuf re-emits
  every electron coming back), a prescribed electron flux at ``x = 0`` with the emission
  temperature; the anode absorbs both species;
- Poisson's equation between ``-V`` at the cathode and 0 at the anode.

The discharge current at the anode ``j_ed`` sets the multiplication ``M = j_ed / j_e0``.
`Magnetron1D.steady_state` returns the steady profiles as an xarray dataset. `BOEUF`
holds the paper's numbers.

**Data.** The electron-argon rates are the Maxwellian fits of Lieberman and Lichtenberg
(`globalplasma.magnetron`), not the SIGLO cross sections of the paper (LXCat's data may
not be redistributed): ionization (15.76 eV), one lumped excitation (11.56 eV) and the
elastic collisions, whose three rate coefficients times the gas density give the
momentum-transfer frequency, an effective momentum-transfer cross section as in SIGLO.
The Ar+ mobility is the low-field reduced mobility ``K_0 = 1.53 cm^2/(V s)``: a
PLACEHOLDER, since charge exchange makes it fall with the field in the sheath.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import xarray as xr
from globalplasma.magnetron import (
    ARGON_EXCITATION_ENERGY,
    ARGON_IONIZATION_ENERGY,
    argon_elastic,
    argon_excitation,
    argon_ionization,
)
from globalplasma.reactions import Reaction
from globalplasma.species import ELECTRON, Species
from methodcard import method
from plasma_params.units import convert_units, unit_field
from plasmacoll.argon import ARGON_MASS
from plasmacoll.constants import ATOMIC_MASS, BOLTZMANN, ELEMENTARY_CHARGE
from plasmacoll.datasets import variable

from fluidplasma.fluid1d import (
    AnomalousClosure,
    Boundary,
    CrossFieldTransport,
    Fluid1D,
    FluidSpecies,
    FluidState,
    PotentialBoundary,
)

__all__ = [
    "BOEUF",
    "ExponentialField",
    "Magnetron1D",
    "argon_reactions",
]

E = ELEMENTARY_CHARGE
#: Loschmidt's number (m^-3), the density of the reduced mobility (0 °C, 1 atm).
LOSCHMIDT = 2.686780111e25
#: The low-field reduced mobility of Ar+ in Ar (m^2/(V s)). PLACEHOLDER: it falls with
#: the field (charge exchange), which the sheath reaches.
ARGON_ION_REDUCED_MOBILITY = 1.53e-4

#: The 1D results quoted in the text of Boeuf (arXiv:2211.17051), conditions of his
#: figure 2; the values at x = 1.8 cm are the plasma parameters of his section III.C,
#: the peak density read from his figure 2.
BOEUF = {
    "anode_current_density": 5.1,  # A/m^2
    "multiplication": 170.0,
    "electron_density": 0.8e15,  # m^-3, at x = 1.8 cm
    "electric_field": -2200.0,  # V/m, at x = 1.8 cm
    "electron_temperature": 11.4,  # eV, at x = 1.8 cm
    "probe_position": 0.018,  # m
    "peak_density": 2.45e15,  # m^-3, figure 2
    "peak_position": 0.0105,  # m, figure 2
}


def argon_reactions() -> tuple[Reaction, Reaction, Reaction]:
    """Ionization, excitation and elastic collisions of electrons on argon.

    The Maxwellian rate fits of Lieberman and Lichtenberg (`globalplasma.magnetron`),
    named ``"ionization"``, ``"excitation"`` and ``"elastic"``.
    """
    return (
        Reaction(
            ("e", "Ar"),
            ("e", "e", "Ar+"),
            argon_ionization,
            electron_energy_loss=ARGON_IONIZATION_ENERGY,
            name="ionization",
        ),
        Reaction(
            ("e", "Ar"),
            ("e", "Ar"),
            argon_excitation,
            electron_energy_loss=ARGON_EXCITATION_ENERGY,
            name="excitation",
        ),
        Reaction(
            ("e", "Ar"),
            ("e", "Ar"),
            argon_elastic,
            elastic_mass=ARGON_MASS,
            name="elastic",
        ),
    )


@dataclass(frozen=True)
class ExponentialField:
    """The field ``B(x) = peak exp(-x / decay_length)`` (T, ``x`` in m)."""

    peak: float
    decay_length: float

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """``B`` at the positions ``x``."""
        return self.peak * np.exp(-np.asarray(x) / self.decay_length)


@method(
    equations={
        "field": r"B(x) = B_0\, e^{-x / (a d)}, \qquad B_0 = 120\ \mathrm{mT}, \quad a = 0.3",
        "gas": r"n_g = \frac{p}{k_B T_g}, \qquad \mu_i = K_0 \frac{N_L}{n_g}",
        "cathode": r"\phi(0) = -V, \qquad \Gamma_e(0) = \frac{j_{e0}}{e}, \qquad \Gamma_w(0) = 2 T_\mathrm{emit} \Gamma_e(0), \qquad \text{Ar}^+ \text{ absorbed}",
        "anode": r"\phi(d) = 0, \qquad \text{electrons and Ar}^+ \text{ absorbed}, \qquad j_{ed} = e(\Gamma_e - \Gamma_i)(d), \qquad M = j_{ed}/j_{e0}",
        "collisions": r"\nu_m = n_g\big(K_\mathrm{el} + K_\mathrm{ex} + K_\mathrm{iz}\big)(T_e)",
    },
    assumptions=(
        r"Maxwellian electrons with the rate fits of Lieberman and Lichtenberg, not the SIGLO cross sections of the paper; their sum is the momentum-transfer frequency",
        r"the cathode emits a fixed net electron current (every returning electron re-emitted, as in Boeuf); no ion-induced secondary emission",
        r"Ar+ unmagnetized, with momentum and a constant low-field mobility (PLACEHOLDER $K_0$), isothermal at the gas temperature; the argon a uniform fixed background",
        r"classical electron transport unless an anomalous closure is given",
    ),
    references=(
        "[Boeuf, Spoke formation in low temperature E×B plasmas, arXiv:2211.17051](https://arxiv.org/abs/2211.17051)",
    ),
    components=(Fluid1D,),
)
@dataclass(frozen=True)
class Magnetron1D:
    """Boeuf's 1D DC magnetron as a `Fluid1D`; see the module docstring.

    Attributes:
        gap: The cathode-anode distance ``d`` (m).
        voltage: The cathode at ``-voltage`` (V); the anode is grounded.
        pressure: The argon pressure (Pa).
        gas_temperature: The argon temperature (K).
        b_max: The field at the cathode ``B_0`` (T).
        b_decay_fraction: ``a`` of ``B = B_0 exp(-x / (a d))``.
        net_current_density: The net electron current density ``j_e0`` emitted by the
            cathode (A/m^2).
        emission_temperature: The temperature of the emitted electrons (eV).
        ion_reduced_mobility: ``K_0`` of Ar+ in Ar (m^2/(V s)), PLACEHOLDER.
        cells: The number of cells.
        anomalous: The closure of the anomalous collision frequency (e.g.
            `HallParameter`); ``None``: classical transport, as in the paper.

    The physical settings take astropy Quantities or strings such as ``"2 cm"`` too.
    """

    gap: float = unit_field("m", 0.02)
    voltage: float = unit_field("V", 260.0)
    pressure: float = unit_field("Pa", 0.6)
    gas_temperature: float = unit_field("K", 300.0)
    b_max: float = unit_field("T", 0.12)
    b_decay_fraction: float = 0.3
    net_current_density: float = unit_field("A / m^2", 0.03)
    emission_temperature: float = unit_field("eV", 1.0)
    ion_reduced_mobility: float = unit_field("m^2 / (V s)", ARGON_ION_REDUCED_MOBILITY)
    cells: int = 200
    anomalous: AnomalousClosure | None = None

    def __post_init__(self) -> None:
        """Convert the units and check the settings."""
        convert_units(self)
        positive = (
            self.gap,
            self.pressure,
            self.gas_temperature,
            self.b_decay_fraction,
            self.net_current_density,
            self.emission_temperature,
            self.ion_reduced_mobility,
        )
        if min(positive) <= 0.0 or self.b_max < 0.0:
            raise ValueError("the magnetron's settings must be > 0 (B_0 >= 0)")

    @property
    def gas_density(self) -> float:
        """The argon density ``p / (k_B T_g)`` (m^-3)."""
        return self.pressure / (BOLTZMANN * self.gas_temperature)

    @property
    def magnetic_field(self) -> ExponentialField:
        """``B(x)`` (T)."""
        return ExponentialField(self.b_max, self.b_decay_fraction * self.gap)

    def model(self) -> Fluid1D:
        """The `Fluid1D` of the discharge."""
        reactions = argon_reactions()
        ion = Species.atomic("Ar+", ARGON_MASS / ATOMIC_MASS, 1)
        ion_mobility = self.ion_reduced_mobility * LOSCHMIDT / self.gas_density
        return Fluid1D(
            [
                # the mobility is not used: nu_m comes from the collisions
                FluidSpecies(ELECTRON, 1.0),
                FluidSpecies(ion, ion_mobility, momentum=True),
            ],
            reactions,
            self.gap,
            self.cells,
            fixed={"Ar": self.gas_density},
            gas_temperature=BOLTZMANN * self.gas_temperature / E,
            boundaries={
                "left": {
                    "e": Boundary.flux(
                        self.net_current_density / E, self.emission_temperature
                    )
                }
            },
            potential={
                "left": PotentialBoundary.potential(-self.voltage),
                "right": PotentialBoundary.potential(0.0),
            },
            cross_field=CrossFieldTransport(
                self.magnetic_field, reactions, self.anomalous
            ),
        )

    def initial_guess(
        self,
        model: Fluid1D,
        density: float = 2.0e15,
        electron_temperature: float = 8.0,
    ) -> np.ndarray:
        """Start unknowns: a sine of ``density`` peaking mid-gap, a linear potential."""
        x = model.x
        n = density * np.sin(np.pi * (x + 0.1 * self.gap) / (1.2 * self.gap)) + 1.0e13
        phi = -self.voltage * (1.0 - x / self.gap)
        return model.pack({"e": n, "Ar+": n}, electron_temperature, phi)

    def steady_state(
        self, start: xr.Dataset | None = None, **settings: float
    ) -> xr.Dataset:
        """The steady discharge, as `dataset` gives it.

        ``start`` is an earlier result on the same cells to start from (a warm start,
        e.g. in a scan of the closure); else `initial_guess`. ``settings`` go to
        `Fluid1D.steady_state` (by default ``dt = 1e-10``, ``max_dt = 1e-3``).
        """
        model = self.model()
        if start is None:
            unknowns = self.initial_guess(model)
        else:
            unknowns = model.pack(
                {
                    "e": start.electron_density.values,
                    "Ar+": start.ion_density.values,
                },
                start.electron_temperature.values,
                start.potential.values,
                {"Ar+": start.ion_flux.values},
            )
        options: dict[str, Any] = {"dt": 1.0e-10, "max_dt": 1.0e-3, **settings}
        state = model.steady_state(unknowns, **options)
        return self.dataset(model, state)

    def dataset(self, model: Fluid1D, state: FluidState) -> xr.Dataset:
        """The profiles of a state: on the cells ``x`` and the faces ``x_face`` (m).

        On the cells the densities, ``T_e``, the potential and the ionization rate; on
        the faces the field, the fluxes (along ``x``), the discharge current density
        ``e (Gamma_e - Gamma_i)`` (positive, uniform at a steady state), ``B`` and the electron
        transport (collision frequencies, Hall parameter, mobility); the anode current
        density ``j_ed`` and the multiplication ``M = j_ed / j_e0``.
        """
        transport = model.transport(state)
        efield = model.electric_field(state)
        electrons, ions = state.fluxes["e"], state.fluxes["Ar+"]
        current = E * (electrons - ions)  # towards the cathode
        data = {
            "electron_density": variable(
                "x", state.densities["e"], "electron density $n_e$", "m^-3"
            ),
            "ion_density": variable(
                "x", state.densities["Ar+"], "ion density $n_i$", "m^-3"
            ),
            "electron_temperature": variable(
                "x", state.electron_temperature, "electron temperature $T_e$", "eV"
            ),
            "potential": variable("x", state.potential, r"potential $\phi$", "V"),
            "ionization_rate": variable(
                "x",
                state.reaction_rates["ionization"],
                r"ionization rate $n_e n_g K_\mathrm{iz}$",
                "m^-3 s^-1",
            ),
            "electric_field": variable("x_face", efield, "electric field $E_x$", "V/m"),
            "electron_flux": variable(
                "x_face", electrons, r"electron flux $\Gamma_e$", "m^-2 s^-1"
            ),
            "ion_flux": variable("x_face", ions, r"ion flux $\Gamma_i$", "m^-2 s^-1"),
            "current_density": variable(
                "x_face",
                current,
                r"discharge current density $e(\Gamma_e - \Gamma_i)$",
                "A/m^2",
            ),
            "magnetic_field": variable(
                "x_face", transport["magnetic_field"], "magnetic field $B$", "T"
            ),
            "collision_frequency": variable(
                "x_face",
                transport["collision_frequency"],
                r"collision frequency $\nu_m$",
                "s^-1",
            ),
            "anomalous_collision_frequency": variable(
                "x_face",
                transport["anomalous_collision_frequency"],
                r"anomalous collision frequency $\nu_\mathrm{ano}$",
                "s^-1",
            ),
            "hall_parameter": variable(
                "x_face",
                transport["hall_parameter"],
                r"Hall parameter $\omega_{ce}/\nu$",
            ),
            "electron_mobility": variable(
                "x_face",
                transport["mobility"],
                r"cross-field mobility $\mu_\perp$",
                "m^2/(V s)",
            ),
            "anode_current_density": variable(
                (), current[-1], "anode current density $j_{ed}$", "A/m^2"
            ),
            "multiplication": variable(
                (), current[-1] / self.net_current_density, "multiplication $M$"
            ),
            "converged": variable((), state.converged, "converged"),
        }
        coords = {
            "x": ("x", model.x, {"long_name": "$x$", "units": "m"}),
            "x_face": (
                "x_face",
                model.faces,
                {"long_name": "$x$ (faces)", "units": "m"},
            ),
        }
        attrs = {
            "voltage": self.voltage,
            "pressure": self.pressure,
            "gas_density": self.gas_density,
            "net_current_density": self.net_current_density,
        }
        return xr.Dataset(data, coords=coords, attrs=attrs)
