"""A compressible neutral-gas model for the gas in front of a sputtering target.

The gas of a magnetron is not at rest: the sputtered atoms leave the target with
electronvolts of energy (the *sputter wind*), the ions that hit the target come back as
neutrals, and the plasma ionizes the gas and drags it along. Together these rarefy the
argon in front of the racetrack, which decides the spoke mode number, the merging of
spokes and the homogeneous regime (Hecimovic and von Keudell, *J. Phys. D* 51, 453001,
2018). `GasDynamics` is the neutral-gas side of that: a two-species gas (argon
and the sputtered metal) with one velocity and one temperature, on the patches of a
`patchwork.AMRHierarchy` in one, two or three dimensions (``x`` from the target, ``y``
azimuthal, ``z`` across), refined or not.

**Equations.** The conserved variables are the densities of the gas ``rho_g`` and of the
metal ``rho_m``, the momentum (three components in any dimension: the ones across a 1D
or 2D domain are carried along) and the total energy ``E``; the equation of state is an
ideal gas of the number density ``n = rho_g / m_g + rho_m / m_m``, ``p = n k T``,
``E = p / (gamma - 1) + rho |u|^2 / 2``, with ``gamma = 5/3`` (monatomic):

    d rho_g/dt + div (rho_g u) = - div J_g + S_g,        J_g = - J_m,
    d rho_m/dt + div (rho_m u) = - div J_m + S_m,        J_m = - rho D grad Y,
    d (rho u)/dt + div (rho u u + p) = S_u,
    dE/dt + div ((E + p) u) = - div (J_m (h_m - h_g)) + div (kappa grad T) + S_E,

with ``Y = rho_m / rho`` the metal mass fraction, ``h_s = gamma k T / ((gamma - 1) m_s)``
the enthalpy per mass of a species (the diffusion carries it) and ``D`` the binary diffusion
coefficient. There is no viscosity and, unless ``thermal_conductivity`` is given, no heat
conduction: the transport that remains is the diffusion of the species. Without
``thermal_conductivity`` the heat a wall exchanges stays in the cell next to it (it reaches
the bulk only by compression), so set it (argon: of the order of 0.02 W/(m K), a
PLACEHOLDER to check) when a wall temperature matters. **This is the
continuum limit.** At 1 Pa the mean free path of argon is a few millimetres, against
centimetres for the ionization region, so the Knudsen number is of order 0.1 to 1 and a
kinetic (DSMC) check of any result is due.

**Sources, all plain inputs** (the model knows nothing about the plasma):

- *The sputter wind*, on a wall boundary: ``metal_flux`` atoms per m^2 and s leave the
  wall into the gas with the mean energy ``metal_energy`` (an effusive flux of the
  temperature ``E / 2k``: a flux-weighted half Maxwellian, with ``2kT`` per atom and the
  normal momentum ``m sqrt(pi k T / 2m)`` per atom).
- *The return of the ions*: ``gas_return_flux`` argon atoms per m^2 and s leave the wall
  at ``gas_return_temperature`` (the target temperature by default).
- *Sticking* of the metal at the wall (the free-molecular flux ``n v / 4`` times
  ``metal_sticking``) and the *heat exchange* with a wall of the temperature
  ``temperature``: the free-molecular energy flux ``alpha (n v / 4) 2k (T - T_w)`` with
  the accommodation coefficient ``alpha``.
- *Volume sources* (`VolumeSource`: atoms created at a temperature and a velocity),
  *sinks* (``model.sinks[species]``, atoms removed per m^3 and s, or
  ``model.sink_frequencies[species]``, a loss frequency in 1/s, e.g. the ionization of
  the gas ``n_e k_iz``: the atoms leave with their own velocity and thermal energy) and
  *exchange with the plasma ions* (`IonExchange`: momentum ``rho nu (u_i - u)`` and the
  frictional and thermal heating). They may be changed between steps: the interface to a
  plasma model that evaluates them from its own state.
- *Cooling by unresolved walls* (`ThermalRelaxation`): a loss frequency of the heat.
  The energy of the sputtered atoms (several eV per atom, against 0.04 eV for the gas) is
  the largest heat source of the gas of a magnetron, and without a way to leave it the
  gas heats until it blows out of the domain.

**Inputs in space.** A volume input (a rate, a frequency, an ion velocity or
temperature) is a number, a function of the cell-centre coordinates (``f(x)``,
``f(x, y)`` or ``f(x, y, z)``) or an array of the shape of the base level, which finer
patches take piecewise constant (the plasma model's grid is usually the base level). A
flux of a wall is a number, a function of the coordinates of the face centres, or an
array of the shape of the base level's face (``(ny,)`` for the ``x`` faces in 2D,
``(ny, nz)`` in 3D).

**Boundaries**, per face of the domain that is not periodic (``"x_lower"``,
``"x_upper"``, ``"y_lower"``, ... as in `patchwork.spaces.boundaries.faces_of`; the
periodic axes are those of the hierarchy): `Boundary.wall` (reflecting, with the sources
above), `Boundary.inflow` (a reservoir of the fill gas at a pressure and temperature, free
of metal: the refill) and `Boundary.outflow` (zero gradient). By default ``x_lower`` is a
wall, ``x_upper`` an outflow and any other face a wall.

**Numerics.** Finite volumes on the patches (two halo cells, filled by the hierarchy and
at the domain's faces by the boundaries), MUSCL reconstruction of the primitive variables
with a slope limiter along each axis, the HLLC flux with the two tangential momenta and
the species carried as passive fractions, SSP-RK3 with all levels on one time step and
refluxing at coarse–fine faces (`patchwork.FluxRegister`, the three stages recorded with
the weights ``dt/6, dt/6, 2 dt/3`` of the scheme's effective flux). The diffusion and the
heat conduction follow each step by backward Euler on the leaf cells, unsplit in all
directions (`patchwork.CellOperator`, arithmetic face means, conservative coarse–fine
faces): ``(rho/dt) Y - div(rho D grad Y) = rho_m / dt`` and ``(c_v/dt) T - div(kappa grad
T) = c_v T_old / dt`` with ``c_v = n k / (gamma - 1)``; the enthalpy the metal flux
carries is the divergence of ``rho D (h_m - h_g) grad Y`` of the new ``Y`` (a second
operator, applied). An inflow face holds ``Y = 0`` and its reservoir temperature, the
other faces no flux. The step is limited by the acoustic CFL and by the share of a cell
the sources may change in one step (``source_cfl``) only. The sum of every conserved
quantity changes only by what the boundaries and the sources bring in, to round-off, on
refined hierarchies too: `GasDynamics.budget` records those, which the tests use.

**Data.** Every number that describes a material (the mean energy of the sputtered
atoms, the diffusion coefficient, the accommodation, the sticking coefficient) is an input,
and the defaults below are **PLACEHOLDERS** of the right order, to be replaced by data:
the energy distribution of the sputtered atoms from SRIM or the Thompson distribution with
the binding energy of the target (the mean is several eV, with a tail to the incident
energy), the diffusion coefficient from `binary_diffusion` with measured collision
diameters or a collision integral, the accommodation of argon on a metal surface from
molecular-beam data.

**Not yet.** Graded axes, r–z, domains that do not fill their rectangle, subcycling of
the finer levels and splitting a patch's fields between ranks.

Units: SI throughout (kg, m, s, Pa, K); the mean energy of the sputtered atoms in eV.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import xarray as xr
from methodcard import ConvergenceProblem, Rule, method
from plasmacoll.constants import ATOMIC_MASS, BOLTZMANN, ELEMENTARY_CHARGE
from plasmacoll.units import (
    convert_units,
    is_quantity,
    to_array,
    to_unit,
    unit_field,
    unit_metadata,
)
from scope_profiler import profile, region

from carafe._profiling import _PROFILE_TAGS
from carafe.datasets import variable
from carafe.limiters import LIMITERS

if TYPE_CHECKING:
    from patchwork import AMRHierarchy, CompositeCells, Patch

__all__ = [
    "ARGON_MASS",
    "Boundary",
    "GasDynamics",
    "GasState",
    "IonExchange",
    "ThermalRelaxation",
    "VolumeSource",
    "binary_diffusion",
]

#: The mass of an argon atom (kg).
ARGON_MASS = 39.948 * ATOMIC_MASS
#: The names of the conserved quantities of `GasDynamics.totals` and `budget`, in the
#: order of the rows of the conserved state.
QUANTITIES = ("gas", "metal", "momentum_x", "momentum_y", "momentum_z", "energy")
#: The halo cells of the patches.
HALO = 2

_KINDS = ("wall", "inflow", "outflow")
_ROW = {"gas": 0, "metal": 1}
_ENERGY = 5

Value = float | np.ndarray | Callable[..., Any]


def _diffusion_rules() -> dict:
    """The SymPy rule of `binary_diffusion` (for the tests)."""
    import sympy

    ma, mb, d, t, p = sympy.symbols(
        "mass_a mass_b diameter temperature pressure", positive=True
    )
    k = sympy.Float(BOLTZMANN)
    reduced = ma * mb / (ma + mb)
    rule = (
        3
        / (16 * (p / (k * t)) * sympy.pi * d**2)
        * sympy.sqrt(2 * sympy.pi * k * t / reduced)
    )
    ranges = {
        "mass_a": (6.6e-26, 8.0e-26),
        "mass_b": (4.0e-26, 3.3e-25),
        "diameter": (3.0e-10, 4.0e-10),
        "temperature": (300.0, 1000.0),
        "pressure": (0.1, 10.0),
    }
    return {"diffusion": Rule(rule, ranges=ranges, rtol=1e-12)}


@method(
    equations={
        "diffusion": r"D = \frac{3}{16\, n\, \pi d^2}\sqrt{\frac{2\pi k T}{\mu}}, \qquad n = \frac{p}{kT}, \qquad \mu = \frac{m_a m_b}{m_a + m_b}",
    },
    assumptions=(
        r"hard spheres, the first Chapman–Cowling approximation; $d$ the mean of the two diameters; good to tens of percent",
    ),
    references=(
        "Chapman and Cowling, The Mathematical Theory of Non-Uniform Gases (hard spheres, first approximation)",
    ),
    symbolic=_diffusion_rules,
)
def binary_diffusion(
    mass_a: float,
    mass_b: float,
    diameter: float,
    temperature: float | np.ndarray,
    pressure: float | np.ndarray,
) -> float | np.ndarray:
    """The binary diffusion coefficient of hard spheres (Chapman-Cowling, first approximation).

    ``D = 3 / (16 n pi d^2) sqrt(2 pi k T / mu)`` with the reduced mass ``mu`` and the
    collision diameter ``d`` (the mean of the two atoms' diameters); it scales as
    ``T^(3/2) / p``. For argon on argon it is the hard-sphere self-diffusion
    coefficient ``3 / (8 n d^2) sqrt(k T / pi m)``. A hard-sphere estimate: the
    diameters of real atoms are temperature dependent, so this is good to tens of percent.

    Args:
        mass_a: Mass of the first atom (kg).
        mass_b: Mass of the second atom (kg).
        diameter: The collision diameter in m.
        temperature: The gas temperature in K.
        pressure: The total pressure in Pa.

    Each also takes an astropy Quantity or a string such as ``"1 Pa"``; the
    temperature and pressure may be arrays.
    """
    mass_a = to_unit(mass_a, "kg", "mass_a")
    mass_b = to_unit(mass_b, "kg", "mass_b")
    diameter = to_unit(diameter, "m", "diameter")
    temperature = to_array(temperature, "K", "temperature")
    pressure = to_array(pressure, "Pa", "pressure")
    reduced = mass_a * mass_b / (mass_a + mass_b)
    density = pressure / (BOLTZMANN * temperature)
    return (
        3.0
        / (16.0 * density * np.pi * diameter**2)
        * np.sqrt(2.0 * np.pi * BOLTZMANN * temperature / reduced)
    )


@dataclass
class Boundary:
    """The condition on one face of the domain.

    Use the constructors: `wall`, `inflow`, `outflow`.
    The fields may be changed between steps (the flux of a wall follows the discharge
    current of the plasma model); fluxes are numbers, functions of the coordinates of
    the face centres or arrays of the shape of the base level's face.

    Attributes:
        kind: ``"wall"``, ``"inflow"`` or ``"outflow"``.
        temperature: Wall temperature in K (``None``: no heat exchange); for an inflow
            the temperature of the fill gas.
        accommodation: The accommodation coefficient ``alpha`` of the wall heat exchange.
        gas_return_flux: Argon atoms per m^2 and s the wall emits (the neutralized ions).
        gas_return_temperature: Their temperature in K (``None``: the wall temperature).
        metal_flux: Metal atoms per m^2 and s the wall emits (the sputtered atoms).
        metal_energy: Their mean energy in eV (an effusive flux of the temperature
            ``E / 2k``).
        metal_sticking: The probability that a metal atom that reaches the wall sticks.
        pressure: The pressure of the fill gas of an inflow in Pa.

    The physical settings take astropy Quantities or strings such as
    ``"300 K"`` or ``"1 Pa"`` too, converted when the boundary is made.
    """

    kind: str
    temperature: float | None = unit_field("K", None)
    accommodation: float = 1.0
    gas_return_flux: Value = unit_field("m^-2 / s", 0.0, array=True)
    gas_return_temperature: float | None = unit_field("K", None)
    metal_flux: Value = unit_field("m^-2 / s", 0.0, array=True)
    metal_energy: float = unit_field("eV", 5.0)
    metal_sticking: float = 0.0
    pressure: float | None = unit_field("Pa", None)

    def __post_init__(self) -> None:
        """Convert the units and validate the kind."""
        convert_units(self)
        if self.kind not in _KINDS:
            raise ValueError(f"the kind of a boundary is one of {_KINDS}")

    @classmethod
    def wall(
        cls,
        temperature: float | None = None,
        *,
        accommodation: float = 1.0,
        gas_return_flux: Value = 0.0,
        gas_return_temperature: float | None = None,
        metal_flux: Value = 0.0,
        metal_energy: float = 5.0,
        metal_sticking: float = 0.0,
    ) -> Boundary:
        """A reflecting wall, optionally at a temperature, emitting and absorbing atoms.

        The default ``metal_energy`` (5 eV) and ``accommodation`` (1) are PLACEHOLDERS.
        """
        return cls(
            "wall",
            temperature,
            accommodation,
            gas_return_flux,
            gas_return_temperature,
            metal_flux,
            metal_energy,
            metal_sticking,
        )

    @classmethod
    def inflow(cls, pressure: float, temperature: float) -> Boundary:
        """A reservoir of the fill gas (no metal) at a pressure and a temperature."""
        return cls("inflow", temperature, pressure=pressure)

    @classmethod
    def outflow(cls) -> Boundary:
        """Zero gradient: waves leave, nothing comes in."""
        return cls("outflow")


def _three(values: Sequence[Any], name: str) -> tuple[Any, ...]:
    """A velocity of two or three components as three (the third 0)."""
    values = tuple(values)
    if len(values) not in (2, 3):
        raise ValueError(f"{name} has two or three components")
    return values + (0.0,) * (3 - len(values))


@dataclass
class VolumeSource:
    """Atoms created in the volume, at a temperature and a velocity.

    Attributes:
        species: ``"gas"`` or ``"metal"``.
        rate: Atoms per m^3 and s (a volume input, see the module docstring).
        temperature: The temperature in K they are created at.
        velocity: Their velocity ``(u, v)`` or ``(u, v, w)`` in m/s.

    The physical settings take astropy Quantities or strings such as
    ``"300 K"`` too.
    """

    species: str
    rate: Value = field(metadata=unit_metadata("m^-3 / s", array=True))
    temperature: float = unit_field("K", 300.0)
    velocity: tuple[float, ...] = unit_field("m / s", (0.0, 0.0, 0.0))

    def __post_init__(self) -> None:
        """Convert the units."""
        convert_units(self)
        self.velocity = _three(self.velocity, "velocity")


@dataclass
class IonExchange:
    """Elastic and charge-exchange collisions of a neutral species with the plasma ions.

    Per volume the neutrals gain the momentum ``rho_s nu (u_i - u)`` and the energy
    ``u . S + rho_s nu |u_i - u|^2 / 2 + (3/2) n_s k nu (T_i - T)``: the work of the
    friction, half of its dissipation and the exchange of heat at the same rate (the
    equal-mass estimate; a PLACEHOLDER closure, to be replaced by the energy exchange
    rate of the actual collision).

    Attributes:
        species: ``"gas"`` or ``"metal"``.
        frequency: The collision frequency ``nu`` of a neutral with the ions, 1/s
            (``n_i sigma v``; a volume input).
        ion_velocity: The ions' mean velocity ``(u_i, v_i)`` or ``(u_i, v_i, w_i)``, m/s
            (volume inputs).
        ion_temperature: The ion temperature in K (a volume input).

    The physical settings take astropy Quantities or strings such as
    ``"0.1 eV"`` too.
    """

    species: str
    frequency: Value = field(metadata=unit_metadata("1 / s", array=True))
    ion_velocity: tuple[Value, ...] = (0.0, 0.0, 0.0)
    ion_temperature: Value = unit_field("K", 300.0, array=True)

    def __post_init__(self) -> None:
        """Convert the units."""
        convert_units(self)
        if isinstance(self.ion_velocity, str) or is_quantity(self.ion_velocity):
            self.ion_velocity = to_array(self.ion_velocity, "m / s", "ion_velocity")
        self.ion_velocity = _three(
            tuple(to_array(u, "m / s", "ion_velocity") for u in self.ion_velocity),
            "ion_velocity",
        )


@dataclass
class ThermalRelaxation:
    """Cooling of the gas by walls the model does not resolve.

    A 1D model has no side walls, yet at 1 Pa the atoms reach them in microseconds and
    leave their heat there: free-molecular exchange removes heat far faster than the
    continuum conduction across the region. The gas loses the energy per volume
    ``(3/2) n k nu (T - T_w)``. For a channel of half-width ``R`` and accommodation
    ``alpha`` the free-molecular wall exchange gives ``nu = 2 alpha v / (3 R)`` with the mean
    speed ``v`` of the atoms: of the order of 10^4 1/s for argon at 1 cm. A PLACEHOLDER
    closure, to be replaced by the geometry of the device.

    Attributes:
        frequency: The relaxation frequency ``nu`` in 1/s (a volume input).
        temperature: The temperature ``T_w`` of the walls in K.

    Both take astropy Quantities or strings such as ``"1e4 1/s"`` too.
    """

    frequency: Value = field(metadata=unit_metadata("1 / s", array=True))
    temperature: float = unit_field("K", 300.0)

    def __post_init__(self) -> None:
        """Convert the units."""
        convert_units(self)


@dataclass(frozen=True)
class GasState:
    """The gas on one level of the hierarchy: the primitive variables at one time.

    The arrays have the shape of the level (``(nx,)``, ``(nx, ny)`` or ``(nx, ny,
    nz)``), NaN where the level has no patch.

    Attributes:
        time: The time in s.
        coordinates: The cell centres along each axis, m.
        gas_density: Argon mass density, kg/m^3.
        metal_density: Metal mass density, kg/m^3.
        u: Velocity along ``x`` (axial), m/s.
        v: Velocity along ``y`` (azimuthal), m/s.
        w: Velocity along ``z``, m/s.
        pressure: Pressure, Pa.
        temperature: Temperature, K.
        gas_number: Argon number density, m^-3.
        metal_number: Metal number density, m^-3.
        level: The level of the hierarchy.
    """

    time: float
    coordinates: tuple[np.ndarray, ...]
    gas_density: np.ndarray
    metal_density: np.ndarray
    u: np.ndarray
    v: np.ndarray
    w: np.ndarray
    pressure: np.ndarray
    temperature: np.ndarray
    gas_number: np.ndarray
    metal_number: np.ndarray
    level: int = 0

    @property
    def x(self) -> np.ndarray:
        """Cell centres along ``x``, m."""
        return self.coordinates[0]

    @property
    def y(self) -> np.ndarray:
        """Cell centres along ``y``, m (2D and 3D)."""
        if len(self.coordinates) < 2:
            raise AttributeError("a 1D state has no y")
        return self.coordinates[1]

    @property
    def z(self) -> np.ndarray:
        """Cell centres along ``z``, m (3D)."""
        if len(self.coordinates) < 3:
            raise AttributeError("only a 3D state has z")
        return self.coordinates[2]

    def to_dataset(self) -> xr.Dataset:
        """The state as a labelled dataset over ``x`` (``y``, ``z``)."""
        ndim = len(self.coordinates)
        dims = ("x", "y", "z")[:ndim]
        names = ("axial position", "azimuthal position", "position along z")
        coords = {
            dim: variable(dim, values, name, "m")
            for dim, values, name in zip(dims, self.coordinates, names, strict=False)
        }
        data = {
            "gas_number": variable(
                dims, self.gas_number, "argon number density", "m^-3"
            ),
            "metal_number": variable(
                dims, self.metal_number, "metal number density", "m^-3"
            ),
            "u": variable(dims, self.u, "axial velocity", "m/s"),
            "v": variable(dims, self.v, "azimuthal velocity", "m/s"),
            "w": variable(dims, self.w, "velocity along z", "m/s"),
            "pressure": variable(dims, self.pressure, "pressure", "Pa"),
            "temperature": variable(dims, self.temperature, "temperature", "K"),
        }
        return xr.Dataset(data, coords, attrs={"time": self.time, "level": self.level})


# -- numerics ---------------------------------------------------------------------------


def _hllc(left: np.ndarray, right: np.ndarray, gamma: float) -> np.ndarray:
    """The HLLC flux in the first direction between two primitive states.

    The states and the flux are ordered ``(gas, metal, u, v, w, p)``, ``u`` along the
    face's normal: the flux is that of the mass of the gas, the mass of the metal, the
    normal momentum, the two tangential momenta and the energy.
    """
    rg_l, rm_l, u_l, v_l, w_l, p_l = left
    rg_r, rm_r, u_r, v_r, w_r, p_r = right
    rho_l, rho_r = rg_l + rm_l, rg_r + rm_r
    e_l = p_l / (gamma - 1.0) + 0.5 * rho_l * (u_l**2 + v_l**2 + w_l**2)
    e_r = p_r / (gamma - 1.0) + 0.5 * rho_r * (u_r**2 + v_r**2 + w_r**2)
    c_l, c_r = np.sqrt(gamma * p_l / rho_l), np.sqrt(gamma * p_r / rho_r)
    s_l = np.minimum(u_l - c_l, u_r - c_r)
    s_r = np.maximum(u_l + c_l, u_r + c_r)
    flux_l = np.array(
        [
            rg_l * u_l,
            rm_l * u_l,
            rho_l * u_l**2 + p_l,
            rho_l * u_l * v_l,
            rho_l * u_l * w_l,
            (e_l + p_l) * u_l,
        ]
    )
    flux_r = np.array(
        [
            rg_r * u_r,
            rm_r * u_r,
            rho_r * u_r**2 + p_r,
            rho_r * u_r * v_r,
            rho_r * u_r * w_r,
            (e_r + p_r) * u_r,
        ]
    )
    a_l, a_r = rho_l * (s_l - u_l), rho_r * (s_r - u_r)
    s_star = (p_r - p_l + a_l * u_l - a_r * u_r) / (a_l - a_r)

    def star(rg, rm, rho, u, v, w, p, e, s):
        factor = (s - u) / (s - s_star)
        energy = (
            rho * factor * (e / rho + (s_star - u) * (s_star + p / (rho * (s - u))))
        )
        return np.array(
            [
                rg * factor,
                rm * factor,
                rho * factor * s_star,
                rho * factor * v,
                rho * factor * w,
                energy,
            ]
        )

    cons_l = np.array([rg_l, rm_l, rho_l * u_l, rho_l * v_l, rho_l * w_l, e_l])
    cons_r = np.array([rg_r, rm_r, rho_r * u_r, rho_r * v_r, rho_r * w_r, e_r])
    star_l = flux_l + s_l * (
        star(rg_l, rm_l, rho_l, u_l, v_l, w_l, p_l, e_l, s_l) - cons_l
    )
    star_r = flux_r + s_r * (
        star(rg_r, rm_r, rho_r, u_r, v_r, w_r, p_r, e_r, s_r) - cons_r
    )
    return np.where(
        s_l >= 0.0,
        flux_l,
        np.where(s_star >= 0.0, star_l, np.where(s_r > 0.0, star_r, flux_r)),
    )


def _rows(axis: int) -> list[int]:
    """The rows of a state with the momentum along ``axis`` first: normal, tangential."""
    others = [a for a in range(3) if a != axis]
    return [0, 1, 2 + axis, 2 + others[0], 2 + others[1], _ENERGY]


def _plane(ndim: int, axis: int, index: int) -> tuple[Any, ...]:
    """The index of the plane ``index`` along ``axis`` of an array of ``ndim`` axes."""
    at: list[Any] = [slice(None)] * ndim
    at[axis] = index
    return tuple(at)


def _wave_problem() -> ConvergenceProblem:
    """A smooth density wave advected half round a periodic box, unlimited MUSCL."""

    def error(h: float) -> float:
        model = GasDynamics.uniform(
            1.0,
            round(1.0 / h),
            periodic=(True,),
            gas_mass=1.0,
            metal_mass=1.0,
            limiter="none",
        )
        model.set_state(lambda x: 1.0 + 0.2 * np.sin(2.0 * np.pi * x), u=1.0)
        state = model.run(0.5)
        exact = 1.0 + 0.2 * np.sin(2.0 * np.pi * (state.x - 0.5))
        return float(np.mean(np.abs(state.gas_density - exact)))

    return ConvergenceProblem(error, steps=[1 / 16, 1 / 32, 1 / 64])


@method(
    equations={
        "species": r"\partial_t\rho_{g,m} + \nabla\cdot(\rho_{g,m}\mathbf u) = \mp\nabla\cdot\mathbf J_m + S_{g,m}, \qquad \mathbf J_m = -\rho D\nabla Y, \qquad Y = \frac{\rho_m}{\rho}",
        "momentum": r"\partial_t(\rho\mathbf u) + \nabla\cdot(\rho\mathbf u\mathbf u + p) = \mathbf S_u",
        "energy": r"\partial_t E + \nabla\cdot\big((E + p)\mathbf u\big) = -\nabla\cdot\big(\mathbf J_m(h_m - h_g)\big) + \nabla\cdot(\kappa\nabla T) + S_E, \qquad h_s = \frac{\gamma k T}{(\gamma - 1) m_s}",
        "state": r"p = n k T, \qquad n = \frac{\rho_g}{m_g} + \frac{\rho_m}{m_m}, \qquad E = \frac{p}{\gamma - 1} + \tfrac12\rho|\mathbf u|^2, \qquad \gamma = \tfrac53",
        "wall": r"\text{emitted at } T_s:\ \Phi m,\ \ \Phi m\sqrt{\frac{\pi k T_s}{2m}},\ \ 2kT_s\Phi; \qquad \text{sticking } s\,\frac{n_m\bar v}{4}; \qquad \text{heat } \alpha\,\frac{n\bar v}{4}\, 2k(T - T_w)",
        "ion_exchange": r"\mathbf S_u = \rho_s\nu(\mathbf u_i - \mathbf u), \qquad S_E = \mathbf u\cdot\mathbf S_u + \tfrac12\rho_s\nu|\mathbf u_i - \mathbf u|^2 + \tfrac32 n_s k\nu(T_i - T)",
        "implicit": r"\frac{\rho}{\Delta t} Y^{n+1} - \nabla\cdot(\rho D\nabla Y^{n+1}) = \frac{\rho_m^n}{\Delta t}, \qquad \frac{c_v}{\Delta t} T^{n+1} - \nabla\cdot(\kappa\nabla T^{n+1}) = \frac{c_v T^n}{\Delta t}",
    },
    order=2,
    assumptions=(
        r"argon and sputtered metal as one compressible gas with one velocity and temperature, on a 1D, 2D or 3D patchwork hierarchy; no viscosity",
        r"MUSCL on the primitives (van Leer by default; minmod, MC, none), HLLC with the species as passive fractions, SSP-RK3 at CFL 0.4, one step for all levels, refluxing with the stage weights $\Delta t/6, \Delta t/6, 2\Delta t/3$",
        r"diffusion and conduction after each step by backward Euler on the leaf cells, unsplit (`patchwork.CellOperator`, conservative coarse–fine faces); sputtered atoms at $T_s = E_m/2k$",
        r"the continuum limit at Knudsen numbers 0.1–1; the order is that of a smooth wave with the unlimited reconstruction",
    ),
    references=(
        "Hecimovic and von Keudell, J. Phys. D 51, 453001 (2018)",
        "Toro, Riemann Solvers and Numerical Methods for Fluid Dynamics (HLLC; not cited by the code)",
        "[Berger and Colella, J. Comput. Phys. 82, 64 (1989)](https://doi.org/10.1016/0021-9991(89)90035-1)",
    ),
    components=(binary_diffusion,),
    problem=_wave_problem,
)
class GasDynamics:
    """Two-species compressible gas on a patchwork hierarchy; see the module docstring.

    Args:
        hierarchy: The 1D, 2D or 3D Cartesian hierarchy the fields live on (uniform
            axes, a domain that fills its rectangle). Its periodic axes are periodic;
            `uniform` builds the common uniform one.
        gas_mass: The mass of an atom of the gas in kg (argon).
        metal_mass: The mass of a metal atom in kg (titanium by default).
        gamma: The adiabatic index (5/3: monatomic).
        diffusion: The binary diffusion coefficient ``D`` in m^2/s: a number or a function
            of the temperature (K) and the pressure (Pa) arrays (see
            `binary_diffusion`). ``None``: no diffusion.
        thermal_conductivity: ``kappa`` in W/(m K) (number or function of ``T``); 0: none.
        boundaries: The conditions on the faces of the domain that are not periodic,
            by face name (``"x_lower"``, ...); the faces not given are walls, but
            ``x_upper``, an outflow.
        limiter: ``"minmod"``, ``"vanleer"`` (default), ``"mc"`` or ``"none"``
            (central slopes: second order on smooth flow, not monotone).
        cfl: The Courant number of the hyperbolic step.
        source_cfl: The largest share of the content of a cell that a wall emission, a
            source or a sink may add or remove in one step.
        prefix: The prefix of the names of the fields the model allocates on the
            hierarchy (``prefix + "gas"``, ...).

    The masses, and a diffusion coefficient or conductivity that is a number, take
    astropy Quantities or strings such as ``"47.867 u"`` or ``"1 cm2/s"`` too.
    """

    # -- the mesh ---------------------------------------------------------------------

    def _mesh(self) -> None:
        """The leaf cells of the hierarchy and which cells of each patch are leaves."""
        from patchwork import CompositeCells

        hierarchy = self.hierarchy
        self.cells: CompositeCells = CompositeCells(hierarchy)
        self._inflows: dict[tuple, list] = {}
        self._leaf: dict[int, np.ndarray] = {}
        for number, patch in enumerate(hierarchy.patches):
            mine = self.cells.patch == number
            leaf = np.zeros(patch.shape, dtype=bool)
            origin = np.array([lo for lo, _ in patch.box])
            leaf[tuple((self.cells.index[mine] - origin).T)] = True
            self._leaf[id(patch)] = leaf
        #: The faces between two leaf cells along each axis: the cells below and above
        #: and the area over the distance of the centres.
        self._faces = []
        for axis in range(self.ndim):
            faces = self.cells.faces(axis)
            low, high = faces["low"], faces["high"]
            area = self.cells.face_metric(
                axis, faces["plane"], faces["start"], faces["count"]
            )[0]
            distance = 0.5 * (
                self.cells.sizes[low, axis] + self.cells.sizes[high, axis]
            )
            self._faces.append((low, high, area / distance))

    def __init__(
        self,
        hierarchy: AMRHierarchy,
        *,
        gas_mass: float = ARGON_MASS,
        metal_mass: float = 47.867 * ATOMIC_MASS,
        gamma: float = 5.0 / 3.0,
        diffusion: float | Callable[[np.ndarray, np.ndarray], np.ndarray] | None = None,
        thermal_conductivity: float | Callable[[np.ndarray], np.ndarray] = 0.0,
        boundaries: Mapping[str, Boundary] | None = None,
        limiter: str = "vanleer",
        cfl: float = 0.4,
        source_cfl: float = 0.2,
        prefix: str = "gas_",
    ) -> None:
        """Allocate the fields on ``hierarchy``; the gas is empty until `set_state`."""
        from patchwork import FluxRegister
        from patchwork.spaces.boundaries import faces_of

        gas_mass = to_unit(gas_mass, "kg", "gas_mass")
        metal_mass = to_unit(metal_mass, "kg", "metal_mass")
        if not callable(diffusion):
            diffusion = to_unit(diffusion, "m^2 / s", "diffusion")
        if not callable(thermal_conductivity):
            thermal_conductivity = to_unit(
                thermal_conductivity, "W / (m K)", "thermal_conductivity"
            )
        if hierarchy.cylindrical or hierarchy.graded:
            raise NotImplementedError(
                "GasDynamics is Cartesian on uniform levels: no r–z, no graded axes"
            )
        if sum(int(np.prod(p.shape)) for p in hierarchy.patches_at_level(0)) != np.prod(
            hierarchy.base_shape
        ):
            raise NotImplementedError("the domain must fill its rectangle")
        if limiter not in LIMITERS:
            raise ValueError(f"limiter is one of {sorted(LIMITERS)}")
        if not 0.0 < cfl < 1.0 or gamma <= 1.0:
            raise ValueError("0 < cfl < 1 and gamma > 1")
        self.hierarchy = hierarchy
        self.ndim = hierarchy.ndim
        self.periodic = tuple(hierarchy.periodic)
        self.masses = {"gas": gas_mass, "metal": metal_mass}
        self.gamma = gamma
        self.diffusion = diffusion
        self.thermal_conductivity = thermal_conductivity
        self.limiter = limiter
        self.cfl = cfl
        self.source_cfl = source_cfl
        #: The faces of the domain that take a boundary: ``(axis, side)`` by name.
        self.faces = {
            face: where
            for face, where in faces_of(self.ndim).items()
            if not self.periodic[where[0]]
        }
        self.boundaries: dict[str, Boundary] = {
            face: Boundary.outflow() if face == "x_upper" else Boundary.wall()
            for face in self.faces
        }
        unknown = set(boundaries or {}) - set(self.faces)
        if unknown:
            raise ValueError(
                f"unknown or periodic faces {sorted(unknown)}; the faces that take a "
                f"boundary are {sorted(self.faces)}"
            )
        self.boundaries.update(boundaries or {})
        self.names = {name: prefix + name for name in QUANTITIES}
        for name in self.names.values():
            hierarchy.allocate_field(name, halo=HALO, split=None, conservative=True)
        self.register = FluxRegister(hierarchy)
        self.sources: list[VolumeSource] = []
        self.sinks: dict[str, Value] = {}
        self.sink_frequencies: dict[str, Value] = {}
        self.exchange: list[IonExchange] = []
        self.relaxation: list[ThermalRelaxation] = []
        self.time = 0.0
        self.steps = 0
        #: The conserved quantities that boundaries and sources have brought in (the
        #: same units as `totals`).
        self.budget = dict.fromkeys(QUANTITIES, 0.0)
        self._inputs: dict[tuple, Any] = {}
        self._conduction: tuple[tuple, Any] | None = None
        self._mesh()
        self._ready = False

    @classmethod
    def uniform(
        cls,
        length: float,
        cells: int,
        *,
        width: float = 1.0,
        cells_y: int | None = None,
        depth: float = 1.0,
        cells_z: int | None = None,
        periodic: Sequence[bool] | None = None,
        **options: Any,
    ) -> GasDynamics:
        """A gas on a uniform grid, ``x`` from 0 (the target) to ``length``.

        One dimension with ``cells`` cells along ``x``; two with ``cells_y`` cells over
        ``width`` along ``y``; three with also ``cells_z`` over ``depth`` along ``z``.
        ``periodic`` flags the axes (default: ``y`` and ``z`` periodic, ``x`` not); the
        ``options`` are those of `GasDynamics`. The lengths take astropy Quantities or
        strings such as ``"5 cm"`` too.
        """
        from patchwork import AMRHierarchy

        length = to_unit(length, "m", "length")
        width = to_unit(width, "m", "width")
        depth = to_unit(depth, "m", "depth")
        if cells_z is not None and cells_y is None:
            raise ValueError("a 3D grid needs cells_y too")
        shape = (cells,) + tuple(n for n in (cells_y, cells_z) if n is not None)
        extents = (length, width, depth)[: len(shape)]
        if min(extents) <= 0.0 or cells < 2 or min(shape) < 1:
            raise ValueError("a positive domain, at least 2 cells along x")
        if periodic is None:
            periodic = (False, True, True)[: len(shape)]
        hierarchy = AMRHierarchy(
            shape, tuple((0.0, e) for e in extents), periodic=periodic
        )
        return cls(hierarchy, **options)

    def _owns(self, patch: Patch) -> bool:
        """Whether this rank counts the patch in sums (its fields are replicated)."""
        return patch.comm.Get_rank() == 0

    def _sum(self, value: np.ndarray) -> np.ndarray:
        """A sum over the ranks."""
        from maybempi import MPI

        return np.asarray(self.hierarchy.comm.allreduce(value, op=MPI.SUM))

    def _refined(
        self, array: np.ndarray, patch: Patch, axes: Sequence[int], what: str
    ) -> np.ndarray:
        """An array on the base level's cells (along ``axes``) on a patch's cells."""
        base = tuple(self.hierarchy.base_shape[a] for a in axes)
        if array.shape != base:
            raise ValueError(
                f"{what} given as an array has the base level's shape {base}, "
                f"got {array.shape}"
            )
        scale = self.hierarchy.refinement_ratio**patch.level
        index = [np.arange(*patch.box[a]) // scale for a in axes]
        return array[np.ix_(*index)]

    # -- inputs -----------------------------------------------------------------------

    def _cell_input(self, patch: Patch, key: Any, value: Value) -> np.ndarray:
        """A volume input on the cells of a patch (a 0-d array for a number).

        Evaluated once per step and patch.
        """
        cached = self._inputs.get((id(patch), key))
        if cached is not None:
            return cached
        if callable(value):
            centres = patch.local_cell_centers(self.hierarchy, self.names["gas"])
            result = np.broadcast_to(
                np.asarray(value(*centres), dtype=float), patch.shape
            )
        else:
            result = np.asarray(value, dtype=float)
            if result.ndim:
                result = self._refined(
                    result, patch, range(self.ndim), "a volume input"
                )
        self._inputs[id(patch), key] = result
        return result

    def _face_input(
        self, patch: Patch, key: Any, value: Value, axis: int, side: int
    ) -> np.ndarray:
        """A flux of a wall on the patch's faces on the domain face ``(axis, side)``.

        Of the shape of the patch along the other axes (a 0-d array for a number).
        """
        cached = self._inputs.get((id(patch), key))
        if cached is not None:
            return cached
        others = [a for a in range(self.ndim) if a != axis]
        if callable(value):
            hierarchy = self.hierarchy
            nodes = hierarchy.node_positions(patch.level, axis)
            position = nodes[patch.box[axis][side]]
            axes = []
            for a in range(self.ndim):
                if a == axis:
                    axes.append(np.array([position]))
                    continue
                edges = hierarchy.node_positions(patch.level, a)[
                    patch.box[a][0] : patch.box[a][1] + 1
                ]
                axes.append(0.5 * (edges[:-1] + edges[1:]))
            points = np.meshgrid(*axes, indexing="ij")
            shape = tuple(patch.shape[a] for a in others)
            result = np.broadcast_to(
                np.asarray(value(*points), dtype=float).reshape(shape), shape
            )
        else:
            result = np.asarray(value, dtype=float)
            if result.ndim:
                result = self._refined(result, patch, others, "a wall flux")
        self._inputs[id(patch), key] = result
        return result

    # -- state ------------------------------------------------------------------------

    def set_state(
        self,
        gas_density: Value,
        metal_density: Value = 0.0,
        u: Value = 0.0,
        v: Value = 0.0,
        w: Value = 0.0,
        pressure: Value = 1.0,
        *,
        time: float = 0.0,
    ) -> None:
        """Set the gas: mass densities (kg/m^3), velocities (m/s) and the pressure (Pa).

        Each is a number, a function of the cell-centre coordinates or an array of the
        base level's shape (finer patches take it piecewise constant), or an astropy
        Quantity or a string such as ``"1 Pa"``; ``time`` is in s.
        """
        values = {
            "gas": to_array(gas_density, "kg / m^3", "gas_density"),
            "metal": to_array(metal_density, "kg / m^3", "metal_density"),
            "u": to_array(u, "m / s", "u"),
            "v": to_array(v, "m / s", "v"),
            "w": to_array(w, "m / s", "w"),
            "p": to_array(pressure, "Pa", "pressure"),
        }
        time = to_unit(time, "s", "time")
        hierarchy = self.hierarchy
        self._inputs.clear()
        for patch in hierarchy.local_patches:
            rg, rm, uu, vv, ww, pp = (
                np.broadcast_to(
                    self._cell_input(patch, ("state", k), value), patch.shape
                )
                for k, value in values.items()
            )
            if np.any(rg < 0.0) or np.any(rm < 0.0) or np.any(pp <= 0.0):
                raise ValueError("densities >= 0 and the pressure > 0")
            rho = rg + rm
            conserved = (
                rg,
                rm,
                rho * uu,
                rho * vv,
                rho * ww,
                pp / (self.gamma - 1.0) + 0.5 * rho * (uu**2 + vv**2 + ww**2),
            )
            for name, value in zip(self.names.values(), conserved, strict=True):
                patch.field(name).local[...] = value
        self._inputs.clear()
        for name in self.names.values():
            hierarchy.restrict(name)
        self.time = time
        self._ready = True

    def set_uniform(
        self, pressure: float, temperature: float, metal_fraction: float = 0.0
    ) -> None:
        """A gas at rest of one pressure (Pa), temperature (K) and metal mass fraction.

        The pressure and temperature take Quantities or strings such as
        ``"300 K"`` too.
        """
        pressure = to_unit(pressure, "Pa", "pressure")
        temperature = to_unit(temperature, "K", "temperature")
        m_g, m_m = self.masses["gas"], self.masses["metal"]
        mean_inverse_mass = (1.0 - metal_fraction) / m_g + metal_fraction / m_m
        rho = pressure / (BOLTZMANN * temperature * mean_inverse_mass)
        self.set_state(
            (1.0 - metal_fraction) * rho, metal_fraction * rho, pressure=pressure
        )

    def _primitive(self, cons: np.ndarray) -> np.ndarray:
        """``(gas, metal, u, v, w, p)`` of the conserved rows."""
        rho = cons[0] + cons[1]
        u, v, w = cons[2] / rho, cons[3] / rho, cons[4] / rho
        p = (self.gamma - 1.0) * (cons[5] - 0.5 * rho * (u**2 + v**2 + w**2))
        return np.array([cons[0], cons[1], u, v, w, p])

    def _number(self, rg: np.ndarray, rm: np.ndarray) -> np.ndarray:
        return rg / self.masses["gas"] + rm / self.masses["metal"]

    def _check_ready(self) -> None:
        if not self._ready:
            raise RuntimeError("set the state first (set_state or set_uniform)")

    def _conserved(self, patch: Patch, halos: bool = False) -> np.ndarray:
        """The conserved rows of a patch, with or without the halos (a copy)."""
        return np.array(
            [
                patch.field(name).local_with_halos if halos else patch.field(name).local
                for name in self.names.values()
            ]
        )

    def state(self, level: int = 0) -> GasState:
        """The gas on ``level`` as a `GasState` (collective).

        The base level holds the mean of the finer cells where it is refined.
        """
        self._check_ready()
        hierarchy = self.hierarchy
        shape = hierarchy.level_shape(level)
        cons = np.full((len(QUANTITIES), *shape), np.nan)
        for patch in hierarchy.patches_at_level(level):
            index = tuple(slice(lo, hi) for lo, hi in patch.box)
            for k, name in enumerate(self.names.values()):
                cons[(k, *index)] = hierarchy.gather(patch, name)
        prim = self._primitive(cons)
        spacing = hierarchy.spacing(level)
        coordinates = tuple(
            hierarchy.lower_bound[a] + (np.arange(shape[a]) + 0.5) * spacing[a]
            for a in range(self.ndim)
        )
        return GasState(
            time=self.time,
            coordinates=coordinates,
            gas_density=prim[0],
            metal_density=prim[1],
            u=prim[2],
            v=prim[3],
            w=prim[4],
            pressure=prim[5],
            temperature=prim[5] / (BOLTZMANN * self._number(prim[0], prim[1])),
            gas_number=prim[0] / self.masses["gas"],
            metal_number=prim[1] / self.masses["metal"],
            level=level,
        )

    def dataset(self, level: int = 0) -> xr.Dataset:
        """The gas on ``level`` as a labelled dataset (`GasState.to_dataset`; collective)."""
        return self.state(level).to_dataset()

    def totals(self) -> dict[str, float]:
        """The integrals of the conserved quantities over the domain, from the leaf cells.

        Per unit area normal to ``x`` in 1D, per unit length along ``z`` in 2D.
        """
        self._check_ready()
        return {name: self.hierarchy.integral(self.names[name]) for name in QUANTITIES}

    # -- the right-hand side ------------------------------------------------------------

    def _reservoir(self, boundary: Boundary) -> tuple[float, float]:
        """The density and pressure of an inflow's reservoir."""
        assert boundary.temperature is not None and boundary.pressure is not None
        density = (
            boundary.pressure * self.masses["gas"] / (BOLTZMANN * boundary.temperature)
        )
        return density, boundary.pressure

    @profile("carafe.GasDynamics.halos", tags=_PROFILE_TAGS)
    def _fill_halos(self) -> None:
        """Halos from the hierarchy, then the boundaries at the faces of the domain.

        Axis by axis over the whole haloed extent of the others, so the corners are
        filled too.
        """
        hierarchy = self.hierarchy
        h = HALO
        for name in self.names.values():
            hierarchy.exchange_halos(name)
        for patch in hierarchy.local_patches:
            shape = hierarchy.level_shape(patch.level)
            arrays = [
                np.asarray(patch.field(name).local_with_halos)
                for name in self.names.values()
            ]
            for face, (axis, side) in self.faces.items():
                if patch.box[axis][side] != (0, shape[axis])[side]:
                    continue
                boundary = self.boundaries[face]
                ndim = self.ndim
                halo = (h - 1, h - 2) if side == 0 else (-h, -h + 1)
                near = _plane(ndim, axis, h if side == 0 else -h - 1)
                mirror = (h, h + 1) if side == 0 else (-h - 1, -h - 2)
                if boundary.kind == "wall":
                    for k, field in enumerate(arrays):
                        sign = -1.0 if k == 2 + axis else 1.0
                        for ghost, image in zip(halo, mirror, strict=True):
                            field[_plane(ndim, axis, ghost)] = (
                                sign * field[_plane(ndim, axis, image)]
                            )
                elif boundary.kind == "outflow":
                    for field in arrays:
                        for ghost in halo:
                            field[_plane(ndim, axis, ghost)] = field[near]
                else:
                    density, pressure = self._reservoir(boundary)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        speed = arrays[2 + axis][near] / (
                            arrays[0][near] + arrays[1][near]
                        )
                    for ghost in halo:
                        at = _plane(ndim, axis, ghost)
                        for field in arrays:
                            field[at] = 0.0
                        arrays[0][at] = density
                        arrays[2 + axis][at] = density * speed
                        arrays[_ENERGY][at] = (
                            pressure / (self.gamma - 1.0) + 0.5 * density * speed**2
                        )

    def _emissions(
        self, face: str, boundary: Boundary, patch: Patch
    ) -> list[tuple[str, np.ndarray, float]]:
        """The species a wall emits: ``(species, flux on the patch's faces, temperature in K)``."""
        out = []
        axis, side = self.faces[face]
        for species, flux, temperature in (
            (
                "gas",
                boundary.gas_return_flux,
                boundary.gas_return_temperature
                if boundary.gas_return_temperature is not None
                else boundary.temperature,
            ),
            (
                "metal",
                boundary.metal_flux,
                boundary.metal_energy * ELEMENTARY_CHARGE / (2.0 * BOLTZMANN),
            ),
        ):
            rate = self._face_input(patch, (face, species), flux, axis, side)
            if not np.any(rate):
                continue
            if temperature is None:
                raise ValueError("a wall that returns gas needs a temperature")
            out.append((species, rate, float(temperature)))
        return out

    def _wall_flux(
        self, face: str, boundary: Boundary, patch: Patch, cell: np.ndarray
    ) -> np.ndarray:
        """What the sources, the sticking and the heat exchange of a wall add to its face flux.

        ``cell`` are the primitive rows of the cells next to the face; the result is in
        the convention of a flux along the axis.
        """
        axis, side = self.faces[face]
        inward = 1.0 if side == 0 else -1.0
        added = np.zeros_like(cell)
        k = BOLTZMANN
        wall_t = boundary.temperature
        for species, rate, temperature in self._emissions(face, boundary, patch):
            mass = self.masses[species]
            sigma = np.sqrt(k * temperature / mass)
            added[_ROW[species]] += inward * rate * mass
            added[2 + axis] += rate * mass * sigma * np.sqrt(0.5 * np.pi)
            added[_ENERGY] += inward * rate * 2.0 * k * temperature
        temperature_cell = cell[_ENERGY] / (k * self._number(cell[0], cell[1]))
        if boundary.metal_sticking:
            mass = self.masses["metal"]
            thermal = np.sqrt(8.0 * k * temperature_cell / (np.pi * mass))
            lost = boundary.metal_sticking * cell[1] / mass * thermal / 4.0
            added[1] -= inward * lost * mass
            added[_ENERGY] -= inward * lost * 2.0 * k * temperature_cell
        if wall_t is not None and boundary.accommodation:
            heat = np.zeros(cell.shape[1:])
            for species, row in _ROW.items():
                mass = self.masses[species]
                thermal = np.sqrt(8.0 * k * temperature_cell / (np.pi * mass))
                heat += cell[row] / mass * thermal / 4.0
            added[_ENERGY] -= (
                inward
                * boundary.accommodation
                * heat
                * 2.0
                * k
                * (temperature_cell - wall_t)
            )
        return added

    def _volume_terms(self, patch: Patch, prim: np.ndarray) -> np.ndarray | None:
        """The sources, the sinks and the exchange with the ions, per m^3 and s.

        ``None`` when there are none.
        """
        if not (
            self.sources
            or self.sinks
            or self.sink_frequencies
            or self.exchange
            or self.relaxation
        ):
            return None
        rate = np.zeros_like(prim)
        k = BOLTZMANN
        number = self._number(prim[0], prim[1])
        temperature = prim[_ENERGY] / (k * number)
        speed2 = prim[2] ** 2 + prim[3] ** 2 + prim[4] ** 2
        for n, source in enumerate(self.sources):
            mass = self.masses[source.species]
            created = self._cell_input(patch, ("source", n), source.rate)
            rate[_ROW[source.species]] += created * mass
            for a in range(3):
                rate[2 + a] += created * mass * source.velocity[a]
            rate[_ENERGY] += (
                created
                * mass
                * (
                    0.5 * sum(c**2 for c in source.velocity)
                    + 1.5 * k * source.temperature / mass
                )
            )
        for species, row in _ROW.items():
            mass = self.masses[species]
            lost = np.zeros(prim.shape[1:])
            if species in self.sinks:
                lost = lost + self._cell_input(
                    patch, ("sink", species), self.sinks[species]
                )
            if species in self.sink_frequencies:
                frequency = self._cell_input(
                    patch, ("frequency", species), self.sink_frequencies[species]
                )
                lost = lost + frequency * prim[row] / mass
            if not np.any(lost):
                continue
            rate[row] -= lost * mass
            for a in range(3):
                rate[2 + a] -= lost * mass * prim[2 + a]
            rate[_ENERGY] -= lost * (0.5 * mass * speed2 + 1.5 * k * temperature)
        for n, exchange in enumerate(self.exchange):
            row = _ROW[exchange.species]
            mass = self.masses[exchange.species]
            nu = self._cell_input(patch, ("exchange", n), exchange.frequency)
            difference = [
                self._cell_input(
                    patch, ("ion_velocity", n, a), exchange.ion_velocity[a]
                )
                - prim[2 + a]
                for a in range(3)
            ]
            density = prim[row]
            work = np.zeros(prim.shape[1:])
            for a in range(3):
                momentum = density * nu * difference[a]
                rate[2 + a] += momentum
                work = work + prim[2 + a] * momentum
            ion_temperature = self._cell_input(
                patch, ("ion_temperature", n), exchange.ion_temperature
            )
            rate[_ENERGY] += (
                work
                + 0.5 * density * nu * sum(d**2 for d in difference)
                + 1.5 * density / mass * k * nu * (ion_temperature - temperature)
            )
        for n, cooling in enumerate(self.relaxation):
            nu = self._cell_input(patch, ("relaxation", n), cooling.frequency)
            rate[_ENERGY] -= 1.5 * number * k * nu * (temperature - cooling.temperature)
        return rate

    def _patch_fluxes(self, patch: Patch) -> tuple[list[np.ndarray], np.ndarray]:
        """The face fluxes of a patch's block along each axis, and its primitive rows.

        The fluxes are ``(6, nx + 1, ...)`` for ``x`` and so on, the rows of
        `QUANTITIES`, with the walls' contributions on the domain's faces.
        """
        h = HALO
        ndim = self.ndim
        cons = self._conserved(patch, halos=True)
        inner = (slice(None), *(slice(h, -h),) * ndim)
        with np.errstate(divide="ignore", invalid="ignore"):
            prim = self._primitive(cons)
        own = prim[inner]
        if (
            not np.all(np.isfinite(own))
            or np.any(own[_ENERGY] <= 0.0)
            or np.any(cons[(slice(0, 2), *inner[1:])] < -1.0e-12 * cons[:2].max())
        ):
            raise FloatingPointError("negative pressure or density: reduce the step")
        limit = LIMITERS[self.limiter]
        fluxes = []
        shape = self.hierarchy.level_shape(patch.level)
        for axis in range(ndim):
            index = [slice(h, -h)] * ndim
            index[axis] = slice(None)
            rows = _rows(axis)
            lines = np.moveaxis(prim[(rows, *index)], 1 + axis, 1)
            slope = limit(lines[:, 1:-1] - lines[:, :-2], lines[:, 2:] - lines[:, 1:-1])
            cells = lines[:, 1:-1]
            left = cells[:, :-1] + 0.5 * slope[:, :-1]
            right = cells[:, 1:] - 0.5 * slope[:, 1:]
            flux = np.empty_like(left)
            flux[rows] = _hllc(left, right, self.gamma)
            flux = np.moveaxis(flux, 1, 1 + axis)
            for side in (0, 1):
                face = ("x", "y", "z")[axis] + ("_lower", "_upper")[side]
                if face not in self.faces or self.boundaries[face].kind != "wall":
                    continue
                if patch.box[axis][side] != (0, shape[axis])[side]:
                    continue
                at = (slice(None), *_plane(ndim, axis, 0 if side == 0 else -1))
                flux[at] += self._wall_flux(face, self.boundaries[face], patch, own[at])
            fluxes.append(flux)
        return fluxes, own

    def _boundary_input(self, patch: Patch, fluxes: list[np.ndarray]) -> np.ndarray:
        """The rates at which the domain's faces of a patch's leaf cells bring each row in."""
        total = np.zeros(len(QUANTITIES))
        shape = self.hierarchy.level_shape(patch.level)
        spacing = self.hierarchy.spacing(patch.level)
        leaf = self._leaf[id(patch)]
        for axis, side in self.faces.values():
            if patch.box[axis][side] != (0, shape[axis])[side]:
                continue
            area = float(np.prod([spacing[a] for a in range(self.ndim) if a != axis]))
            at = 0 if side == 0 else -1
            mask = np.take(leaf, at, axis=axis)
            through = np.take(fluxes[axis], at, axis=1 + axis)[:, mask]
            total += (1.0 if side == 0 else -1.0) * through.sum(axis=1) * area
        return total

    def _stage(self, dt: float, scale: float) -> np.ndarray:
        """One forward-Euler stage of every patch, recorded with ``scale``.

        Returns this rank's rate at which the boundaries and the sources bring each
        conserved quantity in.
        """
        hierarchy = self.hierarchy
        self._fill_halos()
        results = {}
        income = np.zeros(len(QUANTITIES))
        for patch in hierarchy.local_patches:
            fluxes, prim = self._patch_fluxes(patch)
            volume = self._volume_terms(patch, prim)
            results[id(patch)] = (fluxes, volume)
            if self._owns(patch):
                income += self._boundary_input(patch, fluxes)
                if volume is not None:
                    cell = float(np.prod(hierarchy.spacing(patch.level)))
                    income += volume[:, self._leaf[id(patch)]].sum(axis=1) * cell
        refined = self.register.num_faces > 0
        if refined:  # record the coarse–fine fluxes for the reflux
            for k, name in enumerate(self.names.values()):
                self.register.update(
                    name,
                    lambda patch, k=k: tuple(f[k] for f in results[id(patch)][0]),
                    dt,
                    scale=scale,
                )
        for patch in hierarchy.local_patches:
            fluxes, volume = results[id(patch)]
            if volume is None:
                change = np.zeros((len(QUANTITIES), *patch.shape))
            else:
                change = dt * volume
            if (
                not refined
            ):  # no coarse–fine faces: the divergence here, all rows at once
                spacing = hierarchy.spacing(patch.level)
                for axis, flux in enumerate(fluxes):
                    change -= dt / spacing[axis] * np.diff(flux, axis=1 + axis)
            elif volume is None:
                continue
            for k, name in enumerate(self.names.values()):
                patch.field(name).local[...] += change[k]
        return income

    def _source_step(self, patch: Patch, cons: np.ndarray) -> float:
        """The step in which no source adds or removes more than ``source_cfl`` of a cell.

        Strong sources (the sputter wind is of the order of a hundred times the thermal
        flux of the gas) otherwise fill an empty cell in one step.
        """
        density = cons[0] + cons[1]
        limit = np.inf
        fraction = self.source_cfl
        shape = self.hierarchy.level_shape(patch.level)
        spacing = self.hierarchy.spacing(patch.level)
        for face, (axis, side) in self.faces.items():
            boundary = self.boundaries[face]
            if (
                boundary.kind != "wall"
                or patch.box[axis][side] != (0, shape[axis])[side]
            ):
                continue
            others = tuple(patch.shape[a] for a in range(self.ndim) if a != axis)
            mass_in = np.zeros(others)
            energy_in = np.zeros(others)
            for species, rate, temperature in self._emissions(face, boundary, patch):
                mass_in = mass_in + rate * self.masses[species]
                energy_in = energy_in + rate * 2.0 * BOLTZMANN * temperature
            active = mass_in > 0.0
            if active.any():
                at = 0 if side == 0 else -1
                near = np.take(density, at, axis=axis)
                energy = np.take(cons[_ENERGY], at, axis=axis)
                limit = min(
                    limit,
                    fraction
                    * float(np.min(near[active] * spacing[axis] / mass_in[active])),
                    fraction
                    * float(np.min(energy[active] * spacing[axis] / energy_in[active])),
                )
        for n, source in enumerate(self.sources):
            mass = self.masses[source.species]
            created = np.broadcast_to(
                self._cell_input(patch, ("source", n), source.rate) * mass,
                density.shape,
            )
            active = created > 0.0
            if np.any(active):
                limit = min(
                    limit, fraction * float(np.min(density[active] / created[active]))
                )
        for species, removed in self.sinks.items():
            lost = np.broadcast_to(
                self._cell_input(patch, ("sink", species), removed)
                * self.masses[species],
                density.shape,
            )
            active = lost > 0.0
            if np.any(active):
                row = _ROW[species]
                limit = min(
                    limit, fraction * float(np.min(cons[row][active] / lost[active]))
                )
        frequencies = [
            self._cell_input(patch, ("frequency", s), f)
            for s, f in self.sink_frequencies.items()
        ]
        frequencies += [
            self._cell_input(patch, ("exchange", n), e.frequency)
            for n, e in enumerate(self.exchange)
        ]
        frequencies += [
            self._cell_input(patch, ("relaxation", n), c.frequency)
            for n, c in enumerate(self.relaxation)
        ]
        for frequency in frequencies:
            top = float(np.max(frequency))
            if top > 0.0:
                limit = min(limit, fraction / top)
        return limit

    def stable_step(self) -> float:
        """The acoustic CFL time step of the current state, within the source limit."""
        self._check_ready()
        from maybempi import MPI

        self._inputs.clear()
        smallest = np.inf
        for patch in self.hierarchy.local_patches:
            cons = self._conserved(patch)
            prim = self._primitive(cons)
            spacing = self.hierarchy.spacing(patch.level)
            c = np.sqrt(self.gamma * prim[_ENERGY] / (prim[0] + prim[1]))
            rate = sum((np.abs(prim[2 + a]) + c) / spacing[a] for a in range(self.ndim))
            smallest = min(
                smallest,
                self.cfl / float(np.max(rate)),
                self._source_step(patch, cons),
            )
        return float(self.hierarchy.comm.allreduce(smallest, op=MPI.MIN))

    # -- diffusion ----------------------------------------------------------------------

    def _operator_faces(self, inflow: Callable[[Boundary], float]) -> dict[str, Any]:
        """The conditions of an implicit solve: ``inflow(boundary)`` on an inflow, no flux else."""
        from patchwork import Dirichlet, Neumann

        return {
            face: Dirichlet(inflow(boundary))
            if boundary.kind == "inflow"
            else Neumann(0.0)
            for face, boundary in self.boundaries.items()
        }

    def _inflow_faces(self) -> list[tuple[np.ndarray, np.ndarray, str]]:
        """The boundary faces of the leaf cells on inflows: cell, ``area / (h / 2)``, face."""
        key = tuple(boundary.kind for boundary in self.boundaries.values())
        if key in self._inflows:
            return self._inflows[key]
        cells = self.cells
        found = []
        for face, (axis, side) in self.faces.items():
            if self.boundaries[face].kind != "inflow":
                continue
            boundary = cells.boundary(axis)
            mine = boundary["side"] == side
            cell = boundary["cell"][mine]
            area = cells.face_metric(
                axis,
                boundary["plane"][mine],
                boundary["start"][mine],
                boundary["count"][mine],
            )[0]
            found.append((cell, area / (0.5 * cells.sizes[cell, axis]), face))
        self._inflows[key] = found
        return found

    @profile("carafe.GasDynamics.diffuse", tags=_PROFILE_TAGS)
    def _diffuse(self, dt: float) -> np.ndarray:
        """Diffusion of the metal and heat conduction over ``dt``; returns the input.

        What the inflow faces bring of each conserved quantity in ``dt``.
        """
        brought = np.zeros(len(QUANTITIES))
        kappa = self.thermal_conductivity
        has_heat = callable(kappa) or kappa != 0.0
        if self.diffusion is None and not has_heat:
            return brought
        from patchwork import CellOperator

        cells = self.cells
        k, gamma = BOLTZMANN, self.gamma
        names = self.names
        gas = cells.from_patches(names["gas"])
        metal = cells.from_patches(names["metal"])
        energy = cells.from_patches(names["energy"])
        kinetic = 0.5 * sum(
            cells.from_patches(names[f"momentum_{a}"]) ** 2 for a in "xyz"
        )
        inflows = self._inflow_faces()
        options = {"mean": "arithmetic", "coarse_fine": "conservative", "cells": cells}
        if self.diffusion is not None:
            rho = gas + metal
            pressure = (gamma - 1.0) * (energy - kinetic / rho)
            temperature = pressure / (k * self._number(gas, metal))
            d = (
                self.diffusion(temperature, pressure)
                if callable(self.diffusion)
                else self.diffusion
            )
            a = rho * np.broadcast_to(np.asarray(d, dtype=float), rho.shape)
            faces = self._operator_faces(lambda boundary: 0.0)
            operator = CellOperator(
                self.hierarchy, diffusion=a, reaction=rho / dt, faces=faces, **options
            )
            fraction = operator.solve(integrated=cells.volumes * metal / dt)
            enthalpy = (
                gamma
                / (gamma - 1.0)
                * k
                * temperature
                * (1.0 / self.masses["metal"] - 1.0 / self.masses["gas"])
            )
            delta = rho * fraction - metal
            metal = metal + delta
            gas = gas - delta
            # the enthalpy the metal flux carries: the two-point flux of each face
            # times the mean enthalpy of its two cells
            carried = np.zeros(cells.num_cells)
            for low, high, conductance in self._faces:
                flux = (
                    -0.25
                    * (a[low] + a[high])
                    * (enthalpy[low] + enthalpy[high])
                    * conductance
                    * (fraction[high] - fraction[low])
                )
                carried -= np.bincount(low, flux, cells.num_cells)
                carried += np.bincount(high, flux, cells.num_cells)
            for cell, strength, _ in inflows:
                inflow = -a[cell] * strength * fraction[cell]
                carried += np.bincount(cell, inflow * enthalpy[cell], cells.num_cells)
                brought[1] += dt * float(np.sum(inflow))
                brought[0] -= dt * float(np.sum(inflow))
                brought[_ENERGY] += dt * float(np.sum(inflow * enthalpy[cell]))
            energy = energy + dt * carried / cells.volumes
        if has_heat:
            rho = gas + metal
            internal = energy - kinetic / rho
            capacity = self._number(gas, metal) * k / (gamma - 1.0)
            temperature = internal / capacity
            conductivity = kappa(temperature) if callable(kappa) else kappa
            conductivity = np.broadcast_to(
                np.asarray(conductivity, dtype=float), temperature.shape
            )
            faces = self._operator_faces(
                lambda boundary: float(boundary.temperature)  # type: ignore[arg-type]
            )
            # a conductivity that is a number: one assembly while the mesh and the
            # kinds of the boundaries stay
            key = (
                id(self.hierarchy),
                tuple(b.kind for b in self.boundaries.values()),
                None if callable(kappa) else kappa,
            )
            operator = None
            cached = self._conduction
            if key[2] is not None and cached is not None and cached[0] == key:
                operator = cached[1]
                operator.set_conditions(faces)
                operator.set_reaction(capacity / dt)
            if operator is None:
                operator = CellOperator(
                    self.hierarchy,
                    diffusion=conductivity,
                    reaction=capacity / dt,
                    faces=faces,
                    **options,
                )
                self._conduction = (key, operator)
            new = operator.solve(integrated=cells.volumes * internal / dt)
            energy = energy + capacity * new - internal
            for cell, strength, face in inflows:
                reservoir = float(self.boundaries[face].temperature)  # type: ignore[arg-type]
                brought[_ENERGY] += dt * float(
                    np.sum(conductivity[cell] * strength * (reservoir - new[cell]))
                )
        if self.diffusion is not None:
            cells.to_patches(gas, names["gas"])
            cells.to_patches(metal, names["metal"])
        cells.to_patches(energy, names["energy"])
        return brought

    def _accumulate(self, amount: np.ndarray) -> None:
        for name, value in zip(QUANTITIES, amount, strict=True):
            self.budget[name] += float(value)

    # -- stepping -----------------------------------------------------------------------

    @profile("carafe.GasDynamics.step", tags=_PROFILE_TAGS)
    def step(self, dt: float | None = None) -> float:
        """Advance one step (the stable step by default); returns the step taken."""
        self._check_ready()
        dt = self.stable_step() if dt is None else dt
        if dt <= 0.0:
            raise ValueError("dt > 0")
        self._inputs.clear()
        hierarchy = self.hierarchy
        start = {
            (id(patch), name): np.array(patch.field(name).local)
            for patch in hierarchy.local_patches
            for name in self.names.values()
        }

        def combine(weight: float) -> None:
            for patch in hierarchy.local_patches:
                for name in self.names.values():
                    array = patch.field(name).local
                    array *= 1.0 - weight
                    array += weight * start[id(patch), name]

        income = self._stage(dt, dt / 6.0) / 6.0
        income += self._stage(dt, dt / 6.0) / 6.0
        combine(0.75)
        income += self._stage(dt, 2.0 * dt / 3.0) * (2.0 / 3.0)
        combine(1.0 / 3.0)
        for name in self.names.values():
            self.register.reflux(name)
        self._accumulate(dt * self._sum(income))
        self._accumulate(self._diffuse(dt))
        self.time += dt
        self.steps += 1
        return dt

    @profile("carafe.GasDynamics.run", tags=_PROFILE_TAGS)
    def run(
        self,
        t_end: float,
        *,
        callback: Callable[[GasDynamics], None] | None = None,
        every: int = 1,
    ) -> GasState:
        """Step until ``time == t_end`` (the last step is shortened); returns the state.

        Args:
            t_end: The end time in s.
            callback: Called with the model after every ``every`` steps.
            every: The interval of the callback in steps.

        ``t_end`` also takes a Quantity or a string such as ``"10 us"``.
        """
        t_end = to_unit(t_end, "s", "t_end")
        self._check_ready()
        while self.time < t_end * (1.0 - 1.0e-12):
            dt = min(self.stable_step(), t_end - self.time)
            self.step(dt)
            if callback is not None and self.steps % every == 0:
                callback(self)
        return self.state()

    def _densities(self) -> np.ndarray:
        """The densities of the gas and the metal on the leaf cells, ``(2, n)``."""
        return np.array(
            [self.cells.from_patches(self.names[name]) for name in ("gas", "metal")]
        )

    def steady_state(
        self,
        *,
        tolerance: float = 1.0e-8,
        max_time: float = 1.0,
        check_every: int = 200,
    ) -> GasState:
        """Step until the density of the gas and of the metal stop changing.

        Stops when the largest relative change of the densities over ``check_every``
        steps, per unit time of ``L / c`` (``L`` the largest extent of the domain, ``c``
        the largest sound speed), is below ``tolerance``. Warns if ``max_time`` is
        reached first.
        """
        # not @profile: its wrapper frames would shift the warning's stacklevel
        with region("carafe.GasDynamics.steady_state", tags=_PROFILE_TAGS):
            self._check_ready()
            length = max(hi - lo for lo, hi in self.hierarchy.bounds)
            reference = self._densities()
            t_reference = self.time
            while self.time < max_time:
                for _ in range(check_every):
                    self.step()
                densities = self._densities()
                scale = np.maximum(np.abs(densities), 1.0e-6 * np.abs(densities).max())
                change = np.max(np.abs(densities - reference) / scale)
                pressure = self.state().pressure
                sound = float(
                    np.sqrt(
                        self.gamma * np.nanmax(pressure) / densities.sum(axis=0).min()
                    )
                )
                if (
                    change / max(self.time - t_reference, 1e-300) * length / sound
                    < tolerance
                ):
                    return self.state()
                reference, t_reference = densities, self.time
            warnings.warn("steady_state reached max_time", RuntimeWarning, stacklevel=2)
            return self.state()

    # -- refinement ---------------------------------------------------------------------

    def regrid(self, tags: Mapping[int, Any], **options: Any) -> None:
        """Regrid on ``tags`` (`patchwork.AMRHierarchy.regrid`, which takes ``options``).

        The conserved fields keep their integrals; the flux register and the leaf cells
        are rebuilt.
        """
        self._check_ready()
        from patchwork import FluxRegister

        self.hierarchy = self.hierarchy.regrid(tags, **options)
        self.register = FluxRegister(self.hierarchy)
        self._inputs.clear()
        self._conduction = None
        self._mesh()
