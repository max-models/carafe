"""The gas dynamics on windows, with the averages of a plasma model: depletion and refill.

`GasWindow` is the gas side of a coupling by operator splitting on windows: a plasma model
(this package's drift fluid, or a kinetic code such as picnic) advances over a window with the
gas frozen, hands over what it did to the gas averaged over the window, and `GasWindow`
advances `GasDynamics` over the same window with those inputs:

- the atoms the plasma ionized, per m^3 and s, on the gas grid (``sinks``, by species);
- the atoms that leave the target per m^2 and s (``target_flux``, by species): the ions that
  reach it come back as argon (``"gas"``), the sputtered atoms are metal (``"metal"``);
- optionally the ions' mean density and velocity, which drag the gas (`IonExchange` with the
  frequency ``ion_friction_rate * n_i``).

The plasma model then reads the new densities (`GasWindow.number_density`) and temperature.
`GasWindow` knows nothing about the plasma model: the inputs are plain arrays on the cells of
the gas grid (or, for a 1D gas, on a 2D grid whose second axis is averaged over).

`DriftFluid2D` carries the neutral gas as a density ``N`` that ionization depletes and that
relaxes to its fill value at a fixed ``refill_rate``: a placeholder for the gas flow and the
sputter wind. `GasCoupledDriftFluid` replaces that relaxation by `GasDynamics`, the
compressible argon (and metal) gas in front of the target, by operator splitting on windows
of length ``window``:

1. the plasma advances over the window with the gas density of the gas model, depleting it by
   its own ionization (``depletion``) but with no refill;
2. the gas model advances over the same window (a `GasWindow`) with the plasma's ionization averaged over it
   as a sink of argon (atoms removed per m^3 and s), the ions that reach the target returned
   as argon atoms from the target wall (``gas_return_flux``), and, if ``ion_exchange`` is
   set, the friction of the ions on the gas (`IonExchange` with the frequency
   ``ion_friction_rate * n_i`` and the window-averaged ion velocity);
3. the plasma's ``N`` is set to the argon number density of the gas model.

The gas model is on a uniform grid (a hierarchy of one level, e.g. `GasDynamics.uniform`):
its ``x`` is the plasma's ``x`` (the target, i.e. the cathode, at ``x = 0``), with the same
length and number of cells; it is either 2D with the plasma's ``y`` cells or 1D (then the
plasma's sources are averaged along ``y`` and its ``N`` is uniform along ``y``). The gas
model's boundaries are the user's: a wall at the target (``x_lower``) is needed for the
return of the ions, a reservoir (`Boundary.inflow`) at ``x_upper`` is the refill.

The splitting is first order in ``window``; the gas time (the depletion time ``1 / (k_iz n_e)``
and the refill through the gap, tens of microseconds in a DC magnetron, microseconds at HiPIMS
density) has to be long against it. The ionization, the ion flux to the target and the ion
velocity are sampled at the end of every plasma step and weighted with its length.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np
from gasdynamics import GasDynamics, GasState, IonExchange
from methodcard import method
from plasmacoll.constants import BOLTZMANN, ELEMENTARY_CHARGE
from scope_profiler import profile

from fluidplasma._profiling import _PROFILE_TAGS
from fluidplasma.driftfluid2d import DriftFluid2D, DriftFluid2DState

__all__ = ["CoupledRecord", "GasCoupledDriftFluid", "GasWindow"]

_EV_IN_K = ELEMENTARY_CHARGE / BOLTZMANN


@dataclass
class GasWindow:
    """`GasDynamics` advanced over windows with a plasma model's averages; see the module docstring.

    Args:
        gas: The gas model on a uniform 1D or 2D grid (a hierarchy of one level, e.g.
            `GasDynamics.uniform`), its state set.
        target: The face of the target, a wall: the atoms of ``target_flux`` leave it.
        ion_friction_rate: The rate coefficient of the friction of the ions on the gas,
            m^3/s: the collision frequency of an atom is ``ion_friction_rate * n_i``
            (0: no friction).
        friction_species: The neutral species the ions drag (``"gas"`` or ``"metal"``).
    """

    gas: GasDynamics
    target: str = "x_lower"
    ion_friction_rate: float = 0.0
    friction_species: str = "gas"
    _exchange: IonExchange | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Check the grid and the target."""
        hierarchy = self.gas.hierarchy
        if hierarchy.max_level > 0 or hierarchy.ndim > 2:
            raise ValueError("the gas model needs a uniform 1D or 2D grid")
        if self.target not in self.gas.boundaries:
            raise ValueError(
                f"the target {self.target!r} is not a face of the gas model with a "
                f"boundary; those are {sorted(self.gas.boundaries)}"
            )
        if self.ion_friction_rate < 0.0:
            raise ValueError("ion_friction_rate >= 0")
        self.gas._check_ready()

    @property
    def shape(self) -> tuple[int, ...]:
        """The cells of the gas grid along each axis."""
        return tuple(self.gas.hierarchy.base_shape)

    def on_grid(
        self, value: np.ndarray | float, weight: np.ndarray | None = None
    ) -> np.ndarray | float:
        """``value`` on the gas grid: as it is, or a 2D field averaged along ``y`` for a 1D gas.

        A number stays a number. The average along ``y`` is weighted with ``weight``
        if given (0 where the weights add up to 0).
        """
        if np.ndim(value) == 0:
            return float(value)
        value = np.asarray(value, dtype=float)
        if value.shape == self.shape:
            return value
        if self.gas.ndim == 1 and value.ndim == 2 and value.shape[0] == self.shape[0]:
            if weight is None:
                return value.mean(axis=1)
            weight = np.asarray(weight, dtype=float)
            total = weight.sum(axis=1)
            return np.where(
                total > 0.0,
                (value * weight).sum(axis=1) / np.where(total > 0.0, total, 1.0),
                0.0,
            )
        raise ValueError(
            f"an input of shape {value.shape} does not fit the gas grid {self.shape}"
        )

    def _face_value(self, value: np.ndarray | float) -> np.ndarray | float:
        """A flux on the target face: a number, or an array along ``y`` (its mean for 1D)."""
        if np.ndim(value) == 0:
            return float(value)
        value = np.asarray(value, dtype=float)
        if self.gas.ndim == 1:
            return float(value.mean())
        if value.shape != self.shape[1:]:
            raise ValueError(
                f"a flux of shape {value.shape} does not fit the target face "
                f"{self.shape[1:]}"
            )
        return value

    @profile("fluidplasma.GasWindow.advance", tags=_PROFILE_TAGS)
    @method(
        equations={
            "sink": r"\partial_t n_s \mathrel{-}= \bar S_s = \frac{1}{\Delta}\int_t^{t + \Delta} S_s\,dt",
            "target": r"\Gamma_s(x_0) = \bar\Gamma_s",
            "exchange": r"\nu_{gi} = k_\mathrm{fr}\,\bar n_i",
        },
        order=1,
        assumptions=(
            r"Lie splitting on windows $\Delta$: the plasma model's window averages are constant over the window",
            r"the gas grid is the plasma model's (or its average along $y$ for a 1D gas)",
        ),
    )
    def advance(
        self,
        window: float,
        *,
        sinks: Mapping[str, np.ndarray | float] | None = None,
        target_flux: Mapping[str, np.ndarray | float] | None = None,
        ion_density: np.ndarray | None = None,
        ion_velocity: Sequence[np.ndarray | float] | None = None,
        ion_temperature: np.ndarray | float = 300.0,
    ) -> GasState:
        """Advance the gas by ``window`` with the plasma model's window averages.

        Args:
            window: The length of the window (s).
            sinks: Atoms removed per m^3 and s by species (``"gas"``, ``"metal"``), on the
                gas grid; the species not given keep their sink.
            target_flux: Atoms per m^2 and s that leave the target by species: ``"gas"``
                is the ``gas_return_flux`` of the target wall (the returned ions),
                ``"metal"`` its ``metal_flux`` (the sputtered atoms); a number or an
                array along ``y``. The species not given keep their flux.
            ion_density: The ions' mean density (m^-3) for the friction (only with
                ``ion_friction_rate``).
            ion_velocity: The ions' mean velocity components (m/s), as for `IonExchange`.
            ion_temperature: The ion temperature in K.

        Returns:
            The gas state at the end of the window.
        """
        if window <= 0.0:
            raise ValueError("window > 0")
        gas = self.gas
        for species, rate in (sinks or {}).items():
            gas.sinks[species] = self.on_grid(rate)
        if target_flux:
            boundary = gas.boundaries[self.target]
            if boundary.kind != "wall":
                raise ValueError(f"atoms leave the target {self.target!r}: a wall")
            fields = {"gas": "gas_return_flux", "metal": "metal_flux"}
            for species, flux in target_flux.items():
                setattr(boundary, fields[species], self._face_value(flux))
        if self._exchange is not None:
            gas.exchange = [e for e in gas.exchange if e is not self._exchange]
            self._exchange = None
        if self.ion_friction_rate > 0.0 and ion_density is not None:
            velocity = tuple(ion_velocity) if ion_velocity is not None else (0.0, 0.0)
            self._exchange = IonExchange(
                self.friction_species,
                self.on_grid(self.ion_friction_rate * np.asarray(ion_density)),
                tuple(self.on_grid(u, ion_density) for u in velocity),
                self.on_grid(ion_temperature, ion_density),
            )
            gas.exchange.append(self._exchange)
        return gas.run(gas.time + window)

    def number_density(self, species: str = "gas") -> np.ndarray:
        """The number density of ``species`` (``"gas"`` or ``"metal"``) on the gas grid (m^-3)."""
        state = self.gas.state()
        if species == "gas":
            return state.gas_number
        if species == "metal":
            return state.metal_number
        raise KeyError(
            f"the gas model has the species 'gas' and 'metal', not {species!r}"
        )

    def temperature(self) -> np.ndarray:
        """The temperature of the gas on its grid (K)."""
        return self.gas.state().temperature

    def atoms(self, species: str = "gas") -> float:
        """The atoms of ``species`` in the domain (per m^2 in 1D, per m in 2D)."""
        return self.gas.totals()[species] / self.gas.masses[species]


@dataclass
class CoupledRecord:
    """What a coupled run records once per window.

    Attributes:
        time: The time at the end of each window (s).
        anode_current: The electron current density into the anode, mean over ``y`` (A/m^2).
        ionized: The argon atoms the plasma ionized in each window, per m^2 of target
            (integrated along ``x``, averaged along ``y``).
        returned: The argon atoms the target returned in each window, per m^2 of target.
        gas_minimum: The smallest argon density over the domain (m^-3).
        gas_mean: The mean argon density (m^-3).
    """

    time: list[float] = field(default_factory=list)
    anode_current: list[float] = field(default_factory=list)
    ionized: list[float] = field(default_factory=list)
    returned: list[float] = field(default_factory=list)
    gas_minimum: list[float] = field(default_factory=list)
    gas_mean: list[float] = field(default_factory=list)

    def as_arrays(self) -> dict[str, np.ndarray]:
        """The records as arrays."""
        return {key: np.asarray(value) for key, value in vars(self).items()}


@dataclass
class GasCoupledDriftFluid:
    """A `DriftFluid2D` whose neutral gas is a `GasDynamics` model; see the module docstring.

    Args:
        plasma: The drift-fluid model. Its ``refill_rate`` is set to 0: the gas model refills.
        gas: The gas model on a uniform grid of the plasma's length and ``nx``, 1D or
            2D with the plasma's ``ny`` and ``length_y``, its state set (e.g.
            `GasDynamics.set_uniform`).
        window: The splitting interval (s).
        return_ions: Return the ions that reach the target as argon atoms from the wall
            at ``x_lower``.
        ion_exchange: Add the friction of the ions on the gas.
        cfl: The Courant number of the plasma steps.

    Attributes:
        record: What the run recorded once per window (`CoupledRecord`).
        gas_window: The gas side of the window coupling (`GasWindow`).
    """

    plasma: DriftFluid2D
    gas: GasDynamics
    window: float
    return_ions: bool = True
    ion_exchange: bool = False
    cfl: float = 0.4
    record: CoupledRecord = field(default_factory=CoupledRecord)
    gas_window: GasWindow = field(init=False, repr=False)

    def __post_init__(self) -> None:
        """Check that the grids match and hand the refill to the gas model."""
        plasma, gas = self.plasma, self.gas
        hierarchy = gas.hierarchy
        if hierarchy.max_level > 0 or hierarchy.ndim > 2:
            raise ValueError("the gas model needs a uniform 1D or 2D grid")
        (x0, x1), *across = hierarchy.bounds
        if hierarchy.base_shape[0] != plasma.nx or not np.isclose(
            x1 - x0, plasma.length_x
        ):
            raise ValueError("the gas model needs the plasma's length_x and nx")
        if across and hierarchy.base_shape[1] != plasma.ny:
            raise ValueError("a 2D gas model needs the plasma's ny")
        if across and not np.isclose(across[0][1] - across[0][0], plasma.length_y):
            raise ValueError("a 2D gas model needs the plasma's length_y as its width")
        if self.window <= 0.0:
            raise ValueError("window > 0")
        if self.return_ions and (
            "x_lower" not in gas.boundaries or gas.boundaries["x_lower"].kind != "wall"
        ):
            raise ValueError("returning the ions needs a wall at the target (x_lower)")
        self.gas_window = GasWindow(
            gas,
            ion_friction_rate=plasma.ion_friction_rate if self.ion_exchange else 0.0,
        )
        plasma.refill_rate = 0.0

    # -- the exchange between the grids ------------------------------------------------

    def gas_number(self) -> np.ndarray:
        """The argon number density of the gas model on the plasma's grid (m^-3)."""
        number = self.gas.state().gas_number
        if self.gas.ndim == 1:
            number = number[:, None]
        return np.broadcast_to(number, (self.plasma.nx, self.plasma.ny)).copy()

    def with_gas(self, state: DriftFluid2DState) -> DriftFluid2DState:
        """``state`` with its gas density replaced by the gas model's."""
        out = state.copy()
        out.gas_density = self.gas_number()
        return out

    def ionization(self, state: DriftFluid2DState) -> np.ndarray:
        """The ionization rate ``k_iz(T_e) N n_e`` of ``state`` (m^-3 s^-1)."""
        return (
            self.plasma.ionization_rate(state.electron_temperature)
            * state.gas_density
            * state.electron_density
        )

    @staticmethod
    def target_ion_flux(state: DriftFluid2DState) -> np.ndarray:
        """The ion flux into the target along ``y``, ``n_i max(-v_x, 0)`` of the first cell."""
        return state.ion_density[0] * np.maximum(-state.ion_velocity[0, 0], 0.0)

    # -- time stepping -----------------------------------------------------------------

    @profile("fluidplasma.GasCoupledDriftFluid.advance", tags=_PROFILE_TAGS)
    @method(
        equations={
            "sink": r"S_g = \frac{1}{\Delta}\int_{t}^{t + \Delta} k_\mathrm{iz}(T_e)\,N n_e\,dt",
            "return": r"\Phi_\mathrm{return} = \frac{1}{\Delta}\int_{t}^{t + \Delta} n_i \max(-v_{i,x}, 0)\big|_{x_0}\,dt",
            "exchange": r"\nu_{gi} = k_\mathrm{fr}\,\bar n_i, \qquad \bar{\mathbf u}_i = \frac{\int n_i\mathbf v_i\,dt}{\int n_i\,dt}",
            "gas": r"N(t + \Delta) = \frac{\rho_g(t + \Delta)}{m_g}",
        },
        order=1,
        assumptions=(
            r"Lie splitting on windows $\Delta$: the plasma with the gas frozen except its own depletion, then the gas with the plasma's window averages",
            r"the gas time ($1/(k_\mathrm{iz} n_e)$, the refill through the gap) long against $\Delta$; sources sampled at the end of each plasma step",
            r"the gas grid is the plasma's along $x$, with one cell or the plasma's cells along $y$ (one cell: $y$-averaged sources, ion velocity weighted by $n_i$)",
        ),
    )
    def advance(self, state: DriftFluid2DState) -> DriftFluid2DState:
        """One window: the plasma, then the gas with the plasma's averages, then ``N``."""
        plasma = self.plasma
        state = self.with_gas(state)
        t_stop = state.time + self.window
        ionized = np.zeros_like(state.electron_density)
        target = np.zeros(plasma.ny)
        momentum = np.zeros_like(state.ion_velocity)
        density = np.zeros_like(state.ion_density)
        steps = 0
        step = plasma.suggest_timestep(state, self.cfl)
        while state.time < t_stop * (1.0 - 1e-14):
            if steps % 20 == 0:
                step = plasma.suggest_timestep(state, self.cfl)
            h = min(step, t_stop - state.time)
            state = plasma.step(state, h)
            steps += 1
            if not np.all(np.isfinite(state.potential)):
                raise FloatingPointError(
                    f"the plasma diverged at t = {state.time:.3e} s"
                )
            ionized += h * self.ionization(state)
            target += h * self.target_ion_flux(state)
            momentum += h * state.ion_density * state.ion_velocity
            density += h * state.ion_density
        mean_n = density / self.window
        safe = np.where(density > 0.0, density, 1.0)
        velocity = np.where(density > 0.0, momentum / safe, 0.0)
        self.gas_window.advance(
            self.window,
            sinks={"gas": ionized / self.window},
            target_flux={"gas": target / self.window} if self.return_ions else None,
            ion_density=mean_n,
            ion_velocity=(velocity[0], velocity[1]),
            ion_temperature=plasma.ion_temperature * _EV_IN_K,
        )
        state = self.with_gas(state)
        gx, _ = plasma.electron_flux(state)
        number = self.gas.state().gas_number
        area = plasma.dx * plasma.dy
        self.record.time.append(state.time)
        self.record.anode_current.append(float(ELEMENTARY_CHARGE * gx[-1].mean()))
        self.record.ionized.append(float(ionized.sum() * area / plasma.length_y))
        self.record.returned.append(
            float(target.sum() * plasma.dy / plasma.length_y)
            if self.return_ions
            else 0.0
        )
        self.record.gas_minimum.append(float(number.min()))
        self.record.gas_mean.append(float(number.mean()))
        return state

    @profile("fluidplasma.GasCoupledDriftFluid.run", tags=_PROFILE_TAGS)
    def run(
        self, state: DriftFluid2DState, duration: float
    ) -> tuple[DriftFluid2DState, GasState]:
        """Advance by ``duration`` (a whole number of windows, rounded up); the final states."""
        windows = max(1, int(np.ceil(duration / self.window - 1e-9)))
        for _ in range(windows):
            state = self.advance(state)
        return state, self.gas.state()
