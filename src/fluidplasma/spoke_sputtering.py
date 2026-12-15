"""Spoke-resolved sputtering of the magnetron target: what a rotating spoke does to the cathode.

From a run of `fluidplasma.driftfluid2d.DriftFluid2D` with a ``metal`` target, `TargetRecorder`
records, at every recording of `fluidplasma.driftfluid2d.DriftFluid2D.run`, the cathode budget
(`fluidplasma.driftfluid2d.DriftFluid2D.cathode_budget`: the ion flux into the cathode, the ion
energy and the sputtered flux per ion species, along the azimuthal coordinate ``y``), the
electron density at a probe row and the ionization per unit area along ``y``; its
`TargetRecorder.dataset` is an xarray dataset on ``(time, species, y)``. The functions then
read the spoke and its imprint on the target from that record:

- `spoke_phase`: the dominant azimuthal mode ``m`` of a field (the density or the ionization),
  its phase velocity, and the spoke phase ``psi(t, y)`` of every point, ``0`` at the crest of
  the mode (``f = f_0 (1 + a cos(psi))``);
- `modulation_depth`: the peak-to-peak modulation ``(max - min) / (2 mean)`` along ``y``,
  averaged in time, of any field: the ion flux, the energy, the sputtered flux;
- `excess_share`: the share of the sputtered flux carried where the ion flux exceeds its
  mean along ``y``, and `window_share` the share within a window of the spoke phase;
- `phase_average`: conditional averages over the spoke phase;
- `jensen_ratio`: ``<Y(E) Gamma> / (Y(<E>) <Gamma>)``, the bias of a model that sputters the
  mean flux at the mean energy (the 0D models, the ionization region model). It splits
  exactly into the correlation of the yield and the flux, ``<Y Gamma> / (<Y> <Gamma>)``
  (positive when the spoke brings both more and faster ions), times the concavity of the
  yield, ``<Y(E)> / Y(<E>)`` (below one for a concave ``Y(E)``, Jensen's inequality);
- `sputtering_report`: all of these over a time window, a `SputteringReport`.

The averages ``<.>`` are plain means over the recorded times in the window and the cells
along ``y`` (the cells are of equal size and the records equally spaced). A uniform target
(no spoke) gives a modulation of zero and ratios of one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import xarray as xr
from methodcard import method
from plasmacoll.datasets import variable

from fluidplasma.driftfluid2d import mode_amplitudes

if TYPE_CHECKING:
    from fluidplasma.driftfluid2d import DriftFluid2D, DriftFluid2DState

__all__ = [
    "JensenRatio",
    "SpokePhase",
    "SputteringReport",
    "TargetRecorder",
    "excess_share",
    "jensen_ratio",
    "modulation_depth",
    "phase_average",
    "spoke_phase",
    "sputtering_report",
    "window_share",
]


@dataclass
class TargetRecorder:
    """Records the cathode of a `fluidplasma.driftfluid2d.DriftFluid2D` run, for the ``callback``.

    ``recorder = TargetRecorder(model); model.run(state, t_end, callback=recorder)`` calls it
    at every recording (call it once more with ``run.state`` for the final one).

    Attributes:
        model: The model (with or without a ``metal``: without, the yields are zero).
        probe_x: The ``x`` (m) of the row whose electron density is recorded; the cell
            nearest to it. By default the row of the largest ionization, chosen at the
            first call.
        budgets: The recorded cathode budgets.
        density: The electron density along ``y`` at ``probe_x`` per record (m^-3).
        ionization: The electron-impact ionization of the argon (and of the metal atoms),
            integrated along ``x``, per record and ``y`` (m^-2 s^-1).
    """

    model: DriftFluid2D
    probe_x: float | None = None
    budgets: list[xr.Dataset] = field(default_factory=list)
    density: list[np.ndarray] = field(default_factory=list)
    ionization: list[np.ndarray] = field(default_factory=list)

    def _ionization(self, state: DriftFluid2DState) -> np.ndarray:
        """The ionization rate on the cells (m^-3 s^-1)."""
        model = self.model
        te, ne = state.electron_temperature, state.electron_density
        rate = model.ionization_rate(te) * state.gas_density * ne
        if model.metal_ionization_rate is not None and state.metal_density is not None:
            rate = rate + model.metal_ionization_rate(te) * state.metal_density * ne
        return rate

    def dataset(self) -> xr.Dataset:
        """The record on ``(time, species, y)``: the cathode budgets, the density and ionization."""
        if not self.budgets:
            raise ValueError("nothing recorded yet")
        times = [b.attrs["time"] for b in self.budgets]
        data = xr.concat(self.budgets, dim="time")
        data = data.assign_coords(
            time=("time", np.array(times), {"long_name": "time", "units": "s"})
        )
        data["electron_density"] = variable(
            ("time", "y"),
            np.array(self.density),
            "electron density at the probe",
            "m^-3",
        )
        data["ionization"] = variable(
            ("time", "y"),
            np.array(self.ionization),
            "ionization per unit area",
            "m^-2 s^-1",
        )
        data.attrs = {"probe_x": self.probe_x, "length_y": self.model.length_y}
        return data

    def __call__(self, state: DriftFluid2DState) -> None:
        """Record ``state``."""
        rate = self._ionization(state)
        if self.probe_x is None:
            self.probe_x = float(self.model.x[np.argmax(rate.mean(axis=1))])
        row = int(np.argmin(np.abs(self.model.x - self.probe_x)))
        self.budgets.append(self.model.cathode_budget(state))
        self.density.append(state.electron_density[row].copy())
        self.ionization.append(rate.sum(axis=0) * self.model.dx)


@dataclass
class SpokePhase:
    """The dominant azimuthal mode of a field and the spoke phase of every point.

    Attributes:
        mode: The mode number ``m >= 1`` (``k = 2 pi m / length_y``).
        frequency: ``omega`` (rad/s); positive moves along ``+y``.
        phase_velocity: ``omega / k`` (m/s) along ``+y``.
        amplitude: The time-averaged relative amplitude ``a`` of the mode,
            ``f = f_0 (1 + a cos(psi))``.
        phase: The spoke phase ``psi`` in ``(-pi, pi]``, shape ``(nt, ny)``: ``0`` at the crest
            of the mode, ``psi = k y - omega t + phi_0``: points ahead of a crest moving
            along ``+y`` have ``psi > 0``.
    """

    mode: int
    frequency: float
    phase_velocity: float
    amplitude: float
    phase: np.ndarray


def spoke_phase(
    values: np.ndarray,
    times: np.ndarray,
    length_y: float,
    mode: int | None = None,
) -> SpokePhase:
    """The dominant mode of ``values`` (shape ``(nt, ny)``) and its spoke phase.

    Args:
        values: A positive field along ``y`` per time (the electron density near the
            cathode, the ionization), on the equal cells of the period.
        times: The times (s) of the records.
        length_y: The azimuthal period (m).
        mode: The mode to follow; by default the one of the largest time-averaged amplitude.

    The phase is that of the cell index: ``psi = k y_j + arg c_m(t)`` with ``y_j = j dy``,
    so that ``f_0 (1 + a cos(k y_j - omega t + phi_0))`` has ``psi = k y_j - omega t +
    phi_0``. The phase velocity is the slope of the unwrapped phase of ``c_m``.
    """
    values = np.asarray(values, dtype=float)
    nt, ny = values.shape
    amplitudes = mode_amplitudes(values)
    if mode is None:
        mode = int(1 + np.argmax(np.abs(amplitudes[:, 1:]).mean(axis=0)))
    if not 1 <= mode <= ny // 2:
        raise ValueError(f"mode must be between 1 and {ny // 2}")
    k = 2.0 * np.pi * mode / length_y
    if nt >= 3:
        unwrapped = np.unwrap(np.angle(amplitudes[:, mode]))
        frequency = -float(np.polyfit(np.asarray(times, dtype=float), unwrapped, 1)[0])
    else:
        frequency = float("nan")
    y = np.arange(ny) * length_y / ny
    psi = k * y[None, :] + np.angle(amplitudes[:, mode])[:, None]
    psi = np.angle(np.exp(1j * psi))
    return SpokePhase(
        mode,
        float(frequency),
        float(frequency / k),
        float(2.0 * np.abs(amplitudes[:, mode]).mean()),
        psi,
    )


def modulation_depth(values: np.ndarray) -> float:
    """``(max - min) / (2 mean)`` along the last axis (``y``), averaged over the others.

    For ``f_0 (1 + a cos(k y - omega t))`` it is ``a``; zero for a field uniform in ``y``.
    """
    values = np.asarray(values, dtype=float)
    mean = values.mean(axis=-1)
    spread = values.max(axis=-1) - values.min(axis=-1)
    depth = np.divide(spread, 2.0 * mean, out=np.zeros_like(mean), where=mean > 0.0)
    return float(np.mean(depth))


def excess_share(flux: np.ndarray, carried: np.ndarray) -> tuple[float, float]:
    """The share of ``carried`` where ``flux`` exceeds its mean along ``y``, and their area.

    Args:
        flux: The ion flux into the cathode, shape ``(nt, ny)``.
        carried: What it carries, e.g. the sputtered flux, the same shape.

    Returns ``(share, area)``: ``sum(carried [flux > <flux>_y]) / sum(carried)`` and the
    fraction of the points ``(t, y)`` where ``flux > <flux>_y``. For
    ``carried ~ 1 + a cos(psi)`` above its mean on half the period the share is
    ``1/2 + a / pi`` against an area of ``1/2``; a uniform flux exceeds its mean nowhere
    (``(0, 0)``).
    """
    flux = np.asarray(flux, dtype=float)
    carried = np.asarray(carried, dtype=float)
    mean = flux.mean(axis=-1, keepdims=True)
    above = flux > mean * (1.0 + 1e-12)
    total = carried.sum()
    share = float(carried[above].sum() / total) if total > 0.0 else 0.0
    return share, float(above.mean())


def window_share(
    carried: np.ndarray, phase: np.ndarray, half_width: float = 0.5 * np.pi
) -> tuple[float, float]:
    """The share of ``carried`` within ``|psi| < half_width`` of the spoke crest, and the area.

    Returns ``(share, area)``; the area of the window is ``half_width / pi`` of the period,
    the share of a uniform ``carried``.
    """
    carried = np.asarray(carried, dtype=float)
    inside = np.abs(phase) < half_width
    total = carried.sum()
    share = float(carried[inside].sum() / total) if total > 0.0 else 0.0
    return share, float(inside.mean())


def phase_average(values: np.ndarray, phase: np.ndarray, bins: int = 16) -> np.ndarray:
    """The average of ``values`` (``(nt, ny)``) in ``bins`` equal bins of the spoke phase.

    The bins span ``(-pi, pi]``; their centres are ``-pi + (i + 1/2) 2 pi / bins``. An
    empty bin is NaN.
    """
    values = np.asarray(values, dtype=float).ravel()
    index = np.floor((np.asarray(phase).ravel() + np.pi) / (2.0 * np.pi) * bins)
    index = np.clip(index.astype(int), 0, bins - 1)
    sums = np.bincount(index, weights=values, minlength=bins)
    counts = np.bincount(index, minlength=bins)
    return np.divide(sums, counts, out=np.full(bins, np.nan), where=counts > 0).astype(
        float
    )


@dataclass
class JensenRatio:
    """``<Y(E) Gamma> / (Y(<E>) <Gamma>)`` and its two factors.

    Attributes:
        ratio: ``<Y(E) Gamma> / (Y(<E>) <Gamma>)``: the sputtered flux over that of the mean
            flux at the mean energy.
        correlation: ``<Y Gamma> / (<Y> <Gamma>)``, one if the yield and the flux are
            uncorrelated.
        concavity: ``<Y(E)> / Y(<E>)``, below one for a concave yield.
    """

    ratio: float
    correlation: float
    concavity: float


def _quotient(a: float, b: float) -> float:
    """``a / b``, NaN if ``b`` is zero."""
    return float(a / b) if b != 0.0 else float("nan")


@method(
    equations={
        "ratio": r"R = \frac{\langle Y(E)\,\Gamma\rangle}{Y(\langle E\rangle)\,\langle\Gamma\rangle} = \underbrace{\frac{\langle Y\,\Gamma\rangle}{\langle Y\rangle\langle\Gamma\rangle}}_{\text{correlation}}\;\underbrace{\frac{\langle Y(E)\rangle}{Y(\langle E\rangle)}}_{\text{concavity}}",
        "species": r"R = \frac{\sum_s \langle Y_s(E_s)\,\Gamma_s\rangle}{\sum_s Y_s(\langle E_s\rangle)\,\langle\Gamma_s\rangle}",
    },
    assumptions=(
        r"$\langle\cdot\rangle$ the plain mean over the records of a time window and the cells along $y$ (equal cells, equally spaced records)",
        r"one energy per species, time and $y$ (the fluid has no energy distribution at the cathode)",
        r"$R < 1$ when the yield is concave ($Y \propto E^b$, $b < 1$) and the flux uncorrelated with the energy (Jensen's inequality)",
    ),
)
def jensen_ratio(
    flux: np.ndarray,
    energy: np.ndarray,
    sputter_yield: Callable[[np.ndarray | float], np.ndarray | float],
) -> JensenRatio:
    """The `JensenRatio` of one ion species from its flux and energy at the cathode.

    Args:
        flux: The ion flux into the cathode (any shape, e.g. ``(nt, ny)``).
        energy: The ion energy (eV), the same shape.
        sputter_yield: ``Y(E)``, atoms per ion at the energy ``E`` (eV).

    ``ratio = correlation * concavity`` exactly. For ``Y = c E`` and
    ``Gamma = Gamma_0 (1 + a cos psi)``, ``E = E_0 (1 + b cos psi)`` the ratio is
    ``1 + a b / 2`` (the concavity is one).
    """
    flux = np.asarray(flux, dtype=float)
    energy = np.asarray(energy, dtype=float)
    y = np.asarray(sputter_yield(energy), dtype=float)
    y_of_mean = float(sputter_yield(float(energy.mean())))
    sputtered = float(np.mean(y * flux))
    mean_flux, mean_y = float(flux.mean()), float(y.mean())
    return JensenRatio(
        _quotient(sputtered, y_of_mean * mean_flux),
        _quotient(sputtered, mean_y * mean_flux),
        _quotient(mean_y, y_of_mean),
    )


@dataclass
class SputteringReport:
    """What the spoke does to the sputtering of the target, over a time window.

    Attributes:
        mode: The spoke's azimuthal mode number ``m``.
        phase_velocity: Its phase velocity (m/s) along ``+y``.
        field_modulation: The modulation depth of the field the spoke is read from.
        flux_modulation: The modulation depth of the ion flux into the cathode (all species).
        energy_modulation: That of the flux-weighted ion energy at the cathode.
        sputtered_modulation: That of the sputtered flux.
        excess_share: The share of the sputtered flux where the ion flux exceeds its mean.
        excess_area: The fraction of the target (and time) where it does.
        window_share: The share of the sputtered flux within ``half_width`` of the crest.
        window_area: The fraction of the period that window covers.
        jensen: The `JensenRatio` of all species together: ``sum_s <Y_s Gamma_s> / sum_s
            Y_s(<E_s>) <Gamma_s>`` (and the same for the two factors).
        jensen_by_species: The `JensenRatio` per ion species.
        window: The ``(t0, t1)`` (s) of the analysis.
        profiles: Conditional averages over the spoke phase (`phase_average`) of the field,
            the ion flux and energy per species and the sputtered flux.
    """

    mode: int
    phase_velocity: float
    field_modulation: float
    flux_modulation: float
    energy_modulation: float
    sputtered_modulation: float
    excess_share: float
    excess_area: float
    window_share: float
    window_area: float
    jensen: JensenRatio
    jensen_by_species: dict[str, JensenRatio]
    window: tuple[float, float]
    profiles: xr.Dataset


def sputtering_report(
    record: xr.Dataset,
    sputter_yield: Callable[[str, np.ndarray | float], np.ndarray | float],
    spoke_field: str = "electron_density",
    window: tuple[float, float] | None = None,
    half_width: float = 0.5 * np.pi,
    bins: int = 16,
    mode: int | None = None,
) -> SputteringReport:
    """The `SputteringReport` of a target record over a window (the last half by default).

    Args:
        record: `TargetRecorder.dataset`, or any dataset with ``ion_flux``, ``ion_energy``
            and ``sputtered`` on ``(time, species, y)``, the field ``spoke_field`` on
            ``(time, y)`` and the attribute ``length_y`` (m).
        sputter_yield: ``Y(species, E)``, e.g. ``model.metal.sputter_yield``.
        spoke_field: The field the spoke is read from (``"electron_density"`` or
            ``"ionization"``).
        window: ``(t0, t1)`` (s).
        half_width: The half width of the spoke window in phase (rad).
        bins: The bins of the conditional averages.
        mode: The mode to follow; by default the dominant one.
    """
    t = record["time"].values
    window = (0.5 * (t[0] + t[-1]), float(t[-1])) if window is None else window
    data = record.sel(time=slice(window[0], window[1]))
    if data.sizes["time"] < 3:
        raise ValueError("need at least 3 records in the window")
    times = data["time"].values
    flux_s = data["ion_flux"].transpose("species", "time", "y").values
    energy_s = data["ion_energy"].transpose("species", "time", "y").values
    sputtered = data["sputtered"].sum("species").transpose("time", "y").values
    spoke_values = data[spoke_field].transpose("time", "y").values
    spoke = spoke_phase(spoke_values, times, float(record.attrs["length_y"]), mode)
    flux = flux_s.sum(axis=0)
    weighted = np.divide(
        (flux_s * energy_s).sum(axis=0), flux, out=np.zeros_like(flux), where=flux > 0
    )
    species = [str(s) for s in data["species"].values]
    by_species = {}
    num = den_ratio = den_corr = 0.0
    for name, f, e in zip(species, flux_s, energy_s, strict=True):
        by_species[name] = jensen_ratio(f, e, lambda en, n=name: sputter_yield(n, en))
        y = np.asarray(sputter_yield(name, e), dtype=float)
        num += float(np.mean(y * f))
        den_ratio += float(sputter_yield(name, float(e.mean()))) * float(f.mean())
        den_corr += float(y.mean()) * float(f.mean())
    jensen = JensenRatio(
        _quotient(num, den_ratio),
        _quotient(num, den_corr),
        _quotient(den_corr, den_ratio),
    )
    excess, area = excess_share(flux, sputtered)
    inside, inside_area = window_share(sputtered, spoke.phase, half_width)
    centres = -np.pi + (np.arange(bins) + 0.5) * 2.0 * np.pi / bins
    profiles = xr.Dataset(
        {
            spoke_field: variable(
                ("phase",),
                phase_average(spoke_values, spoke.phase, bins),
                record[spoke_field].attrs.get("long_name", spoke_field),
                record[spoke_field].attrs.get("units", ""),
            ),
            "ion_flux": variable(
                ("species", "phase"),
                np.array([phase_average(f, spoke.phase, bins) for f in flux_s]),
                "ion flux into the cathode",
                "m^-2 s^-1",
            ),
            "ion_energy": variable(
                ("species", "phase"),
                np.array([phase_average(e, spoke.phase, bins) for e in energy_s]),
                "ion energy at the cathode",
                "eV",
            ),
            "sputtered": variable(
                ("phase",),
                phase_average(sputtered, spoke.phase, bins),
                "sputtered atoms",
                "m^-2 s^-1",
            ),
        },
        coords={
            "phase": ("phase", centres, {"long_name": "spoke phase", "units": "rad"}),
            "species": ("species", species, {"long_name": "ion species"}),
        },
    )
    return SputteringReport(
        spoke.mode,
        spoke.phase_velocity,
        modulation_depth(spoke_values),
        modulation_depth(flux),
        modulation_depth(weighted),
        modulation_depth(sputtered),
        excess,
        area,
        inside,
        inside_area,
        jensen,
        by_species,
        (float(window[0]), float(window[1])),
        profiles,
    )
