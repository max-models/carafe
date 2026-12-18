"""Quasilinear anomalous electron transport from the ECDI/MTSI spectrum.

A first closure ``nu_ano(local state)`` for the cross-field electron transport of the
``E x B`` discharges: the linear spectrum of `fluidplasma.dispersion.CyclotronDispersion`
over a ``(k_z, k_y)`` grid, a saturation rule for the amplitude ``|delta phi|(k)`` of each
unstable mode, and the quasilinear electron-wave friction they exert.

Derivation (signs of `fluidplasma.dispersion`: ``x`` across ``B`` toward the anode, ``y``
along ``E x B``, ``z`` along ``B``, ``delta phi = Re[phi exp(i k . r - i omega t)]``):

- Poisson's equation ``eps_0 k^2 phi = rho_e + rho_i`` with ``rho_s = -eps_0 k^2 chi_s phi``
  gives the electron density ``delta n_e = (eps_0 k^2 / e) chi_e phi`` (positive for
  Boltzmann electrons, ``chi_e = 1 / (k lambda_De)^2``), and ``delta E_y = -i k_y phi``;
- the average of the product, ``<delta n delta E_y> = Re(delta n_e delta E_y^*) / 2
  = -(eps_0 k^2 k_y / 2 e) |phi|^2 Im chi_e = -(k_y n / 2 T_e) |phi|^2 Im[(k lambda_De)^2
  chi_e]`` (``T_e`` in volts), and the force density on the electrons is
  ``F_y = -e <delta n delta E_y>``;
- the electron momentum balance along ``y``, ``e B Gamma_x + F_y = 0``, gives the flux
  across ``B`` ``Gamma_x = <delta n delta E_y> / B``; writing the friction as
  ``F_y = -m_e n nu_ano V_d`` gives ``nu_ano = e <delta n delta E_y> / (m_e n V_d)``, so that
  ``Gamma_x = n nu_ano V_d / omega_ce``, the classical form of Ohm's law.

``chi_e`` is evaluated at the complex ``omega`` of the mode, where ``1 + chi_e + chi_i = 0``
makes ``Im chi_e = -Im chi_i``: the electron friction is exactly the momentum the ions
gain from the wave (the electrostatic field carries none), and it is nonzero for the
``k_z = 0`` ECDI, which has no resonant electrons at real ``omega`` (between the cyclotron
resonances ``Im chi_e(omega_r) = 0``). With cold ions
``Im chi_e = -2 omega_pi^2 omega_r gamma / |omega|^4``: the friction drags the electrons
(``nu_ano > 0``) for modes that travel along ``+y`` with the drift.

The saturation rules each have one free constant to calibrate on PIC: `MixingLength`
(``k_perp^2 |phi| / B = C gamma``), `IonTrapping` (``e |phi| = C M (omega_r / k)^2 / 2``,
the ion-acoustic saturation used by Lafleur, Baalrud & Chabert 2016) and `FixedLevel`
(``e |phi| / T_e = C``). `QuasilinearTransport.weighting` says how the modes add up:
``"fastest"`` takes the fastest-growing mode of the grid alone, ``"growth"`` averages the
single-mode ``nu_ano`` over the unstable cells with weights ``gamma_k / sum gamma``; both
converge as the grid is refined, unlike a plain sum over the cells.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol

import numpy as np
import xarray as xr
from methodcard import method
from plasma_params.units import convert_units, unit_field
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from plasmacoll.datasets import variable

from fluidplasma.dispersion import XENON_MASS, CyclotronDispersion, DriftPlasma
from fluidplasma.dispersion.cyclotron import GROWTH_THRESHOLD

if TYPE_CHECKING:  # pragma: no cover
    from fluidplasma.hall import ElectronContext

__all__ = [
    "FixedLevel",
    "IonTrapping",
    "MixingLength",
    "QuasilinearClosure",
    "QuasilinearTransport",
    "Saturation",
    "anomalous_profile",
    "mode_force",
]

E = ELEMENTARY_CHARGE


class Saturation(Protocol):
    """A saturation rule: the amplitude ``|delta phi|`` (V) of the mode ``(k, omega)``."""

    def potential(
        self, plasma: DriftPlasma, k: tuple[float, float, float], omega: complex
    ) -> float:
        """``|delta phi|`` (V) of the mode ``k = (k_x, k_y, k_z)`` (1/m) at ``omega`` (rad/s)."""
        ...  # pragma: no cover


@dataclass(frozen=True)
class MixingLength:
    """``k_perp^2 |delta phi| / B = C gamma``: the ``E x B`` eddy turns over at the growth rate.

    Attributes:
        constant: ``C``.
    """

    constant: float = 1.0

    def potential(
        self, plasma: DriftPlasma, k: tuple[float, float, float], omega: complex
    ) -> float:
        """``|delta phi| = C gamma B / k_perp^2`` (V)."""
        k_perp2 = k[0] ** 2 + k[1] ** 2
        return self.constant * max(np.imag(omega), 0.0) * plasma.b_field / k_perp2


@dataclass(frozen=True)
class IonTrapping:
    """``e |delta phi| = C M (omega_r - k . v_i)^2 / (2 k^2)``: ions trapped in the wave.

    The potential well that reflects ions moving at the phase speed in the ion frame; the
    ion-acoustic saturation of Lafleur, Baalrud & Chabert (2016).

    Attributes:
        constant: ``C``.
    """

    constant: float = 1.0

    def potential(
        self, plasma: DriftPlasma, k: tuple[float, float, float], omega: complex
    ) -> float:
        """``|delta phi|`` (V)."""
        k2 = k[0] ** 2 + k[1] ** 2 + k[2] ** 2
        doppler = np.real(omega) - k[0] * plasma.ion_flow[0] - k[1] * plasma.ion_flow[1]
        return self.constant * plasma.ion_mass * doppler**2 / (2.0 * E * k2)


@dataclass(frozen=True)
class FixedLevel:
    """``e |delta phi| / T_e = C``, the same level for every mode (for calibration).

    Attributes:
        constant: ``C``.
    """

    constant: float = 0.01

    def potential(
        self, plasma: DriftPlasma, k: tuple[float, float, float], omega: complex
    ) -> float:
        """``|delta phi| = C T_e`` (V, ``T_e`` in eV)."""
        del k, omega
        return self.constant * plasma.electron_temperature


def mode_force(
    plasma: DriftPlasma,
    k: tuple[float, float, float],
    omega: complex,
    potential: float,
) -> float:
    """``<delta n_e delta E_y>`` of one mode (m^-3 V/m): the electron force is ``-e`` times it.

    Args:
        plasma: The local state.
        k: ``(k_x, k_y, k_z)`` (1/m).
        omega: The complex frequency of the mode (rad/s), where ``chi_e`` is evaluated.
        potential: ``|delta phi|`` (V).

    Returns:
        ``-(k_y n / 2 T_e) |delta phi|^2 Im[(k lambda_De)^2 chi_e(k, omega)]``.
    """
    kx, ky, kz = k
    term = CyclotronDispersion(plasma).electron_term(omega, ky, kz, kx)
    return float(
        -0.5
        * ky
        * plasma.density
        * potential**2
        / plasma.electron_temperature
        * np.imag(term)
    )


@method(
    equations={
        "force": r"\langle\delta n\,\delta E_y\rangle_{\mathbf k} = -\frac{\varepsilon_0 k^2 k_y}{2e}|\delta\phi_{\mathbf k}|^2\,\mathrm{Im}\,\chi_e(\mathbf k, \omega_{\mathbf k}), \qquad \omega_{\mathbf k} \text{ complex}",
        "collision_frequency": r"\nu_\mathrm{ano} = \frac{e\langle\delta n\,\delta E_y\rangle}{m_e n V_d}, \qquad \Gamma_x = \frac{\langle\delta n\,\delta E_y\rangle}{B} = \frac{n\nu_\mathrm{ano}V_d}{\omega_{ce}}",
        "weighting": r"\nu_\mathrm{ano} = \nu_{\mathbf k^*}\ (\text{fastest}) \quad\text{or}\quad \sum_{\gamma_{\mathbf k} > 0}\frac{\gamma_{\mathbf k}}{\sum\gamma}\,\nu_{\mathbf k}\ (\text{growth})",
        "mixing_length": r"k_\perp^2|\delta\phi|/B = C\gamma",
        "ion_trapping": r"e|\delta\phi| = C M (\omega_r - \mathbf k\cdot\mathbf v_i)^2/(2k^2)",
        "fixed_level": r"e|\delta\phi|/T_e = C",
    },
    assumptions=(
        r"quasilinear: the linear eigenmodes of `CyclotronDispersion` with saturated amplitudes, no mode coupling; a local, uniform plasma",
        r"$\chi_e$ at the complex $\omega$ of the mode, so $\mathrm{Im}\,\chi_e = -\mathrm{Im}\,\chi_i$ (the electrons' friction is the ions' momentum gain)",
        r"the wave grid in units of $\omega_{ce}/V_d$ (the cyclotron resonances) along $y$, $k_z = $ ratio $\times k_y$; cells beyond $k_y\lambda_{De} = 3$ dropped",
        r"one free constant per saturation rule, to calibrate on PIC",
    ),
    references=(
        "[Lafleur, Baalrud & Chabert, Phys. Plasmas 23, 053503 (2016)](https://doi.org/10.1063/1.4948496)",
        "[Davidson & Krall, Nucl. Fusion 17, 1313 (1977)](https://doi.org/10.1088/0029-5515/17/6/017)",
    ),
    components=(CyclotronDispersion,),
)
@dataclass(frozen=True)
class QuasilinearTransport:
    """``nu_ano`` of a local state from its ECDI/MTSI spectrum and a saturation rule.

    Attributes:
        saturation: The amplitude rule (`IonTrapping`, `MixingLength` or `FixedLevel`).
        harmonics: The ``k_y`` grid in units of ``omega_ce / V_d`` (``k_y V_d / omega_ce``),
            uniform for the refinement of the fastest mode. The growth peaks sharply at
            the upper edge of each band ``k_y V_d / omega_ce in (n, n + 0.3)``, where
            ``omega_r`` changes fast: ``nu_ano`` converges to a few % with steps of 0.01.
        kz_ratio: The ``k_z / k_y`` of the grid rows (``0``: the ECDI band, fastest to
            compute; small ratios ``~ sqrt(m_e / M)`` reach the MTSI).
        kx: ``k_x`` (1/m), for an ion flow along ``x``.
        weighting: ``"fastest"`` (the fastest-growing mode) or ``"growth"`` (the
            ``gamma``-weighted average over the unstable cells).
        max_debye: Cells with ``k_y lambda_De`` above it are dropped (Debye-shielded).
        max_potential: The cap on ``e |delta phi| / T_e`` of every rule: beyond it the
            electrons are trapped and the quasilinear picture fails (``inf`` for none).
    """

    saturation: Saturation = field(default_factory=IonTrapping)
    harmonics: np.ndarray = field(default_factory=lambda: np.arange(0.02, 4.5, 0.01))
    kz_ratio: tuple[float, ...] = (0.0,)
    kx: float = unit_field("1 / m", 0.0)
    weighting: str = "fastest"
    max_debye: float = 3.0
    max_potential: float = 1.0

    def __post_init__(self) -> None:
        """Convert the units and check the settings."""
        convert_units(self)
        if self.weighting not in ("fastest", "growth"):
            raise ValueError("weighting is 'fastest' or 'growth'")

    def _grid(self, plasma: DriftPlasma) -> tuple[np.ndarray, np.ndarray]:
        """The ``k_y`` (1/m) and ``k_z / k_y`` of the grid for this state."""
        ky = (
            np.asarray(self.harmonics, dtype=float)
            * plasma.omega_ce
            / abs(plasma.drift_velocity)
        )
        ky = ky[ky * plasma.debye_length <= self.max_debye]
        return ky, np.asarray(self.kz_ratio, dtype=float)

    def _saturated(
        self, plasma: DriftPlasma, k: tuple[float, float, float], omega: complex
    ) -> tuple[float, float]:
        """``(|delta phi|, <delta n delta E_y>)`` of one mode, the rule capped."""
        potential = min(
            self.saturation.potential(plasma, k, omega),
            self.max_potential * plasma.electron_temperature,
        )
        return potential, mode_force(plasma, k, omega, potential)

    def modes(self, plasma: DriftPlasma) -> xr.Dataset:
        """The fastest growing root, amplitude and friction of every grid cell.

        Args:
            plasma: The local state, ``V_d != 0``.

        Returns:
            On ``(kz_ratio, ky)``: ``frequency``, ``growth_rate``, ``potential``
            (``|delta phi|``, V), ``force`` (``<delta n delta E_y>``) and
            ``collision_frequency`` (the single-mode ``nu_ano``), ``nan`` where no root
            grows faster than ``GROWTH_THRESHOLD omega_pi``.
        """
        ky, ratios = self._grid(plasma)
        relation = CyclotronDispersion(plasma)
        shape = (ratios.size, ky.size)
        omega = np.full(shape, complex(np.nan, np.nan))
        potential = np.full(shape, np.nan)
        force = np.full(shape, np.nan)
        threshold = GROWTH_THRESHOLD * plasma.omega_pi
        for i, ratio in enumerate(ratios):
            for j, kyj in enumerate(ky):
                k = (self.kx, float(kyj), float(ratio * kyj))
                w = relation.fastest(k[1], k[2], k[0])
                if not w.imag > threshold:
                    continue
                omega[i, j] = w
                potential[i, j], force[i, j] = self._saturated(plasma, k, w)
        nu = E * force / (ELECTRON_MASS * plasma.density * plasma.drift_velocity)
        dims = ("kz_ratio", "ky")
        return xr.Dataset(
            {
                "frequency": variable(dims, np.real(omega), "omega_r", "rad/s"),
                "growth_rate": variable(dims, np.imag(omega), "gamma", "1/s"),
                "potential": variable(dims, potential, "|delta phi|", "V"),
                "force": variable(dims, force, "<delta n delta E_y>", "V m^-4"),
                "collision_frequency": variable(dims, nu, "single-mode nu_ano", "1/s"),
            },
            coords={
                "ky": variable("ky", ky, "k_y", "1/m"),
                "kz_ratio": variable("kz_ratio", ratios, "k_z / k_y"),
            },
        )

    def evaluate(self, plasma: DriftPlasma) -> dict[str, float]:
        """``nu_ano`` of a local state and the mode(s) that set it.

        Args:
            plasma: The local state.

        Returns:
            ``collision_frequency`` (``nu_ano``, 1/s), ``bohm_coefficient``
            (``nu_ano / omega_ce``), ``electron_flux`` (``Gamma_x``, m^-2 s^-1, toward the
            anode for ``nu_ano > 0``), and the fastest mode's ``ky``, ``kz`` (1/m),
            ``growth_rate``, ``frequency`` and ``potential`` (V); zeros and ``nan`` when
            nothing grows (``V_d = 0`` included).
        """
        empty = {
            "collision_frequency": 0.0,
            "bohm_coefficient": 0.0,
            "electron_flux": 0.0,
            "ky": np.nan,
            "kz": np.nan,
            "growth_rate": np.nan,
            "frequency": np.nan,
            "potential": np.nan,
        }
        if plasma.drift_velocity == 0.0:
            return empty
        if plasma.drift_velocity < 0.0:  # the mirror image: k_y -> -k_y
            plasma = replace(
                plasma,
                drift_velocity=-plasma.drift_velocity,
                ion_flow=(plasma.ion_flow[0], -plasma.ion_flow[1]),
            )
        data = self.modes(plasma)
        growth = data["growth_rate"].values
        if not np.isfinite(growth).any():
            return empty
        i, j = np.unravel_index(np.nanargmax(growth), growth.shape)
        kyv = data["ky"].values
        ratio = float(data["kz_ratio"].values[i])
        omega = complex(data["frequency"].values[i, j] + 1j * growth[i, j])
        potential = float(data["potential"].values[i, j])
        force = float(data["force"].values[i, j])
        ky = float(kyv[j])
        if self.weighting == "growth":
            weight = np.where(np.isfinite(growth), growth, 0.0)
            force = float(np.nansum(weight * data["force"].values) / weight.sum())
        elif 0 < j < kyv.size - 1 and np.isfinite(growth[i, j - 1 : j + 2]).all():
            # the peak of a parabola through the three cells around the fastest one
            g0, g1, g2 = growth[i, j - 1 : j + 2]
            step = 0.5 * (g0 - g2) / (g0 - 2 * g1 + g2) * (kyv[j + 1] - kyv[j])
            k = (self.kx, ky + step, ratio * (ky + step))
            refined = CyclotronDispersion(plasma).solve(omega, k[1], k[2], k[0])
            if np.isfinite(refined) and refined.imag > np.imag(omega):
                ky, omega = k[1], refined
                potential, force = self._saturated(plasma, k, omega)
        nu = E * force / (ELECTRON_MASS * plasma.density * plasma.drift_velocity)
        return {
            "collision_frequency": nu,
            "bohm_coefficient": nu / plasma.omega_ce,
            "electron_flux": force / plasma.b_field,
            "ky": ky,
            "kz": ratio * ky,
            "growth_rate": np.imag(omega),
            "frequency": np.real(omega),
            "potential": potential,
        }

    def collision_frequency(self, plasma: DriftPlasma) -> float:
        """``nu_ano`` (1/s) of a local state (`evaluate`)."""
        return self.evaluate(plasma)["collision_frequency"]


def anomalous_profile(
    profile: xr.Dataset,
    model: QuasilinearTransport | None = None,
    ion_mass: float = XENON_MASS,
    ion_temperature: float = 0.0,
) -> xr.Dataset:
    """``nu_ano`` along 1D profiles.

    Args:
        profile: A dataset of one dimension with ``density`` (m^-3), ``b_field`` (T),
            ``electron_temperature`` (eV) and ``e_field`` (V/m, ``V_d = |E| / B``), and
            optionally ``ion_flow`` (m/s, along ``x``: across ``B``, toward the anode).
        model: The transport model; `QuasilinearTransport()` if None.
        ion_mass: ``M`` (kg).
        ion_temperature: ``T_i`` (eV).

    Returns:
        On the profile's dimension: ``collision_frequency``, ``bohm_coefficient``,
        ``electron_flux``, and the fastest mode's ``ky``, ``kz``, ``growth_rate``,
        ``frequency`` and ``potential``.
    """
    model = QuasilinearTransport() if model is None else model
    (dim,) = profile["density"].dims
    flow = profile["ion_flow"].values if "ion_flow" in profile else None
    rows = []
    for i in range(profile.sizes[dim]):
        b = float(profile["b_field"].values[i])
        plasma = DriftPlasma(
            density=float(profile["density"].values[i]),
            b_field=b,
            electron_temperature=float(profile["electron_temperature"].values[i]),
            drift_velocity=abs(float(profile["e_field"].values[i])) / b,
            ion_mass=ion_mass,
            ion_temperature=ion_temperature,
            ion_flow=(0.0 if flow is None else float(flow[i]), 0.0),
        )
        rows.append(model.evaluate(plasma))
    units = {
        "collision_frequency": ("nu_ano", "1/s"),
        "bohm_coefficient": ("nu_ano / omega_ce", ""),
        "electron_flux": ("Gamma_x", "m^-2 s^-1"),
        "ky": ("k_y of the fastest mode", "1/m"),
        "kz": ("k_z of the fastest mode", "1/m"),
        "growth_rate": ("gamma of the fastest mode", "1/s"),
        "frequency": ("omega_r of the fastest mode", "rad/s"),
        "potential": ("|delta phi| of the fastest mode", "V"),
    }
    data = {
        name: variable(dim, [row[name] for row in rows], *meta)
        for name, meta in units.items()
    }
    return xr.Dataset(data, coords={dim: profile[dim]} if dim in profile.coords else {})


@dataclass(frozen=True)
class QuasilinearClosure:
    """`QuasilinearTransport` as a `fluidplasma.hall` closure (``nu_ano`` on the cells).

    `fluidplasma.hall.ElectronContext` has no electric field, so it is a given profile:
    ``e_field(z)`` (V/m), for instance interpolated from an earlier run. Each call solves
    the dispersion relation on the whole ``k`` grid in every cell (about 4 s a cell with
    the default ECDI grid), so it suits evaluating a profile or a slow outer iteration,
    not every time step.

    Attributes:
        model: The transport model.
        e_field: ``E(z)`` (V/m) on the cell centres; ``V_d = |E| / B``.
        ion_mass: ``M`` (kg).
        ion_temperature: ``T_i`` (eV).
        floor: The smallest ``nu_ano / omega_ce`` returned (a classical floor), 0 by default.
    """

    model: QuasilinearTransport
    e_field: Callable[[np.ndarray], np.ndarray]
    ion_mass: float = XENON_MASS
    ion_temperature: float = 0.0
    floor: float = 0.0

    def __call__(self, context: ElectronContext) -> np.ndarray:
        """``nu_ano`` on the cells (1/s); the ion axial velocity is the flow along ``-x``."""
        e_field = np.broadcast_to(
            np.asarray(self.e_field(context.z), float), context.z.shape
        )
        nu = np.zeros(context.z.shape)
        for i in range(context.z.size):
            b = float(context.magnetic_field[i])
            wce = E * b / ELECTRON_MASS
            if b <= 0.0 or context.density[i] <= 0.0:
                continue
            plasma = DriftPlasma(
                density=float(context.density[i]),
                b_field=b,
                electron_temperature=float(context.electron_temperature[i]),
                drift_velocity=abs(float(e_field[i])) / b,
                ion_mass=self.ion_mass,
                ion_temperature=self.ion_temperature,
                ion_flow=(-float(context.ion_velocity[i]), 0.0),
            )
            nu[i] = max(self.model.collision_frequency(plasma), self.floor * wce)
        return nu
