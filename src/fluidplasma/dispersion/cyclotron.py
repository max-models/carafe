"""Kinetic dispersion of the electron-cyclotron drift and modified two-stream instabilities.

The electrostatic dispersion relation ``1 + chi_e + chi_i = 0`` of a uniform plasma in a
uniform field ``B z``: Maxwellian electrons, magnetised and drifting at ``V_d`` along ``y``
(the ``E x B`` drift), and unmagnetised Maxwellian ions, at rest or with a flow
``(v_x, v_y)``. It has two drift-driven branches of the ``E x B`` discharges:

- the **electron-cyclotron drift instability** (ECDI) at ``k_z = 0``: the Doppler-shifted
  electron Bernstein modes ``omega - k_y V_d = -n omega_ce`` couple to the ion-acoustic
  mode near ``k_y V_d ~ n omega_ce``, with growth of the order of ``omega_pi``; at larger
  ``k_z`` the cyclotron resonances overlap and the branch becomes the ion-acoustic
  instability driven by the drift (Lafleur, Baalrud & Chabert 2016);
- the **modified two-stream instability** (MTSI) at small ``k_z / k``, long wavelengths and
  frequencies of the order of the lower-hybrid one, where the electrons respond as a cold
  magnetised fluid along ``B`` and the ions as an unmagnetised one.

Geometry and signs follow `fluidplasma.dispersion`: ``x`` across ``B`` (toward the anode),
``y`` along ``E x B``, ``z`` along ``B``; perturbations ``exp(i k . r - i omega t)``, so
``Im omega > 0`` grows. ``omega`` is in the frame where the ions are at rest when their
flow is zero (in general, the frame of the ``E x B``-free ions with the flow given). The
susceptibilities, with ``omega' = omega - k_y V_d``, ``b = k_perp^2 rho_e^2``,
``rho_e = v_te / omega_ce``, ``v_te = sqrt(T_e / m_e)`` and ``Gamma_n = I_n(b) e^{-b}``:

- ``chi_e = [1 + sum_n Gamma_n zeta_0 Z(zeta_n)] / (k lambda_De)^2``,
  ``zeta_n = (omega' - n omega_ce) / (sqrt(2) |k_z| v_te)``, and at ``k_z = 0``
  ``chi_e = [1 - sum_n Gamma_n omega' / (omega' - n omega_ce)] / (k lambda_De)^2``;
- ``chi_i = [1 + zeta_i Z(zeta_i)] / (k lambda_Di)^2``,
  ``zeta_i = (omega - k . v_i) / (sqrt(2) k v_ti)``, and for cold ions
  ``chi_i = -omega_pi^2 / (omega - k . v_i)^2``.

`CyclotronDispersion.residual` is ``(k lambda_De)^2 (1 + chi_e + chi_i)``, finite as
``T_e`` or ``k`` change; `CyclotronDispersion.solve` polishes a root from a guess,
`CyclotronDispersion.roots` finds the roots in a box of the complex plane,
`CyclotronDispersion.scan` follows a branch over ``k_y`` (and ``k_z``) and
`CyclotronDispersion.spectrum` maps the fastest-growing root over a ``(k_z, k_y)`` grid.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import xarray as xr
from methodcard import method
from plasma_params.units import convert_units, unit_field, unit_metadata
from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE
from plasmacoll.datasets import variable
from scipy.special import ive

from fluidplasma.dispersion import (
    EPSILON_0,
    _asymptotic_tail,
    plasma_dispersion_function,
)

__all__ = [
    "XENON_MASS",
    "CyclotronDispersion",
    "DriftPlasma",
    "harmonic_count",
    "one_plus_zeta_z",
]

E = ELEMENTARY_CHARGE
ARGON_MASS = 39.948 * ATOMIC_MASS - ELECTRON_MASS
XENON_MASS = 131.293 * ATOMIC_MASS - ELECTRON_MASS

#: The harmonic sum keeps ``|n| <= N``, ``N`` the first order past ``b`` with
#: ``Gamma_N(b) (1 + |omega'| / omega_ce) < HARMONIC_TOLERANCE``.
HARMONIC_TOLERANCE = 1e-14

#: `CyclotronDispersion.spectrum` counts a root as growing above ``GROWTH_THRESHOLD omega_pi``.
GROWTH_THRESHOLD = 1e-6


@dataclass(frozen=True)
class DriftPlasma:
    """A uniform plasma with drifting magnetised electrons and unmagnetised ions.

    Attributes:
        density: ``n_e = n_i`` (m^-3).
        b_field: ``B`` along ``z`` (T).
        electron_temperature: ``T_e`` (eV).
        drift_velocity: ``V_d``, the electron drift along ``+y`` relative to the frame of
            ``omega`` (m/s); ``-E_0 / B`` for the ``E x B`` drift (`from_fields`).
        ion_mass: ``M`` (kg).
        ion_temperature: ``T_i`` (eV); 0 for cold ions.
        ion_flow: The ion flow ``(v_x, v_y)`` (m/s), the Doppler shift ``k . v_i``.

    Each setting also takes an astropy Quantity or a string such as ``"20 mT"``.
    """

    density: float = field(metadata=unit_metadata("m^-3"))
    b_field: float = field(metadata=unit_metadata("T"))
    electron_temperature: float = field(metadata=unit_metadata("eV"))
    drift_velocity: float = field(metadata=unit_metadata("m / s"))
    ion_mass: float = unit_field("kg", ARGON_MASS)
    ion_temperature: float = unit_field("eV", 0.0)
    ion_flow: tuple[float, float] = unit_field("m / s", (0.0, 0.0))

    def __post_init__(self) -> None:
        """Convert the units and check the state."""
        convert_units(self)
        if self.density <= 0.0 or self.b_field <= 0.0:
            raise ValueError("need density > 0 and b_field > 0")
        if self.electron_temperature <= 0.0 or self.ion_temperature < 0.0:
            raise ValueError("need electron_temperature > 0 and ion_temperature >= 0")

    @classmethod
    def from_fields(
        cls, e_field: float, b_field: float, **settings: Any
    ) -> DriftPlasma:
        """The state with the ``E x B`` drift ``V_d = -E_0 / B`` of a field ``E_0`` along ``x``.

        Args:
            e_field: ``E_0`` (V/m), signed along ``x`` as in `fluidplasma.dispersion.Plasma`
                (``E_0 < 0`` drifts the electrons along ``+y``).
            b_field: ``B`` (T).
            **settings: The other fields of `DriftPlasma`.

        Returns:
            The state.
        """
        return cls(b_field=b_field, drift_velocity=-e_field / b_field, **settings)

    @property
    def omega_ce(self) -> float:
        """Electron cyclotron frequency (rad/s)."""
        return E * self.b_field / ELECTRON_MASS

    @property
    def omega_pe(self) -> float:
        """Electron plasma frequency (rad/s)."""
        return float(np.sqrt(self.density * E**2 / (EPSILON_0 * ELECTRON_MASS)))

    @property
    def omega_pi(self) -> float:
        """Ion plasma frequency (rad/s)."""
        return float(np.sqrt(self.density * E**2 / (EPSILON_0 * self.ion_mass)))

    @property
    def debye_length(self) -> float:
        """Electron Debye length ``lambda_De`` (m)."""
        return float(
            np.sqrt(EPSILON_0 * self.electron_temperature / (self.density * E))
        )

    @property
    def thermal_speed(self) -> float:
        """Electron thermal speed ``v_te = sqrt(T_e / m_e)`` (m/s)."""
        return float(np.sqrt(self.electron_temperature * E / ELECTRON_MASS))

    @property
    def larmor_radius(self) -> float:
        """Electron Larmor radius ``rho_e = v_te / omega_ce`` (m)."""
        return self.thermal_speed / self.omega_ce

    @property
    def sound_speed(self) -> float:
        """Ion sound speed ``c_s = sqrt(T_e / M)`` (m/s)."""
        return float(np.sqrt(self.electron_temperature * E / self.ion_mass))

    @property
    def lower_hybrid_frequency(self) -> float:
        """``omega_LH = omega_pi / sqrt(1 + omega_pe^2 / omega_ce^2)`` (rad/s)."""
        return self.omega_pi / float(
            np.sqrt(1.0 + (self.omega_pe / self.omega_ce) ** 2)
        )


def one_plus_zeta_z(zeta: Any) -> Any:
    """``1 + zeta Z(zeta)``, without the cancellation of its two terms at large ``|zeta|``.

    Beyond ``|zeta| = 30`` it is the asymptotic series ``-sum_{j=1}^{4} (2j - 1)!! /
    (2 zeta^2)^j`` (as in `plasma_dispersion_function`); below, ``1 + zeta Z`` loses at most
    a factor ``2 zeta^2 < 1800`` to the cancellation.

    Args:
        zeta: The argument, scalar or array.

    Returns:
        ``1 + zeta Z(zeta)``.
    """
    zeta = np.asarray(zeta, dtype=complex)
    large = np.abs(zeta) > 30.0
    small, big = np.where(large, 0.0, zeta), np.where(large, zeta, 1.0)
    near = 1.0 + small * plasma_dispersion_function(small)
    return np.where(large, -_asymptotic_tail(big), near)


def harmonic_count(b: float, omega_shift: float = 0.0) -> int:
    """The order ``N`` at which the harmonic sum ``sum_{|n| <= N}`` is cut.

    The terms are bounded by ``Gamma_n(b) (1 + |omega'| / omega_ce)`` away from their
    poles (``|zeta_0 Z(zeta_n)| <= |omega'| / |omega' - n omega_ce|`` for large
    ``zeta_n``), and ``Gamma_n`` falls monotonically past ``n = 0``, so the sum stops at the
    first ``N`` with ``Gamma_N(b) (1 + |omega'| / omega_ce) < HARMONIC_TOLERANCE``. A pole
    beyond ``N`` matters only within ``Gamma_n |omega'|`` of it.

    Args:
        b: ``k_perp^2 rho_e^2``.
        omega_shift: The largest ``|omega'| / omega_ce`` the sum is evaluated at.

    Returns:
        ``N`` (at least 1).
    """
    top = int(np.ceil(b + 12.0 * np.sqrt(b) + 40.0))
    gamma = ive(np.arange(top + 1), b) * (1.0 + abs(omega_shift))
    small = np.nonzero(gamma < HARMONIC_TOLERANCE)[0]
    return max(1, int(small[0]) if small.size else top)


def _omega_dataset(
    omega: np.ndarray, ky: np.ndarray, kz: np.ndarray, kx: float
) -> xr.Dataset:
    """``frequency`` and ``growth_rate`` on ``(kz, ky)``, with the fastest mode as attributes."""
    growth = np.imag(omega)
    attrs: dict[str, float] = {"kx": float(kx)}
    if np.isfinite(growth).any():
        i, j = np.unravel_index(np.nanargmax(growth), growth.shape)
        attrs.update(
            fastest_ky=float(ky[j]),
            fastest_kz=float(kz[i]),
            fastest_growth_rate=float(growth[i, j]),
            fastest_frequency=float(np.real(omega[i, j])),
        )
    return xr.Dataset(
        {
            "frequency": variable(("kz", "ky"), np.real(omega), "omega_r", "rad/s"),
            "growth_rate": variable(("kz", "ky"), growth, "gamma", "1/s"),
        },
        coords={
            "ky": variable("ky", ky, "k_y", "1/m"),
            "kz": variable("kz", kz, "k_z", "1/m"),
        },
        attrs=attrs,
    )


@method(
    equations={
        "dispersion": r"(k\lambda_{De})^2\,\big[1 + \chi_e(\mathbf k, \omega) + \chi_i(\mathbf k, \omega)\big] = 0",
        "electrons": r"(k\lambda_{De})^2\chi_e = 1 + \sum_{n} \Gamma_n(b)\,\zeta_0\, Z(\zeta_n), \qquad \zeta_n = \frac{\omega - k_y V_d - n\omega_{ce}}{\sqrt2\,|k_z| v_{te}}, \qquad \Gamma_n = I_n(b)e^{-b},\ b = k_\perp^2\rho_e^2",
        "electrons_kz0": r"(k\lambda_{De})^2\chi_e = 1 - \sum_n \Gamma_n(b)\,\frac{\omega'}{\omega' - n\omega_{ce}}, \qquad \omega' = \omega - k_y V_d \quad (k_z = 0)",
        "ions": r"(k\lambda_{De})^2\chi_i = \frac{T_e}{T_i}\big[1 + \zeta_i Z(\zeta_i)\big], \qquad \zeta_i = \frac{\omega - \mathbf k\cdot\mathbf v_i}{\sqrt2\, k v_{ti}}; \qquad T_i \to 0:\ -\frac{k^2 c_s^2}{(\omega - \mathbf k\cdot\mathbf v_i)^2}",
        "truncation": r"|n| \le N, \qquad \Gamma_N(b)\,\big(1 + |\omega'|/\omega_{ce}\big) < 10^{-14}",
        "roots": r"\text{minima of } |D| \text{ on a grid in } \omega, \text{ then Newton (central-difference derivative)}",
    },
    assumptions=(
        r"uniform plasma and field, electrostatic perturbations $e^{i\mathbf k\cdot\mathbf r - i\omega t}$, $\mathrm{Im}\,\omega > 0$ grows",
        r"Maxwellian electrons magnetised in $B\hat z$ drifting at $V_d\hat y$ (their own frame is $E\times B$-free), no collisions",
        r"unmagnetised Maxwellian ions ($\omega \gg \omega_{ci}$, $k\rho_i \gg 1$), with a uniform flow $(v_x, v_y)$; cold ions as the limit $T_i \to 0$",
        r"the Landau contour: $Z$ is continued to $\mathrm{Im}\,\zeta < 0$ (`plasma_dispersion_function`), with $|k_z|$ in $\zeta_n$",
    ),
    references=(
        "[Ducrocq et al., Phys. Plasmas 13, 102111 (2006)](https://doi.org/10.1063/1.2359718)",
        "[Cavalier et al., Phys. Plasmas 20, 082107 (2013)](https://doi.org/10.1063/1.4817743)",
        "[Lafleur, Baalrud & Chabert, Phys. Plasmas 23, 053502 (2016)](https://doi.org/10.1063/1.4948495)",
        "[McBride et al., Phys. Fluids 15, 2367 (1972)](https://doi.org/10.1063/1.1693881)",
        "Stix, Waves in Plasmas (AIP, 1992), ch. 11",
    ),
    components=(plasma_dispersion_function,),
)
@dataclass(frozen=True)
class CyclotronDispersion:
    """The ECDI/MTSI dispersion relation of a `DriftPlasma`.

    Attributes:
        plasma: The uniform state.
        immobile_ions: Drop ``chi_i`` (the electron Bernstein waves alone).
    """

    plasma: DriftPlasma
    immobile_ions: bool = False

    def _shift(self, omega: Any, ky: float) -> Any:
        """``omega' = omega - k_y V_d``, the frequency in the electron frame."""
        return np.asarray(omega, dtype=complex) - ky * self.plasma.drift_velocity

    def electron_term(
        self, omega: Any, ky: float, kz: float = 0.0, kx: float = 0.0
    ) -> Any:
        """``(k lambda_De)^2 chi_e`` at ``omega`` (scalar or array).

        Args:
            omega: The complex frequency (rad/s).
            ky: ``k_y`` (1/m), along the drift.
            kz: ``k_z`` (1/m), along ``B``; 0 takes the exact ``k_z = 0`` form.
            kx: ``k_x`` (1/m).

        Returns:
            The electron term, of the shape of ``omega``.
        """
        p = self.plasma
        wce = p.omega_ce
        b = (kx**2 + ky**2) * p.larmor_radius**2
        shifted = self._shift(omega, ky)
        n_max = harmonic_count(b, float(np.max(np.abs(shifted.real))) / wce)
        n = np.arange(-n_max, n_max + 1)
        weight = ive(np.abs(n), b)
        w = shifted[..., None]
        if kz == 0.0:
            with np.errstate(divide="ignore", invalid="ignore"):
                terms = weight * w / (w - n * wce)
            result = 1.0 - terms.sum(axis=-1)
        else:
            # zeta_0 Z(zeta_n) = [1 + zeta_n Z(zeta_n)] - 1 + c_n Z(zeta_n), c_n = n omega_ce /
            # scale, and sum Gamma_n = 1: no cancellation of the 1 against zeta_0 Z(zeta_0)
            scale = np.sqrt(2.0) * abs(kz) * p.thermal_speed
            zeta = (w - n * wce) / scale
            terms = one_plus_zeta_z(zeta) + (
                n * wce / scale
            ) * plasma_dispersion_function(zeta)
            result = (1.0 - weight.sum()) + np.sum(weight * terms, axis=-1)
        return result if np.ndim(result) else complex(result)

    def ion_term(self, omega: Any, ky: float, kz: float = 0.0, kx: float = 0.0) -> Any:
        """``(k lambda_De)^2 chi_i`` at ``omega``; 0 for immobile ions.

        Args:
            omega: The complex frequency (rad/s).
            ky: ``k_y`` (1/m).
            kz: ``k_z`` (1/m).
            kx: ``k_x`` (1/m).

        Returns:
            The ion term, of the shape of ``omega``.
        """
        p = self.plasma
        omega = np.asarray(omega, dtype=complex)
        if self.immobile_ions:
            result = np.zeros_like(omega)
        else:
            k = np.sqrt(kx**2 + ky**2 + kz**2)
            doppler = omega - kx * p.ion_flow[0] - ky * p.ion_flow[1]
            if p.ion_temperature == 0.0:
                result = -((k * p.sound_speed) ** 2) / doppler**2
            else:
                vti = np.sqrt(p.ion_temperature * E / p.ion_mass)
                zeta = doppler / (np.sqrt(2.0) * k * vti)
                ratio = p.electron_temperature / p.ion_temperature
                result = ratio * one_plus_zeta_z(zeta)
        return result if np.ndim(result) else complex(result)

    def residual(self, omega: Any, ky: float, kz: float = 0.0, kx: float = 0.0) -> Any:
        """``(k lambda_De)^2 (1 + chi_e + chi_i)``; zero at a root.

        Args:
            omega: The complex frequency (rad/s), scalar or array.
            ky: ``k_y`` (1/m).
            kz: ``k_z`` (1/m).
            kx: ``k_x`` (1/m).

        Returns:
            The residual, of the shape of ``omega``.
        """
        k2 = (kx**2 + ky**2 + kz**2) * self.plasma.debye_length**2
        return (
            k2
            + self.electron_term(omega, ky, kz, kx)
            + self.ion_term(omega, ky, kz, kx)
        )

    def _newton(
        self, omega: np.ndarray, ky: float, kz: float, kx: float, tolerance: float
    ) -> np.ndarray:
        """Polish an array of guesses together; ``nan`` where Newton did not converge.

        A root is accepted when the Newton step falls below ``1e-11 |omega|`` and
        ``|residual| < tolerance`` relative to the size of its terms,
        ``(k lambda_De)^2 + |electron term| + |ion term|``.
        """
        omega = np.array(omega, dtype=complex, ndmin=1)
        scale = self.plasma.omega_pi + abs(ky * self.plasma.drift_velocity) * 1e-3
        done = np.zeros(omega.shape, dtype=bool)
        # the difference step shrinks with the Newton step, so that it never straddles a
        # pole of the k_z = 0 sum next to a root
        last = np.full(omega.shape, np.inf)
        with np.errstate(all="ignore"):
            for _ in range(80):
                active = ~done & np.isfinite(omega)
                if not active.any():
                    break
                w = omega[active]
                size = np.abs(w) + scale
                h = np.clip(1e-3 * last[active], 1e-13 * size, 1e-9 * size)
                r = self.residual(w, ky, kz, kx)
                dr = (
                    self.residual(w + h, ky, kz, kx) - self.residual(w - h, ky, kz, kx)
                ) / (2.0 * h)
                step = r / dr
                w = np.where(np.isfinite(step), w - step, np.nan)
                omega[active] = w
                last[active] = np.abs(step)
                done[active] = np.abs(step) < 1e-11 * (np.abs(w) + scale)
            w = np.where(done, omega, 0.0)
            electrons = self.electron_term(w, ky, kz, kx)
            ions = self.ion_term(w, ky, kz, kx)
            k2 = (kx**2 + ky**2 + kz**2) * self.plasma.debye_length**2
            size = k2 + np.abs(electrons) + np.abs(ions)
            ok = done & (np.abs(k2 + electrons + ions) < tolerance * size)
        return np.where(ok, omega, complex(np.nan, np.nan))

    def solve(
        self, guess: complex, ky: float, kz: float = 0.0, kx: float = 0.0
    ) -> complex:
        """The root nearest (by Newton's method) to ``guess``.

        Args:
            guess: The starting frequency (rad/s).
            ky: ``k_y`` (1/m).
            kz: ``k_z`` (1/m).
            kx: ``k_x`` (1/m).

        Returns:
            The root (rad/s), ``nan`` if Newton did not converge to a relative
            ``|residual| < 1e-9`` (see `_newton`).
        """
        return complex(self._newton(np.array([guess]), ky, kz, kx, 1e-9)[0])

    def default_box(
        self, ky: float, kz: float = 0.0, kx: float = 0.0
    ) -> tuple[tuple[float, float], tuple[float, float]]:
        """The search box of `roots`: the ion-scale frequencies, growing modes.

        ``Re omega`` within ``k . v_i +- 3 max(omega_pi, k c_s)`` and ``Im omega`` in
        ``(0, 3 omega_pi]``: the ECDI, ion-acoustic and MTSI roots of the ion frame.

        Args:
            ky: ``k_y`` (1/m).
            kz: ``k_z`` (1/m).
            kx: ``k_x`` (1/m).

        Returns:
            ``((re_min, re_max), (im_min, im_max))`` (rad/s).
        """
        p = self.plasma
        k = np.sqrt(kx**2 + ky**2 + kz**2)
        width = 3.0 * max(p.omega_pi, k * p.sound_speed)
        centre = kx * p.ion_flow[0] + ky * p.ion_flow[1]
        return (centre - width, centre + width), (1e-3 * p.omega_pi, 3.0 * p.omega_pi)

    def roots(
        self,
        ky: float,
        kz: float = 0.0,
        kx: float = 0.0,
        box: tuple[tuple[float, float], tuple[float, float]] | None = None,
        grid: tuple[int, int] = (121, 61),
    ) -> np.ndarray:
        """The roots in a box of the complex ``omega`` plane, fastest-growing first.

        The local minima of ``|residual|`` on a ``grid`` over the box are polished by
        Newton and deduplicated; roots that leave the box by more than its size are dropped.

        Args:
            ky: ``k_y`` (1/m).
            kz: ``k_z`` (1/m).
            kx: ``k_x`` (1/m).
            box: ``((re_min, re_max), (im_min, im_max))`` (rad/s); `default_box` if None.
            grid: The points along ``Re`` and ``Im``.

        Returns:
            The roots (rad/s), sorted by decreasing ``Im omega``.
        """
        (re0, re1), (im0, im1) = self.default_box(ky, kz, kx) if box is None else box
        w = (
            np.linspace(re0, re1, grid[0])[None, :]
            + 1j * np.linspace(im0, im1, grid[1])[:, None]
        )
        with np.errstate(all="ignore"):
            r = np.abs(self.residual(w, ky, kz, kx))
        r = np.where(np.isfinite(r), r, np.inf)
        padded = np.pad(r, 1, constant_values=np.inf)
        local = np.ones_like(r, dtype=bool)
        for di in (-1, 0, 1):
            for dj in (-1, 0, 1):
                if di or dj:
                    shifted = padded[
                        1 + di : 1 + di + r.shape[0], 1 + dj : 1 + dj + r.shape[1]
                    ]
                    local &= r <= shifted
        found = self._newton(w[local], ky, kz, kx, 1e-9)
        size = max(re1 - re0, im1 - im0)
        inside = (
            np.isfinite(found)
            & (np.real(found) > re0 - size)
            & (np.real(found) < re1 + size)
            & (np.imag(found) > im0 - size)
            & (np.imag(found) < im1 + size)
        )
        unique: list[complex] = []
        for root in sorted(found[inside], key=lambda o: -o.imag):
            if all(abs(root - u) > 1e-6 * (abs(u) + size) for u in unique):
                unique.append(complex(root))
        return np.array(unique, dtype=complex)

    def fastest(
        self,
        ky: float,
        kz: float = 0.0,
        kx: float = 0.0,
        box: tuple[tuple[float, float], tuple[float, float]] | None = None,
    ) -> complex:
        """The fastest-growing root in the box at one ``k``; ``nan`` if there is none.

        Args:
            ky: ``k_y`` (1/m).
            kz: ``k_z`` (1/m).
            kx: ``k_x`` (1/m).
            box: As in `roots`.

        Returns:
            The root (rad/s).
        """
        found = self.roots(ky, kz, kx, box)
        return complex(found[0]) if found.size else complex(np.nan, np.nan)

    def scan(
        self,
        ky: np.ndarray,
        kz: float | np.ndarray = 0.0,
        kx: float = 0.0,
        guess: complex | None = None,
    ) -> xr.Dataset:
        """Follow one branch over ``k_y`` (and ``k_z``).

        Each ``k_y`` starts Newton from the root of the previous one; the first from
        ``guess``, or, without one, from the fastest root of `roots`. With an array of
        ``k_z``, each row starts from the first root of the previous row.

        Args:
            ky: ``k_y`` (1/m), in the order the branch is followed.
            kz: ``k_z`` (1/m), a number or an array.
            kx: ``k_x`` (1/m).
            guess: The root to start from (rad/s).

        Returns:
            ``frequency`` (``omega_r``, rad/s) and ``growth_rate`` (``gamma``, 1/s) on
            ``(kz, ky)``, ``nan`` where the branch was lost.
        """
        ky = np.atleast_1d(np.asarray(ky, dtype=float))
        kzs = np.atleast_1d(np.asarray(kz, dtype=float))
        omega = np.full((kzs.size, ky.size), complex(np.nan, np.nan))
        row_start = guess
        for i, kzi in enumerate(kzs):
            previous = row_start
            for j, kyj in enumerate(ky):
                if previous is None or not np.isfinite(previous):
                    root = self.fastest(float(kyj), float(kzi), kx)
                else:
                    root = self.solve(previous, float(kyj), float(kzi), kx)
                omega[i, j] = root
                previous = root if np.isfinite(root) else previous
                if j == 0:
                    row_start = root if np.isfinite(root) else row_start
        data = _omega_dataset(omega, ky, kzs, kx)
        return data if np.ndim(kz) else data.isel(kz=0)

    def spectrum(
        self,
        ky: np.ndarray,
        kz: float | np.ndarray = 0.0,
        kx: float = 0.0,
    ) -> xr.Dataset:
        """The fastest-growing root of `roots` at every ``(k_z, k_y)`` of a grid.

        Args:
            ky: ``k_y`` (1/m).
            kz: ``k_z`` (1/m), a number or an array.
            kx: ``k_x`` (1/m).

        Returns:
            ``frequency`` and ``growth_rate`` on ``(kz, ky)`` (``nan`` where no root grows
            faster than ``GROWTH_THRESHOLD omega_pi``); the attributes ``fastest_ky``, ``fastest_kz`` (1/m) and
            ``fastest_growth_rate`` (1/s), ``fastest_frequency`` (rad/s) of the fastest mode.
        """
        ky = np.atleast_1d(np.asarray(ky, dtype=float))
        kzs = np.atleast_1d(np.asarray(kz, dtype=float))
        omega = np.array(
            [[self.fastest(float(a), float(c), kx) for a in ky] for c in kzs]
        )
        # the neutral roots Newton reaches from the box are not growing modes
        omega[~(np.imag(omega) > GROWTH_THRESHOLD * self.plasma.omega_pi)] = complex(
            np.nan, np.nan
        )
        return _omega_dataset(omega, ky, kzs, kx)

    def fastest_mode(
        self, ky: np.ndarray, kz: float | np.ndarray = 0.0, kx: float = 0.0
    ) -> tuple[float, float, complex]:
        """The fastest-growing mode over a ``(k_y, k_z)`` box, refined by a parabola in ``k_y``.

        Args:
            ky: The ``k_y`` grid (1/m), uniform.
            kz: The ``k_z`` grid (1/m).
            kx: ``k_x`` (1/m).

        Returns:
            ``(k_y, k_z, omega)`` of the fastest root; ``nan`` if none grows.
        """
        data = self.spectrum(ky, kz, kx)
        growth = data["growth_rate"].values
        if not np.isfinite(growth).any():
            return np.nan, np.nan, complex(np.nan, np.nan)
        i, j = np.unravel_index(np.nanargmax(growth), growth.shape)
        kyv, kzv = data["ky"].values, data["kz"].values
        best_ky = float(kyv[j])
        omega = complex(data["frequency"].values[i, j] + 1j * growth[i, j])
        if 0 < j < kyv.size - 1 and np.isfinite(growth[i, j - 1 : j + 2]).all():
            g0, g1, g2 = growth[i, j - 1 : j + 2]
            curvature = g0 - 2 * g1 + g2
            if curvature < 0:
                step = 0.5 * (g0 - g2) / curvature * (kyv[j + 1] - kyv[j])
                refined = self.solve(omega, best_ky + step, float(kzv[i]), kx)
                if np.isfinite(refined) and refined.imag > np.imag(omega):
                    best_ky, omega = best_ky + step, refined
        return best_ky, float(kzv[i]), omega
