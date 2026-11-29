"""The NumPy version of the ``gas_sweep`` kernel, run when Pyccel is unavailable.

Same arguments and arithmetic as ``gas_sweep_pyccel.py`` (see there), vectorized over
the block with `carafe.limiters`.
"""

from __future__ import annotations

import numpy as np

from carafe.kernels.mhd_sweep import LIMITER_CODES
from carafe.limiters import LIMITERS


def _hllc(left: np.ndarray, right: np.ndarray, gamma: float) -> np.ndarray:
    """The HLLC flux between states in normal form, ``(6, ...)``."""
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


def gas_sweep(q: np.ndarray, limiter: int, gamma: float, flux: np.ndarray) -> None:
    """Write the face fluxes of the lines of ``q`` to ``flux``."""
    limit = LIMITERS[LIMITER_CODES[limiter]]
    slope = limit(q[:, 1:-1] - q[:, :-2], q[:, 2:] - q[:, 1:-1])
    cells = q[:, 1:-1]
    left = cells[:, :-1] + 0.5 * slope[:, :-1]
    right = cells[:, 1:] - 0.5 * slope[:, 1:]
    flux[...] = _hllc(left, right, gamma)
