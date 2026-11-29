"""MUSCL reconstruction and HLLC fluxes of `carafe.GasDynamics` along one axis of a block.

The Pyccel version (CPU) of the ``gas_sweep`` kernel; ``gas_sweep_numpy.py`` next to
this file is the NumPy version, with the same arguments. Called by
``GasDynamics._patch_fluxes`` once per axis of every patch, with the other axes of the
block merged into one.

``q`` holds the primitive variables of the lines of a block along the sweep, ``(6, n,
lines)``, in normal form: the mass densities of the gas and of the metal, the normal
velocity, the two tangential velocities and the pressure, with two halo cells at both
ends. The faces between cells ``k + 1`` and ``k + 2`` for ``k = 0 .. n - 4`` get the
HLLC flux (Toro) of the states reconstructed from both sides with the limiter
``limiter`` (0 ``minmod``, 1 ``vanleer``, 2 ``mc``, 3 ``none``, the central slope);
``flux`` gets ``(6, n - 3, lines)``: the fluxes of the two masses, the normal and the
two tangential momenta and the energy.
"""

from math import sqrt

import numpy as np


def limited_slope(a: float, b: float, limiter: int) -> float:
    """The limited slope of a cell from its backward and forward differences."""
    slope = 0.0
    if limiter == 3:
        slope = 0.5 * (a + b)
    elif a * b > 0.0:
        if limiter == 0:
            slope = b
            if abs(a) < abs(b):
                slope = a
        elif limiter == 1:
            product = a * b
            slope = 2.0 * product / (a + b)
        else:
            central = 0.5 * (a + b)
            limit = 2.0 * b
            if abs(a) < abs(b):
                limit = 2.0 * a
            size = min(abs(central), abs(limit))
            if central > 0.0:
                slope = size
            elif central < 0.0:
                slope = -size
    return slope


def hllc_face(
    left: "float[:]", right: "float[:]", gamma: float, flux: "float[:]"
) -> None:
    """The HLLC flux between two states in normal form, written to ``flux``."""
    rg_l = left[0]
    rm_l = left[1]
    u_l = left[2]
    v_l = left[3]
    w_l = left[4]
    p_l = left[5]
    rg_r = right[0]
    rm_r = right[1]
    u_r = right[2]
    v_r = right[3]
    w_r = right[4]
    p_r = right[5]
    rho_l = rg_l + rm_l
    rho_r = rg_r + rm_r
    e_l = p_l / (gamma - 1.0) + 0.5 * rho_l * (u_l * u_l + v_l * v_l + w_l * w_l)
    e_r = p_r / (gamma - 1.0) + 0.5 * rho_r * (u_r * u_r + v_r * v_r + w_r * w_r)
    c_l = sqrt(gamma * p_l / rho_l)
    c_r = sqrt(gamma * p_r / rho_r)
    s_l = min(u_l - c_l, u_r - c_r)
    s_r = max(u_l + c_l, u_r + c_r)
    a_l = rho_l * (s_l - u_l)
    a_r = rho_r * (s_r - u_r)
    s_star = (p_r - p_l + a_l * u_l - a_r * u_r) / (a_l - a_r)
    if s_l >= 0.0 or s_star >= 0.0:
        flux[0] = rg_l * u_l
        flux[1] = rm_l * u_l
        flux[2] = rho_l * u_l * u_l + p_l
        flux[3] = rho_l * u_l * v_l
        flux[4] = rho_l * u_l * w_l
        flux[5] = (e_l + p_l) * u_l
        if s_l < 0.0:
            factor = (s_l - u_l) / (s_l - s_star)
            energy = (
                rho_l
                * factor
                * (
                    e_l / rho_l
                    + (s_star - u_l) * (s_star + p_l / (rho_l * (s_l - u_l)))
                )
            )
            flux[0] += s_l * (rg_l * factor - rg_l)
            flux[1] += s_l * (rm_l * factor - rm_l)
            flux[2] += s_l * (rho_l * factor * s_star - rho_l * u_l)
            flux[3] += s_l * (rho_l * factor * v_l - rho_l * v_l)
            flux[4] += s_l * (rho_l * factor * w_l - rho_l * w_l)
            flux[5] += s_l * (energy - e_l)
    else:
        flux[0] = rg_r * u_r
        flux[1] = rm_r * u_r
        flux[2] = rho_r * u_r * u_r + p_r
        flux[3] = rho_r * u_r * v_r
        flux[4] = rho_r * u_r * w_r
        flux[5] = (e_r + p_r) * u_r
        if s_r > 0.0:
            factor = (s_r - u_r) / (s_r - s_star)
            energy = (
                rho_r
                * factor
                * (
                    e_r / rho_r
                    + (s_star - u_r) * (s_star + p_r / (rho_r * (s_r - u_r)))
                )
            )
            flux[0] += s_r * (rg_r * factor - rg_r)
            flux[1] += s_r * (rm_r * factor - rm_r)
            flux[2] += s_r * (rho_r * factor * s_star - rho_r * u_r)
            flux[3] += s_r * (rho_r * factor * v_r - rho_r * v_r)
            flux[4] += s_r * (rho_r * factor * w_r - rho_r * w_r)
            flux[5] += s_r * (energy - e_r)


def gas_sweep(
    q: "float[:,:,:]", limiter: int, gamma: float, flux: "float[:,:,:]"
) -> None:
    """Write the face fluxes of the lines of ``q`` to ``flux`` (see the module)."""
    n = q.shape[1]
    lines = q.shape[2]
    faces = n - 3
    left = np.empty(6)
    right = np.empty(6)
    face_flux = np.empty(6)
    for k in range(faces):
        for line in range(lines):
            for c in range(6):
                a = q[c, k + 1, line] - q[c, k, line]
                b = q[c, k + 2, line] - q[c, k + 1, line]
                d = q[c, k + 3, line] - q[c, k + 2, line]
                left[c] = q[c, k + 1, line] + 0.5 * limited_slope(a, b, limiter)
                right[c] = q[c, k + 2, line] - 0.5 * limited_slope(b, d, limiter)
            hllc_face(left, right, gamma, face_flux)
            for c in range(6):
                flux[c, k, line] = face_flux[c]
