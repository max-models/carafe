"""A 3D drift-fluid model of a magnetron: the axial-azimuthal plane and the radial direction.

The 3D counterpart of `fluidplasma.driftfluid2d.DriftFluid2D`, with its species, closures and
time stepping, in a box ``(x, y, z)``: ``x`` axial from the cathode (``x = 0``) to the
anode (``x = length_x``), ``y`` azimuthal and periodic, ``z`` radial across the race
track, either bounded by closed walls (``z_boundary="closed"``) or periodic. The magnetic
field is a vector field ``B(x, z)``: a number (a uniform radial field ``B_z``), three
numbers (a uniform vector) or a function of ``(x, z)`` such as `arch_field`, the vacuum
arch of a magnetron, or `radial_field`, the ``B_z(x)`` of the 2D model.

The electrons are inertialess and magnetised, with the mobility tensor of an arbitrary
field direction ``b = B / |B|`` (`mobility_tensor`):

    Gamma_e = -M (n E + grad(n T_e)),
    M = mu_perp (I - b b) + mu_par b b + mu_perp h [b]_x,   [b]_x v = b x v,
    h = omega_ce / nu,   mu_par = e / (m nu),   mu_perp = mu_par / (1 + h^2),

which for ``b = z`` is the ``mu_perp [[1, -h], [h, 1]]`` of the 2D model in the ``(x, y)``
block and the free parallel mobility along ``z``. The ions (three velocity components,
unmagnetised, with inertia and friction), the gas depletion and refill, the electron energy
(or a fixed ``T_e``), the cathode emission and the electrode boundaries are those of the
2D model, which this module shares (`_DriftFluidCore`: the collision frequency, the energy
loss, the Euler stage, SSP-RK3). The closed ``z`` walls take no flux of any species and no
electric field (an insulating wall, ``d phi / dz = 0``).

Poisson's equation is semi-implicit as in 2D (Lapenta's implicit permittivity): every Euler
stage solves ``-div((eps0 + dt sigma_e) grad phi) = rho - dt div(J_known)`` with the full
electron conductivity ``sigma_e = e n M``, a non-symmetric 3 x 3 tensor. On the faces normal
to axis ``a`` the flux is ``sum_b M_ab F_b``: the normal component ``F_a`` by the two-point
difference across the face, the transverse ones ``F_b`` by the central differences of the
two adjacent cells averaged to the face (as the 2D model's Hall terms). The matrix is
``-sum_ab DIV_a C_ab G_ab`` with these same face gradients ``G_ab`` and the face
coefficients ``C_ab = eps0 delta_ab + dt e n_a M_ab``, and the fluxes of the step use the
same ``n_a`` (upwind-biased by the lagged drift), ``M_ab`` and ``G_ab``, so the discrete
Poisson equation of the new densities holds exactly, as in 2D. ``M_ab`` comes from the
field at the face centre and the collision frequency of the face-averaged gas.

Grid: uniform cells and scipy.sparse operators, the structure of the 2D model, built per
axis and combined by Kronecker products; every face array has ``n + 1`` faces along its
axis (on a periodic axis face ``n`` repeats face 0). A patchwork hierarchy would add
nothing the first version uses (no refinement, one block) and the direct reuse of the 2D
discretisation is what makes the 3D model reduce to it exactly.

The step is explicit in the electron pressure term, so it is limited by the diffusion
with the largest mobility along each axis: where the field crosses the cells (an arch, a
tilted field) that is the parallel ``mu_par T_e``, ``1 + h^2`` times the perpendicular one
(`DriftFluid3D.suggest_timestep`). The drift term is implicit in the field.

Verification (``tests/unit/test_driftfluid3d.py``): with ``B`` along ``z`` and a state
uniform along a periodic ``z``, `DriftFluid3D` reproduces `DriftFluid2D` step by step in a
spoke-like case (electrodes, ``B_z(x)``, energy equation, ionization, an azimuthal
perturbation) to round-off; with the axes turned (``B`` along ``-y``, the state uniform
along ``y``) the 3D ``(x, z)`` plane reproduces the 2D ``(x, y)`` plane; a passive blob
drifts at ``E x B / B^2`` in a tilted field; a y-uniform state stays uniform; one Euler
stage satisfies the discrete Poisson equation of the new densities; the mobility tensor
has the parallel, Pedersen and Hall components of a tilted ``b``; with closed ``z`` walls
the particles are conserved.

Not yet: the sputtered metal of the 2D model (``metal``), `DriftFluid2D.linear_modes`, a
domain periodic in ``x``, implicit electron transport (the parallel diffusion limits the
step), a monotone discretisation of the anisotropic transport (with ``h >> 1`` and a field
oblique to the cells the transverse face terms do not preserve positivity: a steep density
edge on an open field line falls below zero and is held by the floor, see ``floor_added``),
electron inertia and the curvature of the race track. The PLACEHOLDER rates and yields of
the 2D model are the same here.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import xarray as xr
from methodcard import Rule, method
from plasma_params.units import (
    convert_units,
    to_array,
    to_unit,
    unit_field,
    unit_metadata,
)
from plasmacoll.constants import ATOMIC_MASS, ELECTRON_MASS, ELEMENTARY_CHARGE
from plasmacoll.datasets import variable
from scope_profiler import profile

from fluidplasma._profiling import _PROFILE_TAGS
from fluidplasma.driftfluid2d import (
    EPSILON_0,
    N_FLOOR,
    TE_CEIL,
    TE_FLOOR,
    Run,
    _DriftFluidCore,
    argon_excitation_rate,
    argon_ionization_rate,
    argon_momentum_rate,
    mode_amplitudes,
)

__all__ = [
    "DriftFluid3D",
    "DriftFluid3DState",
    "arch_field",
    "mobility_tensor",
    "radial_field",
]

E = ELEMENTARY_CHARGE
#: ``_HALL[(i, j)] = (k, s)``: ``(b x F)_i = sum_j s b_k F_j`` for ``j != i``.
_HALL = {
    (0, 1): (2, -1.0),
    (0, 2): (1, 1.0),
    (1, 0): (2, 1.0),
    (1, 2): (0, -1.0),
    (2, 0): (1, -1.0),
    (2, 1): (0, 1.0),
}


def _tensor_entry(a, b, bhat, h, mu_perp, mu_par):
    """``M_ab`` of the mobility tensor from ``b``, ``h``, ``mu_perp`` and ``mu_par``."""
    if a == b:
        return mu_perp * (1.0 - bhat[a] * bhat[a]) + mu_par * bhat[a] * bhat[a]
    c, sign = _HALL[(a, b)]
    return (mu_par - mu_perp) * bhat[a] * bhat[b] + sign * mu_perp * h * bhat[c]


def _unit_and_frequency(bx, by, bz):
    """``b = B / |B|`` (zero where ``B = 0``) and ``omega_ce = e |B| / m``."""
    magnitude = np.sqrt(bx * bx + by * by + bz * bz)
    inverse = np.divide(
        1.0, magnitude, out=np.zeros_like(magnitude), where=magnitude > 0.0
    )
    return (bx * inverse, by * inverse, bz * inverse), E * magnitude / ELECTRON_MASS


def _mobility_rules() -> dict:
    """The SymPy rule of `mobility_tensor`: ``w . M u`` for random ``u``, ``w``."""
    import sympy

    bx, by, bz = sympy.symbols("bx by bz", real=True)
    nu = sympy.Symbol("nu", positive=True)
    u = sympy.Matrix(sympy.symbols("u1 u2 u3", real=True))
    w = sympy.Matrix(sympy.symbols("w1 w2 w3", real=True))
    magnitude = sympy.sqrt(bx**2 + by**2 + bz**2)
    b = sympy.Matrix([bx, by, bz]) / magnitude
    h = sympy.Float(E / ELECTRON_MASS) * magnitude / nu
    mu_par = sympy.Float(E / ELECTRON_MASS) / nu
    mu_perp = mu_par / (1 + h**2)
    cross = sympy.Matrix([[0, -b[2], b[1]], [b[2], 0, -b[0]], [-b[1], b[0], 0]])
    tensor = mu_perp * (sympy.eye(3) - b * b.T) + mu_par * b * b.T + mu_perp * h * cross

    def contracted(bx, by, bz, nu, u1, u2, u3, w1, w2, w3):
        m = mobility_tensor((bx, by, bz), nu)
        return np.array([w1, w2, w3]) @ m @ np.array([u1, u2, u3])

    ranges = {"bx": (0.001, 0.05), "by": (-0.05, -0.001), "bz": (0.001, 0.05)}
    ranges["nu"] = (1e6, 1e9)
    ranges.update({f"u{i}": (-1.0, 1.0) for i in (1, 2, 3)})
    ranges.update({f"w{i}": (0.5, 2.0) for i in (1, 2, 3)})
    rule = Rule((w.T * tensor * u)[0, 0], contracted, ranges, rtol=1e-8)
    return {"tensor": rule}


@method(
    equations={
        "tensor": r"\mathsf M = \mu_\perp(\mathsf I - \mathbf b\mathbf b) + \mu_\parallel\mathbf b\mathbf b + \mu_\perp h\,[\mathbf b]_\times, \qquad [\mathbf b]_\times\mathbf v = \mathbf b\times\mathbf v",
        "coefficients": r"h = \frac{\omega_{ce}}{\nu}, \qquad \mu_\parallel = \frac{e}{m_e\nu}, \qquad \mu_\perp = \frac{e\nu}{m_e(\nu^2 + \omega_{ce}^2)} = \frac{\mu_\parallel}{1 + h^2}",
    },
    assumptions=(
        r"inertialess electrons, $0 = -e(\mathbf E + \mathbf v\times\mathbf B) - \nabla(n T_e)/n - m_e\nu\mathbf v$, so $\boldsymbol\Gamma_e = -\mathsf M(n\mathbf E + \nabla(n T_e))$",
        r"$\mathbf b = 0$ where $B = 0$: then $\mathsf M = \mu_\parallel\mathsf I$",
    ),
    symbolic=_mobility_rules,
)
def mobility_tensor(
    magnetic_field: tuple[Any, Any, Any] | np.ndarray, collision_frequency: Any
) -> np.ndarray:
    """The electron mobility tensor ``M`` of a field ``B`` (T) at the frequency ``nu`` (1/s).

    ``M = mu_perp (I - b b) + mu_par b b + mu_perp h [b]_x`` with ``b = B / |B|``,
    ``[b]_x v = b x v``, ``h = omega_ce / nu``, ``mu_par = e / (m nu)`` and
    ``mu_perp = mu_par / (1 + h^2)``; the electron flux is ``-M (n E + grad(n T_e))``. For
    ``b = z`` its ``(x, y)`` block is ``mu_perp [[1, -h], [h, 1]]``, the tensor of
    `DriftFluid2D`. The components ``(B_x, B_y, B_z)`` and ``nu`` may be arrays of one
    shape; returns shape ``(3, 3, *shape)`` (m^2 / (V s)).
    """
    bhat, omega = _unit_and_frequency(
        *(np.asarray(c, dtype=float) for c in magnetic_field)
    )
    nu = np.asarray(collision_frequency, dtype=float)
    h = omega / nu
    mu_par = E / (ELECTRON_MASS * nu)
    mu_perp = E * nu / (ELECTRON_MASS * (nu**2 + omega**2))
    shape = np.broadcast(bhat[0], nu).shape
    return np.array(
        [
            [
                np.broadcast_to(_tensor_entry(a, b, bhat, h, mu_perp, mu_par), shape)
                for b in range(3)
            ]
            for a in range(3)
        ]
    )


def arch_field(
    b_max: float, scale: float, centre: float = 0.0
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The vacuum arch of a magnetron above the race track centre ``z = centre``.

    ``B_z = b_max exp(-x / scale) cos((z - centre) / scale)`` and
    ``B_x = -b_max exp(-x / scale) sin((z - centre) / scale)``, ``B_y = 0``: divergence-
    and curl-free, radial (along ``z``) above the centre with the profile of
    `fluidplasma.driftfluid2d.exponential_field`, and turning into the target (``B_x < 0``) on
    the outer side, out of it on the inner side; the field lines leave and enter the target
    at ``z - centre = -+pi scale / 2``. ``b_max`` (T), ``scale`` and ``centre`` (m) take
    Quantities or strings too.
    """
    b_max = to_unit(b_max, "T", "b_max")
    scale = to_unit(scale, "m", "scale")
    centre = to_unit(centre, "m", "centre")

    def field_of(x: np.ndarray, z: np.ndarray):
        decay = b_max * np.exp(-np.asarray(x) / scale)
        angle = (np.asarray(z) - centre) / scale
        return -decay * np.sin(angle), 0.0 * decay * angle, decay * np.cos(angle)

    return field_of


def radial_field(
    profile: Callable[[np.ndarray], np.ndarray],
) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The field ``B_z(x)`` of `DriftFluid2D` (``profile``, T), along ``z`` and uniform in ``z``."""

    def field_of(x: np.ndarray, z: np.ndarray):
        bz = np.asarray(profile(np.asarray(x)), dtype=float) + 0.0 * np.asarray(z)
        return 0.0 * bz, 0.0 * bz, bz

    return field_of


def _axis_operators(n: int, d: float, kind: str, low=0.0, high=0.0, fixed=0.0):
    """The 1D operators of one axis, ``n`` cells of width ``d``, faces ``0 .. n``.

    ``kind``: ``"electrodes"`` (the potential ``low`` and ``high`` on the end faces),
    ``"field"`` (the fixed field ``fixed`` there), ``"periodic"`` or ``"closed"`` (zero
    normal gradient of the potential, no flux). Returns a dict: ``dfp``, ``bfp`` (the face
    gradient of the potential and its affine part), ``dfs`` (of a scalar), ``dcp``,
    ``bcp``, ``dcs`` (central cell gradients), ``af`` (cells to faces), ``div`` (faces
    to cells) and ``mask`` (zero on the end faces of a bounded axis).
    """
    periodic = kind == "periodic"
    faces = np.arange(n + 1)
    cells = np.arange(n)
    if periodic:
        inner = faces
        right, left = faces % n, (faces - 1) % n
    else:
        inner = faces[1:n]
        right, left = inner, inner - 1

    def matrix(rows, cols, vals, shape):
        return sp.csr_matrix((vals, (rows, cols)), shape=shape)

    rows, cols = np.r_[inner, inner], np.r_[right, left]
    grad = np.r_[np.full(inner.size, 1.0 / d), np.full(inner.size, -1.0 / d)]
    bfp = np.zeros(n + 1)
    extra_r, extra_c, extra_v = [], [], []
    if kind == "electrodes":
        extra_r, extra_c, extra_v = [0, n], [0, n - 1], [2.0 / d, -2.0 / d]
        bfp[0], bfp[n] = -2.0 * low / d, 2.0 * high / d
    elif kind == "field":
        bfp[[0, n]] = -fixed
    dfp = matrix(
        np.r_[rows, extra_r], np.r_[cols, extra_c], np.r_[grad, extra_v], (n + 1, n)
    )
    extra_r, extra_c, extra_v = [], [], []
    if kind in ("electrodes", "field"):  # one-sided, as the 2D pressure gradient
        extra_r = [0, 0, n, n]
        extra_c = [1, 0, n - 1, n - 2]
        extra_v = [1.0 / d, -1.0 / d, 1.0 / d, -1.0 / d]
    dfs = matrix(
        np.r_[rows, extra_r], np.r_[cols, extra_c], np.r_[grad, extra_v], (n + 1, n)
    )
    average = np.full(2 * inner.size, 0.5)
    extra_r, extra_c, extra_v = (
        ([], [], []) if periodic else ([0, n], [0, n - 1], [1.0, 1.0])
    )
    af = matrix(
        np.r_[rows, extra_r], np.r_[cols, extra_c], np.r_[average, extra_v], (n + 1, n)
    )
    div = matrix(
        np.r_[cells, cells],
        np.r_[cells, cells + 1],
        np.r_[np.full(n, -1.0 / d), np.full(n, 1.0 / d)],
        (n, n + 1),
    )
    # central differences on the cells; the ends by ghosts
    middle = cells if periodic else cells[1 : n - 1]
    rows = np.r_[middle, middle]
    cols = np.r_[(middle + 1) % n, (middle - 1) % n]
    vals = np.r_[np.full(middle.size, 0.5 / d), np.full(middle.size, -0.5 / d)]
    bcp = np.zeros(n)
    ends_r, ends_c = (
        ([], []) if periodic else ([0, 0, n - 1, n - 1], [1, 0, n - 1, n - 2])
    )
    mirror = [] if periodic else [0.5 / d, -0.5 / d, 0.5 / d, -0.5 / d]
    dcs = matrix(np.r_[rows, ends_r], np.r_[cols, ends_c], np.r_[vals, mirror], (n, n))
    ends_v = mirror
    if kind == "electrodes":  # ghost 2 phi_b - phi_edge
        ends_v = [0.5 / d, 0.5 / d, -0.5 / d, -0.5 / d]
        bcp[0], bcp[n - 1] = -low / d, high / d
    elif kind == "field":  # the ghost extends the potential linearly
        bcp[[0, n - 1]] = -0.5 * fixed
    dcp = matrix(np.r_[rows, ends_r], np.r_[cols, ends_c], np.r_[vals, ends_v], (n, n))
    mask = np.ones(n + 1)
    if not periodic:
        mask[[0, n]] = 0.0
    return {
        "dfp": dfp,
        "bfp": bfp,
        "dfs": dfs,
        "dcp": dcp,
        "bcp": bcp,
        "dcs": dcs,
        "af": af,
        "div": div,
        "mask": mask,
    }


def _kron3(mats) -> sp.csr_matrix:
    return sp.csr_matrix(sp.kron(sp.kron(mats[0], mats[1]), mats[2], format="csr"))


def _along(values: np.ndarray, axis: int) -> np.ndarray:
    """A 1D array as a 3D one along ``axis`` (length one on the others)."""
    shape = [1, 1, 1]
    shape[axis] = values.size
    return values.reshape(shape)


def _upwind3_faces(n: np.ndarray, positive: np.ndarray, axis: int, periodic: bool):
    """Third-order upwind-biased face values along ``axis``, ``n + 1`` faces.

    The scheme of `fluidplasma.driftfluid2d`: on a periodic axis everywhere (face ``n`` repeats
    face 0); on a bounded one the end faces take the adjacent cell, the faces next to
    them the central average.
    """
    cells = np.moveaxis(n, axis, 0)
    pos = np.moveaxis(positive, axis, 0)
    m = cells.shape[0]
    if periodic:
        left = np.roll(cells, 1, axis=0)
        up = (-np.roll(cells, 2, axis=0) + 5.0 * left + 2.0 * cells) / 6.0
        down = (2.0 * left + 5.0 * cells - np.roll(cells, -1, axis=0)) / 6.0
        face = np.where(pos[:m], up, down)
        return np.moveaxis(np.concatenate([face, face[:1]]), 0, axis)
    faces = np.empty((m + 1, *cells.shape[1:]))
    faces[0] = cells[0]
    faces[m] = cells[-1]
    faces[1:m] = 0.5 * (cells[:-1] + cells[1:])
    if m >= 4:
        up = (-cells[:-3] + 5.0 * cells[1:-2] + 2.0 * cells[2:-1]) / 6.0
        down = (2.0 * cells[1:-2] + 5.0 * cells[2:-1] - cells[3:]) / 6.0
        faces[2 : m - 1] = np.where(pos[2 : m - 1], up, down)
    return np.moveaxis(faces, 0, axis)


@dataclass
class DriftFluid3DState:
    """The fields on the ``(nx, ny, nz)`` cells.

    Attributes:
        x: Cell centres along ``x`` (m).
        y: Cell centres along ``y`` (m).
        z: Cell centres along ``z`` (m).
        electron_density: ``n_e`` (m^-3).
        ion_density: ``n_i`` (m^-3).
        ion_velocity: ``(v_x, v_y, v_z)`` of the ions, shape ``(3, nx, ny, nz)`` (m/s).
        gas_density: The neutral density ``N`` (m^-3).
        electron_temperature: ``T_e`` (eV).
        potential: ``phi`` (V).
        time: Time (s).
    """

    x: np.ndarray
    y: np.ndarray
    z: np.ndarray
    electron_density: np.ndarray
    ion_density: np.ndarray
    ion_velocity: np.ndarray
    gas_density: np.ndarray
    electron_temperature: np.ndarray
    potential: np.ndarray
    time: float = 0.0

    def copy(self) -> DriftFluid3DState:
        """A deep copy."""
        return DriftFluid3DState(
            self.x,
            self.y,
            self.z,
            self.electron_density.copy(),
            self.ion_density.copy(),
            self.ion_velocity.copy(),
            self.gas_density.copy(),
            self.electron_temperature.copy(),
            self.potential.copy(),
            self.time,
        )

    def to_dataset(self) -> xr.Dataset:
        """The state as a labelled dataset on ``(x, y, z)``."""
        dims = ("x", "y", "z")
        data = {
            "electron_density": variable(
                dims, self.electron_density, "electron density", "m^-3"
            ),
            "ion_density": variable(dims, self.ion_density, "ion density", "m^-3"),
            "gas_density": variable(dims, self.gas_density, "gas density", "m^-3"),
            "electron_temperature": variable(
                dims, self.electron_temperature, "electron temperature", "eV"
            ),
            "potential": variable(dims, self.potential, "potential", "V"),
        }
        for axis, velocity in zip("xyz", self.ion_velocity, strict=True):
            data[f"ion_velocity_{axis}"] = variable(
                dims, velocity, f"ion velocity along {axis}", "m/s"
            )
        coords = {
            "x": ("x", self.x, {"long_name": "x (axial)", "units": "m"}),
            "y": ("y", self.y, {"long_name": "y (azimuthal)", "units": "m"}),
            "z": ("z", self.z, {"long_name": "z (radial)", "units": "m"}),
        }
        return xr.Dataset(data, coords=coords, attrs={"time": self.time})


@method(
    equations={
        "electrons": r"\boldsymbol\Gamma_e = -\mathsf M\big(n\mathbf E + \nabla(n T_e)\big), \qquad \mathsf M = \mu_\perp(\mathsf I - \mathbf b\mathbf b) + \mu_\parallel\mathbf b\mathbf b + \mu_\perp h\,[\mathbf b]_\times",
        "collisions": r"\nu = k_{en}(T_e) N + \alpha\frac{\omega_{ce}}{16}\left[\frac{1}{1 + (B/B_*)^4}\right]",
        "ions": r"\partial_t n_i + \nabla\cdot(n_i\mathbf v) = \nu_\mathrm{iz} N n_e, \qquad \partial_t\mathbf v + \mathbf v\cdot\nabla\mathbf v = \frac{e}{M}\mathbf E - k_{in} N\mathbf v - \frac{e T_i}{M n_i}\nabla n_i",
        "gas": r"\partial_t N = -d\,\nu_\mathrm{iz} N n_e + \nu_r (N_0 - N)",
        "energy": r"\partial_t w = -\nabla\cdot\mathbf q - \boldsymbol\Gamma_e\cdot\mathbf E - 3\frac{m_e}{M}\nu_{en} n_e (T_e - T_i) - \varepsilon_\mathrm{iz} K_\mathrm{iz} N n_e - \varepsilon_\mathrm{ex} K_\mathrm{ex} N n_e, \qquad \mathbf q = -\tfrac53\mathsf M\big(w\mathbf E + \nabla(w T_e)\big)",
        "poisson": r"-\nabla\cdot\big((\varepsilon_0 + \Delta t\,e n\mathsf M)\nabla\phi\big) = e(n_i - n_e) - \Delta t\,\nabla\cdot\mathbf J_\mathrm{known}",
        "faces": r"\Gamma_a = -\sum_b M_{ab}\big(n_a E_{ab} + \partial_b p\big), \qquad E_{aa} = -\frac{\phi_{i} - \phi_{i-1}}{\Delta_a}, \quad E_{ab} = -\overline{\left(\frac{\phi_{j+1} - \phi_{j-1}}{2\Delta_b}\right)}^{a}",
    },
    assumptions=(
        r"the box $(x, y, z)$: $x$ cathode to anode, $y$ periodic, $z$ closed walls (no flux, $\partial_z\phi = 0$) or periodic; $\mathbf B(x, z)$ any direction",
        r"cell-centred finite volumes on a uniform grid: electrons third-order upwind-biased by the lagged drift, ions first-order upwind; transverse face gradients the average of the central cell gradients",
        r"$\mathsf M$ on the faces from $\mathbf B$ at the face centre and the face gas; each stage an implicit-permittivity Euler step, SSP-RK3",
        r"the electron pressure term explicit: the step is limited by the parallel diffusion $\mu_\parallel T_e$ where $\mathbf b$ crosses the cells",
        r"no sputtered metal, no electron inertia, no electron-ion or ion-ion collisions, no race-track curvature, no gas temperature",
    ),
    references=(
        "[Hagelaar and Pitchford, Plasma Sources Sci. Technol. 14, 722 (2005)](https://doi.org/10.1088/0963-0252/14/4/011)",
        "[Boeuf, arXiv:2211.17051](https://arxiv.org/abs/2211.17051)",
    ),
    components=(
        mobility_tensor,
        argon_ionization_rate,
        argon_excitation_rate,
        argon_momentum_rate,
    ),
)
@dataclass
class DriftFluid3D(_DriftFluidCore):
    """The magnetron box of the module docstring.

    Attributes:
        length_x: The cathode-anode gap (m).
        length_y: The azimuthal period (m).
        length_z: The radial width (m).
        nx: Cells along ``x`` (at least 4).
        ny: Cells along ``y`` (at least 4).
        nz: Cells along ``z`` (at least 1 if periodic, 2 if closed).
        z_boundary: ``"closed"`` (walls without flux or field) or ``"periodic"``.
        voltage: The discharge voltage (V): the cathode is at ``-voltage``, the anode at 0.
        magnetic_field: ``B`` in T: a number (``B_z``, uniform), three numbers
            ``(B_x, B_y, B_z)``, or a function of the positions ``(x, z)`` (arrays that
            broadcast) returning the three components, e.g. `arch_field` or
            `radial_field`.
        gas_density: The neutral density at rest ``N_0`` (m^-3).
        electron_temperature: ``T_e`` held fixed (eV), or ``None`` for the energy equation.
        momentum_rate: Electron-neutral momentum-transfer rate coefficient (m^3/s): a number
            or a function of ``T_e`` (PLACEHOLDER `argon_momentum_rate` by default).
        ion_friction_rate: Ion-neutral momentum-transfer rate coefficient (m^3/s).
            PLACEHOLDER.
        ion_mass_u: The ion mass in atomic mass units (argon).
        ion_temperature: ``T_i`` in eV (also the gas temperature).
        ionization_rate: Rate coefficient (m^3/s) as a function of ``T_e`` (eV).
        excitation_rate: Excitation rate coefficient (m^3/s) of ``T_e``, or ``None``.
        ionization_energy_ev: The energy an ionization costs (eV).
        excitation_energy_ev: The energy an excitation costs (eV).
        secondary_emission: Electrons emitted per ion hitting the cathode. PLACEHOLDER.
        cathode_current_density: If given (A/m^2), the cathode emits this net electron
            current density instead of ``secondary_emission`` per ion.
        secondary_energy_ev: Temperature of the emitted electrons (eV).
        refill_rate: Relaxation rate (1/s) of the gas towards ``N_0``.
        depletion: Fraction of the ionization events that remove a neutral.
        field_bc: ``None`` for the electrodes; a number ``E_0`` (V/m) replaces them by a
            fixed axial field at both ends (the potential of cell 0 is then pinned).
        heating_scale: Factor on the Joule heating (a diagnostic switch).
        diamagnetic: Factor on the electron pressure gradient in the fluxes and the
            Poisson solve (a diagnostic switch; 1 is the model).
        anode_thermal_flux: Adds half the one-way thermal flux at the anode (see 2D).
        anode_sheath: The anode's thermal flux behind the Boltzmann factor of the drop over
            the half cell next to it (see `DriftFluid2D`).
        cathode_absorbs: The cathode also takes the electrons the field drives into it.
        bohm: ``alpha`` of the anomalous frequency ``alpha omega_ce / 16`` (0 off).
        bohm_below: If given (T), the anomalous frequency only where ``B`` is weak.
        external_sources: Volume sources added to the time derivative of an unknown
            (``"ne"``, ``"ni"``, ``"N"``, ``"vx"``, ``"vy"``, ``"vz"``, ``"w"``).
        floor_added: Running total of the density added by the floors (m^-3).

    The physical settings take astropy Quantities or strings such as ``"2 cm"`` too.
    """

    length_x: float = field(metadata=unit_metadata("m"))
    length_y: float = field(metadata=unit_metadata("m"))
    length_z: float = field(metadata=unit_metadata("m"))
    nx: int
    ny: int
    nz: int
    z_boundary: str = "closed"
    voltage: float = unit_field("V", 260.0)
    magnetic_field: Callable[[Any, Any], Any] | float | tuple = 0.0
    gas_density: float = unit_field("m^-3", 1.45e20)
    electron_temperature: float | None = unit_field("eV", 5.0)
    momentum_rate: float | Callable[[Any], Any] = argon_momentum_rate
    ion_friction_rate: float = unit_field("m^3 / s", 1.0e-15)
    ion_mass_u: float = unit_field("u", 39.948)
    ion_temperature: float = unit_field("eV", 0.025)
    ionization_rate: Callable[[Any], Any] = argon_ionization_rate
    excitation_rate: Callable[[Any], Any] | None = argon_excitation_rate
    ionization_energy_ev: float = unit_field("eV", 15.76)
    excitation_energy_ev: float = unit_field("eV", 11.56)
    secondary_emission: float = 0.06
    cathode_current_density: float | None = unit_field("A / m^2", None)
    secondary_energy_ev: float = unit_field("eV", 1.0)
    refill_rate: float = unit_field("1 / s", 1.0e4)
    depletion: float = 1.0
    field_bc: float | None = unit_field("V / m", None)
    heating_scale: float = 1.0
    diamagnetic: float = 1.0
    anode_thermal_flux: bool = False
    anode_sheath: bool = False
    cathode_absorbs: bool = False
    bohm: float = 0.0
    bohm_below: float | None = unit_field("T", None)
    external_sources: dict[str, np.ndarray] = field(default_factory=dict)
    floor_added: dict = field(default_factory=lambda: {"ne": 0.0, "ni": 0.0, "N": 0.0})
    _lu: spla.SuperLU | None = field(default=None, repr=False)

    def _field_callable(self) -> Callable[[Any, Any], Any]:
        b = self.magnetic_field
        if callable(b):
            return b
        if np.ndim(b) == 0:
            components = (0.0, 0.0, float(to_unit(b, "T", "magnetic_field")))
        else:
            components = tuple(float(c) for c in to_unit(b, "T", "magnetic_field"))
            if len(components) != 3:
                raise ValueError("magnetic_field needs three components")

        def uniform(x, z):
            shape = np.broadcast(np.asarray(x), np.asarray(z)).shape
            return tuple(np.full(shape, c) for c in components)

        return uniform

    def _field_components(self, xs: np.ndarray, zs: np.ndarray):
        """``(B_x, B_y, B_z)`` at the positions ``xs`` by ``zs``, shape ``(len(xs), 1, len(zs))``."""
        x3, z3 = xs[:, None, None], zs[None, None, :]
        shape = (xs.size, 1, zs.size)
        return tuple(
            np.broadcast_to(np.asarray(c, dtype=float), shape).copy()
            for c in self._field_function(x3, z3)
        )

    def _field_at(self, xs: np.ndarray, zs: np.ndarray):
        return _unit_and_frequency(*self._field_components(xs, zs))

    def _build_poisson_pattern(self, ncell: int) -> None:
        """The sparsity of ``A = -sum_ab DIV_a C_ab G_ab``: ``data = B @ concat(C_ab)``."""
        rows_all, cols_all, index_all, values_all = [], [], [], []
        offset = 0
        for a in range(3):
            div = self._div[a].tocoo()
            for b in range(3):
                g = self._g[a][b]
                lengths = np.diff(g.indptr)[div.col]
                total = int(lengths.sum())
                starts = np.repeat(g.indptr[div.col], lengths)
                local = np.arange(total) - np.repeat(
                    np.cumsum(lengths) - lengths, lengths
                )
                position = starts + local
                rows_all.append(np.repeat(div.row, lengths))
                cols_all.append(g.indices[position])
                index_all.append(offset + np.repeat(div.col, lengths))
                values_all.append(-np.repeat(div.data, lengths) * g.data[position])
                offset += g.shape[0]
        rows = np.concatenate(rows_all)
        cols = np.concatenate(cols_all)
        key = rows.astype(np.int64) * ncell + cols
        unique, position = np.unique(key, return_inverse=True)
        self._pat_rows = unique // ncell
        self._pat_cols = unique % ncell
        self._pat_b = sp.csr_matrix(
            (np.concatenate(values_all), (position, np.concatenate(index_all))),
            shape=(len(unique), offset),
        )
        self._ncell = ncell

    def _build_operators(self) -> None:
        """The 3D operators: face gradients ``G_ab``, divergences, averages, Poisson pattern."""
        low, fixed = -self.voltage, self.field_bc
        kind_x = "electrodes" if fixed is None else "field"
        kinds = (kind_x, "periodic", self.z_boundary)
        axes = [
            _axis_operators(
                n,
                d,
                kind,
                low=low if a == 0 else 0.0,
                fixed=0.0 if fixed is None or a else fixed,
            )
            for a, (n, d, kind) in enumerate(zip(self.n, self.d, kinds, strict=True))
        ]
        eye = [sp.identity(n, format="csr") for n in self.n]
        ncell = int(np.prod(self.n))
        self._face_shape = []
        self._g, self._aff, self._p, self._div, self._avg = [], [], [], [], []
        for a in range(3):
            shape = list(self.n)
            shape[a] += 1
            self._face_shape.append(tuple(shape))
            mask = np.broadcast_to(_along(axes[a]["mask"], a), shape).ravel()
            mats = list(eye)
            mats[a] = axes[a]["af"]
            self._avg.append(_kron3(mats))
            mats = list(eye)
            mats[a] = axes[a]["div"]
            self._div.append(_kron3(mats))
            g_row, aff_row, p_row = [], [], []
            for b in range(3):
                pot, sca = list(eye), list(eye)
                if a == b:
                    pot[a], sca[a] = axes[a]["dfp"], axes[a]["dfs"]
                    g = _kron3(pot)
                    aff = np.broadcast_to(_along(axes[a]["bfp"], a), shape).ravel()
                else:
                    pot[a] = sca[a] = axes[a]["af"]
                    pot[b], sca[b] = axes[b]["dcp"], axes[b]["dcs"]
                    g = sp.csr_matrix(sp.diags(mask) @ _kron3(pot))
                    cell_aff = np.broadcast_to(_along(axes[b]["bcp"], b), self.n)
                    aff = mask * (self._avg[a] @ cell_aff.ravel())
                g_row.append(g)
                aff_row.append(np.ascontiguousarray(aff))
                p_row.append(_kron3(sca))
            self._g.append(g_row)
            self._aff.append(aff_row)
            self._p.append(p_row)
        self._dcp, self._bcp, self._dcs = [], [], []
        for b in range(3):
            pot, sca = list(eye), list(eye)
            pot[b], sca[b] = axes[b]["dcp"], axes[b]["dcs"]
            self._dcp.append(_kron3(pot))
            self._dcs.append(_kron3(sca))
            self._bcp.append(np.broadcast_to(_along(axes[b]["bcp"], b), self.n).ravel())
        self._build_poisson_pattern(ncell)

    # -- set-up ---------------------------------------------------------------------

    def __post_init__(self) -> None:
        """Build the grid, the field on the faces and the sparse operators."""
        convert_units(self)
        if not callable(self.momentum_rate):
            self.momentum_rate = to_unit(self.momentum_rate, "m^3 / s", "momentum_rate")
        if self.nx < 4 or self.ny < 4:
            raise ValueError("need at least 4 cells along x and y")
        if self.z_boundary not in ("closed", "periodic"):
            raise ValueError('z_boundary must be "closed" or "periodic"')
        if self.nz < (2 if self.z_boundary == "closed" else 1):
            raise ValueError("need at least 2 cells along closed z (1 if periodic)")
        self.metal = None
        self.n = (self.nx, self.ny, self.nz)
        self.d = (
            self.length_x / self.nx,
            self.length_y / self.ny,
            self.length_z / self.nz,
        )
        self.dx, self.dy, self.dz = self.d
        self.x = (np.arange(self.nx) + 0.5) * self.dx
        self.y = (np.arange(self.ny) + 0.5) * self.dy
        self.z = (np.arange(self.nz) + 0.5) * self.dz
        self.ion_mass = self.ion_mass_u * ATOMIC_MASS - ELECTRON_MASS
        self._k0 = 1.0 if callable(self.momentum_rate) else float(self.momentum_rate)
        self._periodic = (False, True, self.z_boundary == "periodic")
        self._field_function = self._field_callable()
        # the unit vector and omega_ce on the faces of each axis, and on the cells
        xf = np.arange(self.nx + 1) * self.dx
        zf = np.arange(self.nz + 1) * self.dz
        positions = ((xf, self.z), (self.x, self.z), (self.x, zf))
        self._bhat, self._omega = [], []
        for xs, zs in positions:
            bhat, omega = self._field_at(xs, zs)
            self._bhat.append(bhat)
            self._omega.append(omega)
        self._b_cells = self._field_components(self.x, self.z)
        self._build_operators()

    # -- states ---------------------------------------------------------------------

    def initial_state(
        self,
        density: float | np.ndarray = 1.0e15,
        electron_temperature: float | None = None,
        gas_density: float | np.ndarray | None = None,
        potential: np.ndarray | None = None,
    ) -> DriftFluid3DState:
        """A quasi-neutral plasma of ``density`` (a number or an ``(nx, ny, nz)`` array).

        The potential is the vacuum one (linear between the electrodes) unless given. The
        arguments take Quantities or strings such as ``"1e15 m^-3"`` too.
        """
        density = to_array(density, "m^-3", "density")
        te = to_array(electron_temperature, "eV", "electron_temperature")
        gas_density = to_array(gas_density, "m^-3", "gas_density")
        potential = to_array(potential, "V", "potential")
        shape = self.n
        n = np.broadcast_to(np.asarray(density, dtype=float), shape).copy()
        if te is None:
            te = self.electron_temperature if self.electron_temperature else 3.0
        gas = self.gas_density if gas_density is None else gas_density
        if potential is None:
            if self.field_bc is not None:
                profile = -self.field_bc * self.x
            else:
                profile = -self.voltage * (1.0 - self.x / self.length_x)
            potential = np.broadcast_to(profile[:, None, None], shape)
        return DriftFluid3DState(
            self.x,
            self.y,
            self.z,
            n,
            n.copy(),
            np.zeros((3, *shape)),
            np.broadcast_to(np.asarray(gas, dtype=float), shape).copy(),
            np.broadcast_to(np.asarray(te, dtype=float), shape).copy(),
            np.asarray(potential, dtype=float).copy(),
        )

    # -- transport coefficients -------------------------------------------------------

    def _mobility_row(self, a: int, gas_face: np.ndarray) -> list[np.ndarray]:
        """``M_ab`` for ``b = 0, 1, 2`` on the faces normal to axis ``a``."""
        omega = self._omega[a]
        nu = np.maximum(self._k0 * gas_face + self._bohm_nu(omega), 1.0)
        mu_perp = E * nu / (ELECTRON_MASS * (nu**2 + omega**2))
        mu_par = E / (ELECTRON_MASS * nu)
        h = omega / nu
        return [
            _tensor_entry(a, b, self._bhat[a], h, mu_perp, mu_par) for b in range(3)
        ]

    def _hall_row(self, a: int, gas_face: np.ndarray) -> list[np.ndarray]:
        """The antisymmetric (Hall) part ``mu_perp h [b]_x`` of ``M_ab`` on the faces of ``a``."""
        omega = self._omega[a]
        nu = np.maximum(self._k0 * gas_face + self._bohm_nu(omega), 1.0)
        mu_perp = E * nu / (ELECTRON_MASS * (nu**2 + omega**2))
        h = omega / nu
        row = []
        for b in range(3):
            if b == a:
                row.append(np.zeros_like(mu_perp * h))
            else:
                c, sign = _HALL[(a, b)]
                row.append(sign * mu_perp * h * self._bhat[a][c])
        return row

    def _face(self, a: int, values: np.ndarray) -> np.ndarray:
        """``values`` (on the faces of axis ``a``, flat) shaped as the faces."""
        return values.reshape(self._face_shape[a])

    def _joule_heating(self, gam, n_faces, faces, cells, gas) -> np.ndarray:
        """``-Gamma . E`` on the cells (eV m^-3 s^-1), without the E x B drift.

        As `fluidplasma.driftfluid2d.DriftFluid2D._joule_heating`: the E x B part of the flux,
        ``-mu_perp h n b x E``, does no work, but its face fluxes times the cell field do not
        cancel, so it is taken off the faces (not the electrode faces) before the fluxes are
        averaged onto the cells.
        """
        joule = np.zeros(self.n)
        for a in range(3):
            gas_face = self._face(a, self._avg[a] @ gas.ravel())
            hall = self._hall_row(a, gas_face)
            exb = -sum(hall[b] * n_faces[a] * faces[a][b] for b in range(3))
            exb = np.broadcast_to(exb, self._face_shape[a]).copy()
            if a == 0:
                exb[[0, -1]] = 0.0
            if a == 2 and self.z_boundary == "closed":
                exb[:, :, [0, -1]] = 0.0
            g = np.moveaxis(gam[a] - exb, a, 0)
            centre = np.moveaxis(0.5 * (g[:-1] + g[1:]), 0, a)
            joule = joule - centre * cells[a]
        return joule

    def _fields(self, phi: np.ndarray):
        """``(E_face, E_cell)``: ``E_face[a][b]`` on the faces of axis ``a``, ``E_cell[b]``."""
        flat = phi.ravel()
        faces = [
            [self._face(a, -(self._g[a][b] @ flat + self._aff[a][b])) for b in range(3)]
            for a in range(3)
        ]
        cells = [
            -(self._dcp[b] @ flat + self._bcp[b]).reshape(self.n) for b in range(3)
        ]
        return faces, cells

    def _pressure_gradients(self, p: np.ndarray):
        """``grad p`` on the faces: ``[a][b]``, scaled by ``diamagnetic``."""
        flat = p.ravel()
        return [
            [self.diamagnetic * self._face(a, self._p[a][b] @ flat) for b in range(3)]
            for a in range(3)
        ]

    def _transport(self, gas: np.ndarray, lagged):
        """Mobility rows on the faces and the upwind directions of the lagged drift."""
        rows, positive = [], []
        for a in range(3):
            gas_face = self._face(a, self._avg[a] @ gas.ravel())
            row = self._mobility_row(a, gas_face)
            drift = -sum(row[b] * lagged[a][b] for b in range(3))
            rows.append(row)
            positive.append(np.broadcast_to(drift > 0.0, self._face_shape[a]))
        return rows, positive

    def _electron_like_flux(self, n, te, faces, rows, positive, scale=1.0):
        """``Gamma_a = -scale sum_b M_ab (n_a E_ab + d_b(n T_e))`` on the faces of each axis."""
        grads = self._pressure_gradients(n * te)
        fluxes, densities = [], []
        for a in range(3):
            n_face = np.maximum(
                _upwind3_faces(n, positive[a], a, self._periodic[a]), 0.0
            )
            flux = -scale * sum(
                rows[a][b] * (n_face * faces[a][b] + grads[a][b]) for b in range(3)
            )
            fluxes.append(np.broadcast_to(flux, self._face_shape[a]).copy())
            densities.append(n_face)
        if self.z_boundary == "closed":
            fluxes[2][:, :, [0, -1]] = 0.0
        return fluxes, densities, grads

    def _ion_fluxes(self, ni: np.ndarray, velocity: np.ndarray) -> list[np.ndarray]:
        """First-order upwind ion fluxes on the faces of each axis.

        Outflow only through the electrodes, none through closed walls.
        """
        out = []
        for a in range(3):
            n = np.moveaxis(ni, a, 0)
            v = np.moveaxis(velocity[a], a, 0)
            m = n.shape[0]
            if self._periodic[a]:
                vf = 0.5 * (v + np.roll(v, 1, axis=0))
                nf = np.where(vf > 0.0, np.roll(n, 1, axis=0), n)
                flux = nf * vf
                flux = np.concatenate([flux, flux[:1]])
            else:
                flux = np.empty((m + 1, *n.shape[1:]))
                vf = 0.5 * (v[1:] + v[:-1])
                flux[1:m] = np.where(vf > 0.0, n[:-1], n[1:]) * vf
                if a == 0:
                    flux[0] = n[0] * np.minimum(v[0], 0.0)
                    flux[m] = n[-1] * np.maximum(v[-1], 0.0)
                else:
                    flux[[0, m]] = 0.0
            out.append(np.moveaxis(flux, 0, a))
        return out

    def _divergence(self, fluxes) -> np.ndarray:
        total = self._div[0] @ fluxes[0].ravel()
        for a in (1, 2):
            total = total + self._div[a] @ fluxes[a].ravel()
        return total.reshape(self.n)

    def _cathode_flux(self, ion_flux, ne=None, te=None, rows=None, lagged=None):
        """Electron flux into the domain at the cathode for the ion flux ``ion_flux`` (< 0).

        With ``cathode_absorbs`` (and the state, mobility rows and lagged field) the drift
        of the first cell into the cathode is taken off.
        """
        if self.cathode_current_density is not None:
            emitted = np.full_like(ion_flux, self.cathode_current_density / E)
        else:
            emitted = -self.secondary_emission * ion_flux
        if not self.cathode_absorbs or ne is None or rows is None or lagged is None:
            return emitted
        assert te is not None
        grads = self._pressure_gradients(ne * te)
        drift = -sum(
            rows[0][b][0] * (ne[0] * lagged[0][b][0] + grads[0][b][0]) for b in range(3)
        )
        return emitted + np.minimum(drift, 0.0)

    def _anode_flux(self, ne, te, rows, lagged):
        """Electron flux out through the anode face (outflow only), as in `DriftFluid2D`."""
        grads = self._pressure_gradients(ne * te)
        flux = -sum(
            rows[0][b][-1] * (ne[-1] * lagged[0][b][-1] + grads[0][b][-1])
            for b in range(3)
        )
        flux = np.broadcast_to(flux, ne[-1].shape)
        mean_speed = np.sqrt(8.0 * E * te[-1] / (np.pi * ELECTRON_MASS))
        if self.anode_sheath:
            drop = np.maximum(0.5 * self.dx * lagged[0][0][-1], 0.0)
            barrier = np.exp(-drop / np.maximum(te[-1], TE_FLOOR))
            flux = np.maximum(flux, 0.0) + 0.25 * ne[-1] * mean_speed * barrier
        elif self.anode_thermal_flux:
            flux = flux + 0.5 * ne[-1] * mean_speed
        return np.maximum(flux, 0.0)

    # -- the potential ----------------------------------------------------------------

    @profile("fluidplasma.DriftFluid3D.solve_potential", tags=_PROFILE_TAGS)
    def _solve_potential(self, ne, ni, te, dtau, ion_fluxes, rows, positive, lagged):
        """Implicit-permittivity Poisson solve for the potential at the end of an Euler step."""
        grads = self._pressure_gradients(ne * te)
        coefficients, known = [], []
        for a in range(3):
            shape = self._face_shape[a]
            n_face = np.maximum(
                _upwind3_faces(ne, positive[a], a, self._periodic[a]), 0.0
            )
            sigma = E * n_face
            if not self._periodic[a]:  # no conduction through the ends
                ends = np.moveaxis(sigma, a, 0)
                ends[[0, -1]] = 0.0
            for b in range(3):
                c = dtau * sigma * rows[a][b] + (EPSILON_0 if a == b else 0.0)
                coefficients.append(np.broadcast_to(c, shape).ravel())
            current = E * ion_fluxes[a] + E * sum(
                rows[a][b] * grads[a][b] for b in range(3)
            )
            known.append(np.broadcast_to(current, shape).copy())
        anode = self._anode_flux(ne, te, rows, lagged)
        cathode = self._cathode_flux(ion_fluxes[0][0], ne, te, rows, lagged)
        known[0][0] = E * ion_fluxes[0][0] - E * cathode
        known[0][-1] = E * ion_fluxes[0][-1] - E * anode
        if self.z_boundary == "closed":
            known[2][:, :, [0, -1]] = 0.0
        rho = E * (ni - ne).ravel()
        src = self.external_sources.get("ni", 0.0) - self.external_sources.get(
            "ne", 0.0
        )
        rho = rho + dtau * E * np.ravel(np.broadcast_to(src, self.n))
        rhs = rho - dtau * self._divergence(known).ravel()
        index = 0
        for a in range(3):
            for b in range(3):
                if np.any(self._aff[a][b]):
                    rhs = rhs + self._div[a] @ (coefficients[index] * self._aff[a][b])
                index += 1
        matrix = sp.csc_matrix(
            (
                self._pat_b @ np.concatenate(coefficients),
                (self._pat_rows, self._pat_cols),
            ),
            shape=(self._ncell, self._ncell),
        )
        if self.field_bc is not None:  # no Dirichlet boundary: pin cell 0
            matrix = matrix.tolil()
            matrix[0, 0] = matrix[0, 0] * (1.0 + 1e8)
            matrix = matrix.tocsc()
            rhs[0] = 0.0
        return self._solve_linear(matrix, rhs).reshape(self.n)

    # -- the right-hand side -----------------------------------------------------------

    def _advect(self, f: np.ndarray, velocity) -> np.ndarray:
        """``v . grad f`` by first-order upwind; zero gradient at bounded ends."""
        out = np.zeros_like(f)
        for a in range(3):
            if self._periodic[a]:
                fm, fp = np.roll(f, 1, axis=a), np.roll(f, -1, axis=a)
            else:
                g = np.moveaxis(f, a, 0)
                fm = np.moveaxis(np.concatenate([g[:1], g[:-1]]), 0, a)
                fp = np.moveaxis(np.concatenate([g[1:], g[-1:]]), 0, a)
            d = self.d[a]
            out = out + velocity[a] * np.where(
                velocity[a] > 0.0, (f - fm) / d, (fp - f) / d
            )
        return out

    def _ion_momentum(self, n, velocity, gas, cells):
        """``d v / d t`` of the ions: field, friction, pressure and upwind advection."""
        n_safe = np.maximum(n, N_FLOOR)
        nu_i = self.ion_friction_rate * gas
        c = E / self.ion_mass
        t_over_m = self.ion_temperature * E / self.ion_mass
        flat = n.ravel()
        out = []
        for b in range(3):
            grad = (self._dcs[b] @ flat).reshape(self.n)
            adv = self._advect(velocity[b], velocity)
            out.append(
                c * cells[b] - t_over_m * grad / n_safe - adv - nu_i * velocity[b]
            )
        return out

    def _rhs(self, u: dict, phi_prev: np.ndarray, dtau: float):
        """Time derivatives of the unknowns and the new potential for an Euler step ``dtau``."""
        ne, ni, gas = u["ne"], u["ni"], u["N"]
        velocity = (u["vx"], u["vy"], u["vz"])
        energy = "w" in u
        te = (
            np.clip(u["w"] / (1.5 * np.maximum(ne, N_FLOOR)), TE_FLOOR, TE_CEIL)
            if energy
            else np.full_like(ne, self.electron_temperature)
        )
        gas_c = self._collision_gas(gas, te)
        lagged, _ = self._fields(phi_prev)
        rows, positive = self._transport(gas_c, lagged)
        ion_fluxes = self._ion_fluxes(ni, np.array(velocity))
        phi = self._solve_potential(
            ne, ni, te, dtau, ion_fluxes, rows, positive, lagged
        )
        faces, cells = self._fields(phi)
        gam, n_faces, _ = self._electron_like_flux(ne, te, faces, rows, positive)
        gam[0][0] = self._cathode_flux(ion_fluxes[0][0], ne, te, rows, lagged)
        gam[0][-1] = self._anode_flux(ne, te, rows, lagged)
        rate = self.ionization_rate(te) * gas * ne
        du = {
            "ne": -self._divergence(gam) + rate,
            "ni": -self._divergence(ion_fluxes) + rate,
            "N": -self.depletion * rate + self.refill_rate * (self.gas_density - gas),
        }
        du["vx"], du["vy"], du["vz"] = self._ion_momentum(ni, velocity, gas, cells)
        if energy:
            q, _, _ = self._electron_like_flux(
                1.5 * ne * te, te, faces, rows, positive, scale=5.0 / 3.0
            )
            emitted = self._cathode_flux(ion_fluxes[0][0])
            q[0][0] = 2.0 * self.secondary_energy_ev * emitted + 2.0 * te[0] * (
                gam[0][0] - emitted
            )
            q[0][-1] = 2.0 * te[-1].mean() * np.maximum(gam[0][-1], 0.0)
            joule = self._joule_heating(gam, n_faces, faces, cells, gas_c)
            loss = self._energy_loss(ne, te, gas, gas_c)
            du["w"] = -self._divergence(q) + self.heating_scale * joule - loss
            te_up = te * 1.001
            dloss = (
                self._energy_loss(ne, te_up, gas, self._collision_gas(gas, te_up))
                - loss
            ) / (1.5 * np.maximum(ne, N_FLOOR) * 0.001 * te)
            du["_dloss"] = np.maximum(dloss, 0.0)
        for key, source in self.external_sources.items():
            if key in du:
                du[key] = du[key] + source
        return du, phi

    # -- time stepping -----------------------------------------------------------------

    def _pack(self, state: DriftFluid3DState) -> dict:
        u = {
            "ne": state.electron_density.copy(),
            "ni": state.ion_density.copy(),
            "vx": state.ion_velocity[0].copy(),
            "vy": state.ion_velocity[1].copy(),
            "vz": state.ion_velocity[2].copy(),
            "N": state.gas_density.copy(),
        }
        if self.electron_temperature is None:
            u["w"] = 1.5 * state.electron_density * state.electron_temperature
        return u

    def _unpack(self, u: dict, phi: np.ndarray, time: float) -> DriftFluid3DState:
        if "w" in u:
            te = np.clip(
                u["w"] / (1.5 * np.maximum(u["ne"], N_FLOOR)), TE_FLOOR, TE_CEIL
            )
        else:
            te = np.full_like(u["ne"], self.electron_temperature)
        return DriftFluid3DState(
            self.x,
            self.y,
            self.z,
            u["ne"],
            u["ni"],
            np.array([u["vx"], u["vy"], u["vz"]]),
            u["N"],
            te,
            phi,
            time,
        )

    @profile("fluidplasma.DriftFluid3D.step", tags=_PROFILE_TAGS)
    def step(self, state: DriftFluid3DState, dt: float) -> DriftFluid3DState:
        """Advance by ``dt`` with SSP-RK3; the potential of the result is that of the last stage."""
        u, phi = self._ssp_rk3(state, dt)
        return self._unpack(u, phi, state.time + dt)

    def suggest_timestep(self, state: DriftFluid3DState, cfl: float = 0.4) -> float:
        """A step with Courant number ``cfl``: electron drift, ions, and diffusion.

        The diffusive limit along axis ``a`` takes ``D_a = (5/3) T_e (M_aa + sum_b
        |(mu_par - mu_perp) b_a b_b|)``, the largest mobility the faces of that axis see:
        the parallel one where the field crosses them.
        """
        faces, _ = self._fields(state.potential)
        gas_c = self._collision_gas(state.gas_density, state.electron_temperature)
        populated = state.electron_density > 1e-3 * state.electron_density.max()
        te = state.electron_temperature[populated].max()
        sound = np.sqrt(
            E
            * (np.max(state.electron_temperature) + self.ion_temperature)
            / self.ion_mass
        )
        advective = diffusive = 0.0
        for a in range(3):
            gas_face = self._face(a, self._avg[a] @ gas_c.ravel())
            row = self._mobility_row(a, gas_face)
            drift = np.abs(sum(row[b] * faces[a][b] for b in range(3))).max()
            speed = max(drift, np.abs(state.ion_velocity[a]).max())
            advective += (speed + sound) / self.d[a]
            omega = self._omega[a]
            nu = np.maximum(self._k0 * gas_face + self._bohm_nu(omega), 1.0)
            spread = E / (ELECTRON_MASS * nu) - E * nu / (
                ELECTRON_MASS * (nu**2 + omega**2)
            )
            bhat = self._bhat[a]
            bound = row[a] + sum(
                np.abs(spread * bhat[a] * bhat[b]) for b in range(3) if b != a
            )
            diffusive += 5.0 / 3.0 * np.max(bound) * te / self.d[a] ** 2
        return float(min(cfl / advective, 0.5 * cfl / diffusive))

    # -- diagnostics ---------------------------------------------------------------------

    def _exb(self, cells) -> np.ndarray:
        bx, by, bz = self._b_cells
        b2 = bx * bx + by * by + bz * bz
        inverse = np.divide(1.0, b2, out=np.zeros_like(b2), where=b2 > 0.0)
        ex, ey, ez = cells
        return np.array(
            [
                (ey * bz - ez * by) * inverse,
                (ez * bx - ex * bz) * inverse,
                (ex * by - ey * bx) * inverse,
            ]
        )

    @profile("fluidplasma.DriftFluid3D.run", tags=_PROFILE_TAGS)
    def run(
        self,
        state: DriftFluid3DState,
        t_end: float,
        dt: float | None = None,
        cfl: float = 0.4,
        record_every: float | None = None,
        probe_x: float | None = None,
        probe_z: float | None = None,
        callback: Callable[[DriftFluid3DState], None] | None = None,
    ) -> Run:
        """Advance ``state`` by ``t_end`` seconds and record the electron density along ``y``.

        As `DriftFluid2D.run`, with the probe at ``(probe_x, probe_z)`` (mid-gap and
        mid-width by default); the result works with `fluidplasma.driftfluid2d.spoke_report`.
        The times and positions take Quantities or strings too.
        """
        t_end = to_unit(t_end, "s", "t_end")
        dt = to_unit(dt, "s", "dt")
        record_every = to_unit(record_every, "s", "record_every")
        probe_x = to_unit(probe_x, "m", "probe_x")
        probe_z = to_unit(probe_z, "m", "probe_z")
        record_every = t_end / 200.0 if record_every is None else record_every
        probe_x = 0.5 * self.length_x if probe_x is None else probe_x
        probe_z = 0.5 * self.length_z if probe_z is None else probe_z
        i = int(np.argmin(np.abs(self.x - probe_x)))
        k = int(np.argmin(np.abs(self.z - probe_z)))
        times, probe = [], []
        series: dict[str, list] = {
            "density_cathode": [],
            "potential": [],
            "e_y": [],
            "v_exb_y": [],
        }

        def record(st: DriftFluid3DState) -> None:
            times.append(st.time)
            probe.append(st.electron_density[i, :, k].copy())
            _, cells = self._fields(st.potential)
            series["density_cathode"].append(st.electron_density[0, :, k].copy())
            series["potential"].append(st.potential[i, :, k].copy())
            series["e_y"].append(cells[1][i, :, k].copy())
            series["v_exb_y"].append(self._exb(cells)[1][i, :, k].copy())

        next_record = state.time
        t_stop = state.time + t_end
        steps = 0
        step_size = dt if dt is not None else self.suggest_timestep(state, cfl)
        while state.time < t_stop - 1e-15 * t_end:
            if state.time >= next_record - 1e-12 * record_every:
                record(state)
                next_record += record_every
                if callback is not None:
                    callback(state)
            if dt is None and steps % 20 == 0:
                step_size = self.suggest_timestep(state, cfl)
            h = min(step_size, t_stop - state.time, next_record - state.time)
            h = max(h, 1e-3 * step_size)
            state = self.step(state, h)
            steps += 1
            if not np.all(np.isfinite(state.potential)):
                raise FloatingPointError(f"the run diverged at t = {state.time:.3e} s")
        record(state)
        probe_arr = np.array(probe)
        return Run(
            np.array(times),
            probe_arr,
            float(self.x[i]),
            mode_amplitudes(probe_arr),
            state,
            steps,
            self.length_y,
            {key: np.array(value) for key, value in series.items()},
        )

    def magnetic_field_cells(self) -> np.ndarray:
        """``(B_x, B_y, B_z)`` at the cell centres, shape ``(3, nx, 1, nz)`` (T)."""
        return np.array(self._b_cells)

    def exb_velocity(self, state: DriftFluid3DState) -> np.ndarray:
        """The cell-centre drift ``(E x B) / B^2``, shape ``(3, nx, ny, nz)`` (m/s)."""
        return self._exb(self._fields(state.potential)[1])

    def electric_field(self, state: DriftFluid3DState) -> np.ndarray:
        """The cell-centre electric field, shape ``(3, nx, ny, nz)`` (V/m)."""
        return np.array(self._fields(state.potential)[1])

    def electron_flux(self, state: DriftFluid3DState) -> list[np.ndarray]:
        """The electron flux on the faces of ``x``, ``y`` and ``z`` (m^-2 s^-1).

        The interior flux of the state's own field (electrode faces included, as the
        drift there).
        """
        faces, _ = self._fields(state.potential)
        gas_c = self._collision_gas(state.gas_density, state.electron_temperature)
        rows, positive = self._transport(gas_c, faces)
        gam, _, _ = self._electron_like_flux(
            state.electron_density, state.electron_temperature, faces, rows, positive
        )
        return gam

    def charge_residual(self, state: DriftFluid3DState) -> float:
        """Largest ``|eps0 div E - rho| / (e n)``: how far the state is from Poisson's equation."""
        faces, _ = self._fields(state.potential)
        div_e = self._divergence([faces[a][a] for a in range(3)])
        rho = E * (state.ion_density - state.electron_density)
        scale = E * np.maximum(state.electron_density, N_FLOOR)
        return float(np.max(np.abs(EPSILON_0 * div_e - rho) / scale))
