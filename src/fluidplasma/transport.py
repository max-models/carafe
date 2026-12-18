"""Cross-field electron transport from the moments of a 2D ``(x, y)`` simulation.

The plane is the one of the axial-azimuthal simulations (Charoy's benchmark, Boeuf's
magnetron): ``x`` across the field toward the anode, ``y`` the periodic ``E x B``
direction, ``B = B_z(x) z``. Averaging the ``y`` component of the momentum equation of a
species over ``y`` (``<.>``, periodic so ``<d_y .> = 0``) in flux form gives an exact
identity for its ``y``-averaged flux across ``B``, ``Gamma_x = <n u_x>``::

    q B_z <n u_x> = q <n E_y> - m nu <n u_y> - m d_t <n u_y> - m d_x <n v_x v_y>

(``<n E_y> = <dn dE_y>`` since ``<E_y> = 0``): the fluctuation-driven ``E x B`` flux,
the collisional (Pedersen) flux, the inertia and the divergence of the full second
moment, which is the pressure tensor over the mass plus the convective ``n u_x u_y``.
`momentum_budget` evaluates every term from the moments a PIC run deposits
(picnic's ``MomentRecorder``) and returns them as fluxes on ``(t, x)``, with the
residual of the identity, so that the budget is checked rather than assumed, and the
``E x B`` term split into a spoke band and the rest (an exact Parseval split of the
correlator). `loop_identity` checks ``<n E_y> = <phi d_y n>``, the identity
behind the spoke-front picture of the transport (the flux as the correlation of the
potential with the azimuthal density gradient), and `mode_fluxes` resolves the
``E x B`` flux by azimuthal mode with the phase between density and potential.

Input: a dataset with dims ``t``, ``x``, ``y`` (``y`` periodic, uniform) holding
``density``, ``flux_x``, ``flux_y``, ``moment_xy`` (``n <v_x v_y>``) of one species,
``e_field_y``, ``potential`` and ``b_field_z`` (``x`` or ``(x, y)``); the species'
``mass`` and ``charge`` as arguments or dataset attributes. Collisions enter through
``collision_frequency``, a number or an array over ``x`` or ``(t, x)``; a collisionless
run has none.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import xarray as xr
from methodcard import method
from plasma_params.units import to_array
from plasmacoll.constants import ELECTRON_MASS, ELEMENTARY_CHARGE
from plasmacoll.rates import rate_coefficient
from scipy.integrate import cumulative_trapezoid

__all__ = [
    "loop_identity",
    "mode_fluxes",
    "momentum_budget",
    "momentum_transfer_frequency",
]

E = ELEMENTARY_CHARGE


def _species(ds: xr.Dataset, species: str | None) -> tuple[xr.Dataset, int]:
    """The moments of one species (``species`` dim dropped) and its index in the dataset."""
    if "species" not in ds.dims:
        return ds, 0
    names = list(ds.coords["species"].values) if "species" in ds.coords else []
    if species is None:
        if ds.sizes["species"] != 1:
            raise ValueError("several species in the dataset: name one")
        return ds.isel(species=0), 0
    if names and species in names:
        return ds.sel(species=species), names.index(species)
    raise KeyError(f"no species {species!r} in the dataset")


def _mass_charge(
    ds: xr.Dataset, index: int, mass: float | None, charge: float | None
) -> tuple[float, float]:
    """``(mass, charge)`` from the arguments or the dataset's attributes (one value or one per species)."""
    values = []
    for given, key, default in ((mass, "mass", ELECTRON_MASS), (charge, "charge", -E)):
        value = np.asarray(ds.attrs.get(key, default) if given is None else given)
        values.append(float(value[index] if value.ndim else value))
    return values[0], values[1]


def _b_field(ds: xr.Dataset) -> xr.DataArray:
    b = ds["b_field_z"]
    return b.mean("y") if "y" in b.dims else b


def _correlation(
    a: xr.DataArray, b: xr.DataArray, modes: slice | None = None
) -> xr.DataArray:
    """``<a b>`` over ``y`` from the spectra (Parseval), optionally over a band of modes.

    The band ``modes`` is a slice of the non-negative mode numbers ``m``; ``m = 0`` is
    the product of the means, the others count twice (``+m`` and ``-m``).
    """
    n = a.sizes["y"]
    fa = np.fft.rfft(a.values, axis=a.dims.index("y"))
    fb = np.fft.rfft(b.values, axis=b.dims.index("y"))
    product = (fa * np.conj(fb)).real / n**2
    axis = a.dims.index("y")
    product = np.moveaxis(product, axis, -1)
    weights = np.full(product.shape[-1], 2.0)
    weights[0] = 1.0
    if n % 2 == 0:
        weights[-1] = 1.0  # the Nyquist mode appears once
    if modes is not None:
        keep = np.zeros_like(weights)
        keep[modes] = 1.0
        weights = weights * keep
    out = (product * weights).sum(axis=-1)
    dims = tuple(d for d in a.dims if d != "y")
    return xr.DataArray(
        out, dims=dims, coords={d: a.coords[d] for d in dims if d in a.coords}
    )


@method(
    equations={
        "identity": r"q B_z\langle n u_x\rangle = q\langle n E_y\rangle - m\nu\langle n u_y\rangle - m\,\partial_t\langle n u_y\rangle - m\,\partial_x\langle n v_x v_y\rangle",
        "exb": r"\langle n E_y\rangle = \langle\delta n\,\delta E_y\rangle = \sum_m \text{its Fourier modes (spoke band and rest)}",
        "hall": r"\Omega_\mathrm{eff} = \frac{|\langle n u_y\rangle|}{|\langle n u_x\rangle|}",
    },
    assumptions=(
        r"$y$ periodic and uniform, $\langle\cdot\rangle$ the $y$ average; the residual is checked, not assumed (deposit and leapfrog stagger)",
        r"a diagnostic of PIC moments, not a model",
    ),
)
def momentum_budget(
    ds: xr.Dataset,
    *,
    species: str | None = None,
    mass: float | None = None,
    charge: float | None = None,
    collision_frequency: float | xr.DataArray = 0.0,
    spoke_modes: int | None = None,
    smooth: int | None = None,
    integrated: bool = False,
) -> xr.Dataset:
    """The terms of the ``y``-averaged momentum identity as fluxes across ``B``.

    Every variable is a particle flux density along ``x`` (m^-2 s^-1) on ``(t, x)``:
    ``flux`` (``<n u_x>`` measured), ``exb`` (``<n E_y> / B``), ``collisional``
    (``-m nu <n u_y> / (q B)``), ``inertial`` (``-m d_t <n u_y> / (q B)``), ``stress``
    (``-m d_x <n v_x v_y> / (q B)``, split into ``pressure`` and ``convective`` with
    ``<n u_x u_y>``), their ``sum`` and the ``residual`` ``flux - sum`` (zero for an
    exact momentum balance up to the deposit and the leapfrog stagger). With
    ``spoke_modes`` the ``E x B`` term is also given as ``exb_spoke`` (modes
    ``|m| <= spoke_modes``) and ``exb_rest``. ``hall_parameter`` is
    ``|<n u_y>| / |<n u_x>|``, the effective Hall parameter (Bohm: 16).

    ``smooth`` (an odd number of cells) applies a centred box average along ``x`` to
    the terms. ``integrated=True`` returns the terms integrated over ``x`` from the first
    node (units ``1/(m s)``); the stress terms are integrated by parts from the second
    moment, so no derivative of the noisy moment is taken.
    """
    ds, index = _species(ds, species)
    mass, charge = _mass_charge(ds, index, mass, charge)
    b = _b_field(ds)
    n, nux, nuy = ds["density"], ds["flux_x"], ds["flux_y"]
    if smooth is not None and (int(smooth) < 1 or int(smooth) % 2 == 0):
        raise ValueError("smooth must be an odd number of cells >= 1")
    flux = nux.mean("y")
    momentum = nuy.mean("y")
    exb = _correlation(n, ds["e_field_y"]) / b
    factor = -mass / (charge * b)
    nu = collision_frequency
    if isinstance(nu, xr.DataArray):
        nu = nu.broadcast_like(momentum) if set(nu.dims) <= set(momentum.dims) else nu
    collisional = factor * nu * momentum
    inertial = (
        factor * momentum.differentiate("t")
        if ds.sizes.get("t", 1) > 1
        else xr.zeros_like(momentum)
    )
    second = ds["moment_xy"].mean("y")
    with np.errstate(divide="ignore", invalid="ignore"):
        convective_point = (nux * nuy / n).where(n > 0, 0.0)
    x = np.asarray(ds["x"].values, dtype=float) if "x" in ds.coords else None
    if integrated and x is None:
        raise ValueError("integrated=True needs the x coordinate")

    def integrate(da: xr.DataArray) -> xr.DataArray:
        if x is None:
            raise ValueError("integrated=True needs the x coordinate")
        axis = da.dims.index("x")
        values = cumulative_trapezoid(da.values, x, axis=axis, initial=0.0)
        return xr.DataArray(values, dims=da.dims, coords=da.coords)

    def integrate_derivative(da: xr.DataArray) -> xr.DataArray:
        # integral of factor * d_x(da): the boundary term minus the integral
        # against d_x(factor), so da is not differentiated
        edge = factor * da
        boundary = edge - edge.isel(x=0)
        return boundary - integrate(da * factor.differentiate("x"))

    if integrated:
        convective_values = convective_point.mean("y")
        pressure_values = second - convective_values
        pressure = integrate_derivative(pressure_values)
        convective = integrate_derivative(convective_values)
        stress = pressure + convective
        flux = integrate(flux)
        exb = integrate(exb)
        collisional = integrate(collisional)
        inertial = integrate(inertial)
        momentum_integrated = integrate(momentum)
    else:
        convective = factor * convective_point.mean("y").differentiate("x")
        pressure = factor * (second - convective_point.mean("y")).differentiate("x")
        stress = pressure + convective
        momentum_integrated = momentum
    total = exb + collisional + inertial + stress
    out = xr.Dataset(
        {
            "flux": flux,
            "exb": exb,
            "collisional": collisional,
            "inertial": inertial,
            "stress": stress,
            "pressure": pressure,
            "convective": convective,
            "sum": total,
            "residual": flux - total,
            "hall_parameter": abs(momentum_integrated) / abs(flux).where(abs(flux) > 0),
        }
    )
    if spoke_modes is not None:
        spoke = _correlation(n, ds["e_field_y"], slice(0, spoke_modes + 1)) / b
        if integrated:
            spoke = integrate(spoke)
        out["exb_spoke"] = spoke
        out["exb_rest"] = exb - spoke
    if smooth is not None and int(smooth) > 1:
        window = int(smooth)
        for name in list(out.data_vars):
            if name == "hall_parameter":
                continue
            out[name] = (
                out[name]
                .rolling(x=window, center=True, min_periods=1)
                .mean()
                .transpose(*out[name].dims)
            )
        out["hall_parameter"] = (
            out["hall_parameter"]
            .rolling(x=window, center=True, min_periods=1)
            .mean()
            .transpose("t", "x")
            if "t" in out["hall_parameter"].dims
            else out["hall_parameter"]
            .rolling(x=window, center=True, min_periods=1)
            .mean()
        )
    units = "1/(m s)" if integrated else "1/(m^2 s)"
    for name in out.data_vars:
        if name != "hall_parameter":
            out[name].attrs["units"] = units
    out.attrs = {"mass": mass, "charge": charge}
    return out.transpose("t", "x", ...) if "t" in out.dims else out


def momentum_transfer_frequency(
    gas_density: Any,
    electron_temperature: Any,
    cross_section: Any,
    *,
    reduced_mass: float = ELECTRON_MASS,
    incident_mass: float | None = None,
) -> Any:
    """The electron-neutral momentum-transfer frequency ``nu = n_g <sigma_m v>`` (1/s).

    The Monte Carlo collisions' rate for the momentum-transfer cross section
    ``cross_section`` (a `plasmacoll.CrossSection`, lab or centre-of-mass frame as in
    `plasmacoll.rate_coefficient`) at electron temperature ``electron_temperature``
    (eV) and neutral gas density ``gas_density`` (m^-3), both possibly arrays on the
    grid. The result broadcasts over ``gas_density`` and ``electron_temperature``.
    """
    density = to_array(gas_density, "1/m^3", "gas_density")
    rate = rate_coefficient(
        cross_section,
        electron_temperature,
        reduced_mass,
        incident_mass=incident_mass,
    )
    return np.asarray(density) * np.asarray(rate)


@method(
    equations={
        "identity": r"\langle n E_y\rangle = \langle\phi\,\partial_y n\rangle \quad (E_y = -\partial_y\phi, \text{ periodic } y)",
    },
    assumptions=(r"integration by parts over the periodic $y$",),
)
def loop_identity(
    ds: xr.Dataset, *, species: str | None = None, derivative: str = "centred"
) -> xr.Dataset:
    """``<n E_y> / B`` against ``<phi d_y n> / B``: the loop identity of the spoke front.

    Both are the ``E x B`` flux across ``B`` (m^-2 s^-1) on ``(t, x)``, equal for a
    periodic ``y`` with ``E_y = -d_y phi`` when ``d_y n`` is taken with the same
    discrete derivative as the field: ``derivative="centred"`` (the second-order
    difference of a PIC field solver, exact to rounding then) or ``"spectral"`` (exact
    for smooth fields; for a field differenced on the grid it differs by the factor
    ``sin(k dy) / (k dy)`` of the short waves, which is what the ``difference`` then
    measures).
    """
    ds, _ = _species(ds, species)
    b = _b_field(ds)
    n, phi = ds["density"], ds["potential"]
    from_field = _correlation(n, ds["e_field_y"]) / b
    dy = float(n["y"][1] - n["y"][0])
    if derivative == "centred":
        dn = (n.roll(y=-1) - n.roll(y=1)) / (2 * dy)
    elif derivative == "spectral":
        k = 2 * np.pi * np.fft.rfftfreq(n.sizes["y"], dy)
        axis = n.dims.index("y")
        spectrum = np.fft.rfft(n.values, axis=axis)
        shape = [1] * spectrum.ndim
        shape[axis] = k.size
        values = np.fft.irfft(
            1j * k.reshape(shape) * spectrum, n=n.sizes["y"], axis=axis
        )
        dn = xr.DataArray(values, dims=n.dims, coords=n.coords)
    else:
        raise ValueError("derivative is 'centred' or 'spectral'")
    from_potential = _correlation(phi, dn) / b
    out = xr.Dataset(
        {
            "exb_from_field": from_field,
            "exb_from_potential": from_potential,
            "difference": from_field - from_potential,
        }
    )
    return out.transpose("t", "x", ...) if "t" in out.dims else out


def mode_fluxes(
    ds: xr.Dataset, *, species: str | None = None, modes: int = 8
) -> xr.Dataset:
    """The ``E x B`` flux by azimuthal mode and the phase between density and potential.

    ``exb_mode`` (``m = 1 .. modes``, m^-2 s^-1 on ``(t, x, m)``) sums to the ``E x B``
    term of `momentum_budget` without ``m = 0``; ``phase`` is ``arg(phi_m n_m*)``
    (rad), the angle by which the potential pattern is shifted against the density
    pattern (``n ~ cos(k y)``, ``phi ~ cos(k y + phase)``: the potential maximum sits
    ``phase / k`` before the density maximum along ``y``), which sets the sign and size
    of each mode's flux, ``|n_m| |phi_m| k_m sin(phase) / (2 B)`` for the ``E x B``
    part; ``density_amplitude`` and ``potential_amplitude`` are the amplitudes of the
    modes (half the peak-to-peak).
    """
    ds, _ = _species(ds, species)
    b = _b_field(ds)
    n, phi, ey = ds["density"], ds["potential"], ds["e_field_y"]
    axis = n.dims.index("y")
    ny = n.sizes["y"]
    fn = (
        np.moveaxis(np.fft.rfft(n.values, axis=axis), axis, -1)[..., 1 : modes + 1] / ny
    )
    fphi = (
        np.moveaxis(np.fft.rfft(phi.values, axis=axis), axis, -1)[..., 1 : modes + 1]
        / ny
    )
    fey = (
        np.moveaxis(np.fft.rfft(ey.values, axis=axis), axis, -1)[..., 1 : modes + 1]
        / ny
    )
    dims = tuple(d for d in n.dims if d != "y") + ("m",)
    coords = {d: n.coords[d] for d in n.dims if d != "y" and d in n.coords}
    coords["m"] = np.arange(1, modes + 1)
    bb = b.values[..., None] if b.ndim else b.values
    return xr.Dataset(
        {
            "exb_mode": (
                dims,
                2 * (fn * np.conj(fey)).real / bb,
                {"units": "1/(m^2 s)"},
            ),
            "phase": (dims, np.angle(fphi * np.conj(fn)), {"units": "rad"}),
            "density_amplitude": (dims, 2 * np.abs(fn), {"units": "1/m^3"}),
            "potential_amplitude": (dims, 2 * np.abs(fphi), {"units": "V"}),
        },
        coords=coords,
    )
