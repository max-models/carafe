"""1D DC magnetron.

Boeuf's 1D DC magnetron as a fluid: magnetized electrons across a decaying field.

Argon at 0.6 Pa between a cathode at -260 V and a grounded anode 2 cm away, with the
field B = 120 mT exp(-x / 6 mm) perpendicular to the gap; the cathode emits a fixed net
electron current of 0.03 A/m^2 (Boeuf, arXiv:2211.17051). The electrons cross the field
with the classical mobility of their collisions on the argon, so the field is large in
the plasma and the density peaks near mid-gap; the ions fall into a cathode sheath of a
few millimetres. A Hall-parameter closure, ``nu_ano = omega_ce / beta``, adds anomalous
collisions, started from the classical solution. The rates are Lieberman and
Lichtenberg's fits, not the paper's cross sections.
"""

import plasma_plots
import xarray as xr

from fluidplasma import HallParameter
from fluidplasma.magnetron1d import BOEUF, Magnetron1D

classical = Magnetron1D().steady_state()
anomalous = Magnetron1D(anomalous=HallParameter(((0.0, 200.0),))).steady_state(
    classical
)
for name, state in (("classical", classical), ("beta = 200", anomalous)):
    print(
        f"{name:>10}: j_anode = {float(state.anode_current_density):.2f} A/m2 "
        f"(Boeuf {BOEUF['anode_current_density']}), peak n_e = "
        f"{float(state.electron_density.max()):.2e} m^-3, T_e(1.8 cm) = "
        f"{float(state.electron_temperature.interp(x=0.018)):.1f} eV"
    )

runs = xr.concat([classical, anomalous], dim="closure").assign_coords(
    closure=["classical", "beta = 200"]
)
runs = runs.assign_coords(x=runs.x * 1e2, x_face=runs.x_face * 1e2)
runs.x.attrs.update(long_name="x", units="cm")
runs.x_face.attrs.update(long_name="x", units="cm")
with plasma_plots.figure(1, 1, title="Electron density") as fig:
    runs.electron_density.plasma.plot.profiles(x="x", over="closure", ax=fig[0])
with plasma_plots.figure(1, 1, title="Electric field") as fig:
    runs.electric_field.plasma.plot.profiles(x="x_face", over="closure", ax=fig[0])
with plasma_plots.figure(1, 1, title="Electron temperature") as fig:
    runs.electron_temperature.plasma.plot.profiles(x="x", over="closure", ax=fig[0])
