"""Plasma fluid models on patchwork meshes: drift fluids, MHD, and the models around them.

`Fluid1D` resolves a low-temperature plasma along one dimension: drift-diffusion of every
species, the electron energy and Poisson's equation, implicit, with boundaries that can be
changed between steps, and electrons magnetized across a field ``B(x)`` with an anomalous
collision frequency closure (`CrossFieldTransport`, `HallParameter`). `Magnetron1D` is
Boeuf's 1D DC magnetron on it (`fluidplasma.magnetron1d`). The reactions, species and global models it uses are
`globalplasma`'s, whose rates come from plasmacoll's cross sections, the same data its
Monte Carlo collisions use, so a fluid and a kinetic model of the same plasma differ in
their physics, not their data.

The spatially resolved RF models are in `fluidplasma.spatial`: `InductiveField2D`, the
inductive RF field of coil windings, conductors and a prescribed plasma in a 2D cut or in
r–z, with cold or viscous electrons, `DriverCoupling`, that field with a power-dependent
plasma, and `InductiveField3D`, the field in 3D on the edges of a Cartesian grid. `Fluid`,
the driver plasma as a multi-species fluid heated by that field, and the H and H2 neutral
gas coupled to it (`fluidplasma.spatial.neutrals`).

`HallThruster1D` is the 1D axial model of a Hall thruster: neutrals, ions with
momentum and quasineutral electrons with an anomalous collision frequency and an
energy equation with wall losses, the discharge current from the voltage
(`fluidplasma.hall`).
`fluidplasma.quasilinear` turns the linear spectrum of the electron-cyclotron drift and
modified two-stream instabilities (`fluidplasma.dispersion.CyclotronDispersion`) and a
saturation rule into an anomalous electron collision frequency, a first physics-based
closure for that model.

`DriftFluid2D` is the axial-azimuthal plane of a magnetron discharge, a drift fluid with
Hall-tensor electrons, inertial ions, the gas and Poisson's equation, in which spokes grow
(`fluidplasma.driftfluid2d`); `DriftFluid3D` adds the radial direction and a field of any
direction, such as the magnetron's arch (`fluidplasma.driftfluid3d`). `IonizationFront1D`
is a spoke front along the racetrack: kinetic ions, lumped E x B electrons that slow in
a potential hump, and Poisson's equation, whose speed and direction come out of a
relaxation (`fluidplasma.front1d`). `GasWindow` and `GasCoupledDriftFluid` couple the
neutral gas of `gasdynamics` to a plasma model by operator splitting on windows
(`fluidplasma.gas_coupling`), and `fluidplasma.sputter_wind` derives the sputter wind of a
`globalplasma` magnetron from that gas.

`MHD2D` is ideal and resistive MHD in the plane (three velocity and field components) on the patches
of a patchwork hierarchy, the in-plane field from a nodal vector potential so that its
divergence is zero to round-off, refined patches included (`fluidplasma.mhd`). `MHD3D` is the same
in three dimensions, the vector potential on the cell edges (`fluidplasma.mhd3d`).

The solves, time steps and runs carry scope-profiler regions tagged ``"fluidplasma"``,
an opt-in tag: they record nothing unless an application enables it, e.g. with
``scope_profiler.setup(enable_tags=["fluidplasma"])``.
"""

import scope_profiler

from fluidplasma._profiling import _PROFILE_TAGS
from fluidplasma.driftfluid2d import (
    DriftFluid2D,
    DriftFluid2DState,
    SpokeReport,
    spoke_report,
)
from fluidplasma.driftfluid3d import DriftFluid3D, DriftFluid3DState
from fluidplasma.fluid1d import (
    Boundary,
    CrossFieldTransport,
    Fluid1D,
    FluidSpecies,
    FluidState,
    HallParameter,
    PotentialBoundary,
)
from fluidplasma.front1d import FrontState, IonizationFront1D
from fluidplasma.gas_coupling import GasCoupledDriftFluid, GasWindow
from fluidplasma.hall import HallState, HallThruster1D
from fluidplasma.magnetron1d import Magnetron1D
from fluidplasma.mhd import MHD2D
from fluidplasma.mhd3d import MHD3D
from fluidplasma.spatial import (
    CellGrid,
    Conductor,
    DriverCoupling,
    Fluid,
    InductiveField2D,
    InductiveField3D,
    InductiveSolution,
    PlasmaRegion,
    Winding,
)

scope_profiler.register_opt_in_tag(*_PROFILE_TAGS)

__version__ = "0.1.0"

__all__ = [
    "Boundary",
    "CellGrid",
    "Conductor",
    "CrossFieldTransport",
    "DriftFluid2D",
    "DriftFluid2DState",
    "DriftFluid3D",
    "DriftFluid3DState",
    "DriverCoupling",
    "Fluid1D",
    "Fluid",
    "FluidSpecies",
    "FluidState",
    "FrontState",
    "GasCoupledDriftFluid",
    "GasWindow",
    "HallParameter",
    "HallState",
    "HallThruster1D",
    "InductiveField2D",
    "InductiveField3D",
    "InductiveSolution",
    "IonizationFront1D",
    "MHD2D",
    "Magnetron1D",
    "MHD3D",
    "PlasmaRegion",
    "PotentialBoundary",
    "SpokeReport",
    "Winding",
    "spoke_report",
]
