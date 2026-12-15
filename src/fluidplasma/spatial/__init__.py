"""Spatially resolved models: the inductive RF field of a driver, in a cut, in r–z or in 3D.

Everything that resolves the plane lives here, on one cell grid
(a tensor `fluidplasma.spatial.grid.CellGrid`, or the refined patches of a
`fluidplasma.spatial.patches.PatchGrid`; the only place the geometry and its
metric enter): the magnetoquasistatic field of coil windings, conductors and a
prescribed plasma (`fluidplasma.spatial.inductive`), the plasma region
(`fluidplasma.spatial.regions`) and the coupling of the field to a
power-dependent plasma (`fluidplasma.spatial.coupling`), and the driver plasma as a
multi-species fluid heated by that field (`fluidplasma.spatial.fluid`,
`Fluid`). The 3D field (`fluidplasma.spatial.inductive3d`, step R4) is on
the edges of a Cartesian `fluidplasma.spatial.edges.EdgeGrid`, or of refined
patches (`fluidplasma.spatial.patch_edges.PatchEdgeGrid`, patchwork's edge space). The neutral gas
(H and H2 as two Navier–Stokes fluids, step R3.5: `fluidplasma.spatial.neutrals`,
`NeutralFluid2D`) is on the plasma's cells and coupled to it by
`couple_neutrals`, and the subpackage is the unit a later
split of fluidplasma moves as a whole (the magnetron's
`fluidplasma.DriftFluid2D` is a candidate to join it then).

Shapes are anything with ``contains_points`` (simgeometry shapes, an optional
dependency: ``pip install "fluidplasma[spatial]"``); simgeometry is imported only for the
cut cells of surface-impedance conductors (`fluidplasma.spatial.cutcell`). patchwork, for `fluidplasma.spatial.patches.PatchGrid`, is in the
same extra and imported when a patch grid is made.
"""

from fluidplasma.spatial.coupling import (
    CoupledState,
    DriverCoupling,
    FluidPlasma,
    PlasmaProfile,
    fluid_plasma,
    global_model_plasma,
)
from fluidplasma.spatial.edges import EdgeGrid
from fluidplasma.spatial.fluid import Fluid, FluidState
from fluidplasma.spatial.grid import CellGrid, TransportFaces, stretched_edges
from fluidplasma.spatial.inductive import (
    Conductor,
    InductiveField2D,
    InductiveSolution,
    InductiveState,
    InductiveTimeStepper,
    Winding,
)
from fluidplasma.spatial.inductive3d import (
    Coil3D,
    Conductor3D,
    Feed3D,
    ImpedanceConductor3D,
    InductiveField3D,
    InductiveSolution3D,
)
from fluidplasma.spatial.neutrals import (
    Collision,
    CoupledNeutrals,
    Inlet,
    NeutralFluid2D,
    NeutralSpecies,
    NeutralState,
    Opening,
    couple_neutrals,
    hard_sphere,
)
from fluidplasma.spatial.patch_edges import PatchEdgeGrid
from fluidplasma.spatial.patches import PatchGrid
from fluidplasma.spatial.regions import PlasmaRegion

__all__ = [
    "CellGrid",
    "Coil3D",
    "Collision",
    "Conductor",
    "Conductor3D",
    "CoupledNeutrals",
    "CoupledState",
    "DriverCoupling",
    "EdgeGrid",
    "Feed3D",
    "ImpedanceConductor3D",
    "Fluid",
    "FluidState",
    "FluidPlasma",
    "Inlet",
    "InductiveField2D",
    "InductiveField3D",
    "InductiveSolution",
    "InductiveSolution3D",
    "InductiveState",
    "InductiveTimeStepper",
    "NeutralFluid2D",
    "NeutralSpecies",
    "NeutralState",
    "Opening",
    "PatchEdgeGrid",
    "PatchGrid",
    "PlasmaProfile",
    "PlasmaRegion",
    "TransportFaces",
    "Winding",
    "couple_neutrals",
    "fluid_plasma",
    "global_model_plasma",
    "hard_sphere",
    "stretched_edges",
]
