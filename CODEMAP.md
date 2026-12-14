# CODEMAP: carafe

carafe (PyPI `plasma-carafe`, import `carafe`; formerly wellbalanced) holds the fluid and MHD
models of max-models: volume-averaged (0D) global models, 1D/2D/3D drift-diffusion and
drift fluids of low-temperature plasmas (RF drivers, neutralizers, magnetrons, Hall
thrusters), neutral gas dynamics, the inductive RF field of a driver, and ideal/resistive
MHD. It builds on plasmacoll (constants, unit handling, cross sections and rate tables),
cunumpy (dispatch and build cache of the Pyccel kernels), scope-profiler (profiling
regions), methodcard (equations declared on the code) and, through the `spatial` extra,
patchwork (`patchwork-amr`: AMR hierarchies, composite cells/edges, operators) and
simgeometry (shapes); maybempi comes in through cunumpy. picnic uses it as an optional dependency (`Fluid1D` for
fluid-PIC coupling, the neutralizer model).

## Layout

```
src/carafe/
  __init__.py          public API (re-exports), registers the "carafe" profiling tag
  _profiling.py        _PROFILE_TAGS = ("carafe",)
  species.py           Species (name, mass, charge), ELECTRON
  reactions.py         Reaction: stoichiometry, rate K(T), energy exchange; from plasmacoll
  cr.py                hydrogen reaction sets from OpenCR (optional `cr` extra)
  datasets.py          variable() helper, stack(): join scan results into one xarray Dataset
  limiters.py          MUSCL slope limiters (minmod, vanleer, mc, none), LIMITERS dict
  global_model.py      GlobalModel (0D), Chamber, Cusp, GasTemperature, VolumeSource, WallReaction
  driver.py            RFDriver: 0D RF driver = GlobalModel + transformer model of the coil
  neutralizer.py       gas / beam-driven plasma neutralizer: beam charge states + global model
  magnetron.py         Magnetron: global model of the HiPIMS ionization region (Ar, metal)
  irm.py               IonizationRegion: time-dependent ionization region model (IRM), fits to pulses
  spoke_sputtering.py  spoke-resolved target diagnostics of DriftFluid2D(metal=...): recorder, phase, Jensen ratio
  fluid1d.py           Fluid1D: implicit 1D drift-diffusion + electron energy + Poisson
  hall.py              HallThruster1D: 1D axial quasineutral Hall thruster model
  front1d.py           IonizationFront1D: 1D azimuthal spoke front, kinetic ions (patchwork 1D)
  driftfluid2d.py      DriftFluid2D: axial-azimuthal magnetron drift fluid, spoke diagnostics, linear roots
  driftfluid3d.py      DriftFluid3D: the same with the radial direction and a vector B(x, z)
  gas_coupling.py      GasWindow (the gas side of a window coupling, e.g. with picnic), GasCoupledDriftFluid
  gasdynamics.py       GasDynamics: two-species compressible neutral gas on patchwork (1D-3D)
  transport.py         cross-field transport budget from 2D (x, y) moments (any model's output)
  mhd.py               MHD2D: 2.5D ideal/resistive MHD on patchwork, CT via nodal A_z
  mhd3d.py             MHD3D: 3D MHD on patchwork, vector potential on cell edges
  dispersion/
    __init__.py        LocalDispersion: local gradient-drift dispersion with kinetic ions
    eigenmodes.py      NonlocalDispersion: eigenmodes across a 1D profile
  spatial/             spatially resolved RF-driver models (needs the `spatial` extra)
    grid.py            CellGrid: tensor grid, x-y cut or r-z, metric and FV operators
    patches.py         PatchGrid: leaf cells of a patchwork hierarchy, same interface as CellGrid
    regions.py         PlasmaRegion: where the plasma is (shapes minus excluded shapes)
    inductive.py       InductiveField2D: magnetoquasistatic A_z / A_phi of coils, conductors, plasma
    fluid.py           Fluid: multi-species plasma fluid on CellGrid or PatchGrid (1D-3D)
    neutrals.py        NeutralFluid2D: H and H2 Navier-Stokes fluids coupled to the plasma
    coupling.py        DriverCoupling: field + power-dependent plasma at a set power
    edges.py           EdgeGrid: uniform Cartesian Yee (edge/face) grid of the 3D field
    patch_edges.py     PatchEdgeGrid: EdgeGrid interface on patchwork's composite edges/faces
    cutcell.py         CutCells: edge/face fractions outside a conductor (surface impedance)
    inductive3d.py     InductiveField3D: time-harmonic 3D field on edges (finite integration)
    iterative.py       cocg(): COCG solver with an auxiliary-space (AMS-like) preconditioner
  kernels/             compiled kernels, one folder each: <name>_pyccel.py + <name>_numpy.py
    mhd_sweep/         MUSCL + HLLD fluxes along one axis (MHD2D, MHD3D; LIMITER_CODES)
    mhd_primitive/     conserved -> primitive variables and face fields (MHD2D)
    mhd_rate/          largest fast-wave rate for the stable step (MHD2D)
    mhd_resistive/     resistive face/node terms (MHD2D)
    mhd_conductive/    anisotropic (Braginskii) heat flux (MHD2D)
    ct_contact/        CT-contact electric field at nodes (MHD2D, MHD3D)
    gas_sweep/         MUSCL + HLLC fluxes along one axis (GasDynamics)
  tests/unit/          pytest suite (test_<module>.py), helpers _grids.py, MPI jobs _mpi_*.py
examples/              full example scripts (become docs pages), data/ holds CSV inputs
tutorials/             Jupyter tutorials (become docs pages)
benchmarks/            timing and accuracy evidence scripts with their JSON results
docs/                  Astro/Starlight site; tools/examples.py, hero.py, src/components/carafe_demo.py
rules/                 GitHub branch-protection rulesets for devel and main (JSON)
```

## Main objects

| Object | File | What it does | Key methods |
|---|---|---|---|
| `Species`, `ELECTRON` | species.py | name, mass (kg), charge (e); the electron is named `"e"` | `atomic`, `is_electron`, `is_neutral` |
| `Reaction` | reactions.py | reactants -> products at `K(T) prod n`, electron energy loss, gas heating | `from_cross_section`, `from_process`, `coefficient(s)`, `stoichiometry` |
| `GlobalModel` | global_model.py | 0D balances of all densities, `3/2 n_e T_e`, optional gas temperature | `steady_state`, `evolve`, `scan`, `evaluate`, `plasma_potential` |
| `Chamber`, `Cusp`, `VolumeSource`, `WallReaction`, `GasTemperature` | global_model.py | geometry/walls, cusp leak width, external sources (beams), neutral wall reactions, gas energy | `Chamber.ion_area`, `Cusp.leak_width` |
| `GlobalState` | global_model.py | result: densities, `T_e`, every term | `to_dataset`, `ionization_degree`, `electronegativity` |
| `RFDriver`, `Coil`, `DriverState` | driver.py | 0D inductive driver: global model + transformer (Piejak) coupling | `solve`, `scan`, `couple`; `DriverState.efficiency`, `coil_current` |
| `Neutralizer`, `FastBeam`, `GasProfile`, `BeamCrossSections` | neutralizer.py | beam charge-state fractions along the channel, plasma made by the beam, fixed-point iteration | `solve`, `scan`, `beam_sources`, `plasma_model`, `local_plasma` |
| `Magnetron`, `TargetMaterial`, `MATERIALS` | magnetron.py | HiPIMS ionization-region global model (e, Ar, Ar+, M, M+), sputter wind; yields and target data from `plasmacoll.surfaces` | `steady_state`, `pulse`, `current_scan`, `scan`, `diagnostics`, `calibrate_heating` |
| `IonizationRegion`, `IRMTarget`, `load_case` | irm.py | time-dependent IRM driven by a measured current waveform; fitting | `evolve`, `fit`, `diagnostics`; `load_case(csv)` |
| `TargetRecorder`, `sputtering_report`, `SputteringReport` | spoke_sputtering.py | cathode flux, energy and sputtered flux per species along `y` and time; spoke mode, phase, modulation, shares, Jensen ratio | `dataset`; `spoke_phase`, `jensen_ratio`, `phase_average` |
| `Fluid1D`, `FluidSpecies`, `Boundary`, `PotentialBoundary`, `FluidState` | fluid1d.py | implicit 1D fluid (Scharfetter-Gummel fluxes, Newton, backward Euler) | `pack`, `step`, `advance`, `steady_state`, `state`, `set_boundary`, `balance` |
| `HallThruster1D`, `HallState` | hall.py | Boeuf-Garrigues / LANDMARK-style 1D Hall thruster | `initial_state`, `run`, `stable_step`; `HallState.specific_impulse` |
| `IonizationFront1D`, `FrontState` | front1d.py | spoke front along the racetrack: kinetic ions on (y, v), lumped electrons, Poisson | `uniform`, `step`, `run`, `front_position`, `to_dataset` |
| `DriftFluid2D`, `DriftFluid2DState`, `Run` | driftfluid2d.py | magnetron (x axial, y azimuthal periodic) drift fluid; SSP-RK3, sparse Poisson | `initial_state`, `step`, `run`, `suggest_timestep`, `linear_modes`, `cathode_budget` |
| `spoke_report`, `fit_mode`, `boeuf_dispersion_roots`, `gradient_drift_roots` | driftfluid2d.py | spoke diagnostics and cold-ion linear theory | |
| `DriftFluid3D`, `arch_field`, `radial_field` | driftfluid3d.py | 3D drift fluid with a field of any direction | `initial_state`, `step`, `run` |
| `GasDynamics`, `GasState`, `Boundary` (gas) | gasdynamics.py | Ar + metal compressible gas, HLLC, implicit diffusion/conduction, SSP-RK3 + refluxing | `uniform`, `set_state`, `step`, `run`, `steady_state`, `regrid`, `dataset`, `totals` |
| `GasWindow` | gas_coupling.py | GasDynamics over a window with a plasma model's averages (sinks, target fluxes, ion friction) | `advance`, `number_density`, `temperature`, `atoms` |
| `GasCoupledDriftFluid` | gas_coupling.py | plasma and gas advanced alternately over windows (through `GasWindow`) | `run`, `advance`, `with_gas` |
| `MHD2D`, `harris_sheets` | mhd.py | 2.5D MHD on patches, SSP-RK2, HLLD, constrained transport | `orszag_tang`, `rotor`, `blast_wave`, `set_state`, `step`, `run`, `current_tags`, `regrid`, `divergence`, `dataset` |
| `MHD3D` | mhd3d.py | 3D MHD on patches, edge vector potential | same as MHD2D (fewer test problems) |
| `LocalDispersion`, `Plasma`, `ColdIons`, `KineticIons` | dispersion/__init__.py | local roots of the gradient-drift instability | `roots`, `scan`; `scan_profile` |
| `NonlocalDispersion`, `Equilibrium`, `Eigenmodes` | dispersion/eigenmodes.py | nonlocal eigenvalue problem in omega per k_y | `solve`, `scan`; `Equilibrium.boeuf`, `from_profiles` |
| `momentum_budget`, `loop_identity`, `mode_fluxes` | transport.py | exact y-averaged flux identity terms from 2D moments | |
| `CellGrid`, `PatchGrid` | spatial/grid.py, spatial/patches.py | the only places the geometry/metric enter; interchangeable | `cylindrical`, `mask`, `curl_curl`, `transport_faces`, `PatchGrid.refined`, `from_edges` |
| `InductiveField2D`, `Winding`, `Conductor`, `InductiveSolution` | spatial/inductive.py | 2D/r-z vector potential, cold or viscous electrons, harmonic or time-stepped | `solve`, `time_stepper`; solution `absorbed_power`, `for_power`, `efficiency` |
| `Fluid` | spatial/fluid.py | driver plasma fluid heated by the field (quasineutral or Poisson) | `on_grid`, `pack`, `step`, `steady_state`, `set_field`, `set_gas`, `plasma_profile` |
| `NeutralFluid2D`, `couple_neutrals` | spatial/neutrals.py | H/H2 neutral fluids (Zielke et al. 2022) and the plasma-gas loop | `step`, `steady_state`, `set_plasma`, `plasma_from` |
| `DriverCoupling`, `global_model_plasma`, `fluid_plasma` | spatial/coupling.py | close the loop field <-> power-dependent plasma | `at_absorbed_power`, `at_rf_power` |
| `InductiveField3D`, `Coil3D`, `Feed3D`, `Conductor3D`, `ImpedanceConductor3D` | spatial/inductive3d.py | 3D harmonic field on EdgeGrid or PatchEdgeGrid | `matrix`, `solve`; solution `resistance`, `inductance`, `conductor_losses` |

## How it fits together

Common building blocks. Every model takes `Species` and `Reaction` objects (or its own
fixed chemistry, e.g. argon fits in driftfluid2d.py, xenon in hall.py). `Reaction` gets its
rate from plasmacoll: `from_cross_section` / `from_process` build a `plasmacoll` `RateTable`
(Maxwellian average); cr.py builds them from OpenCR tables. Settings are dataclass fields
declared with `plasmacoll.units.unit_field`/`unit_metadata` and converted once in
`__post_init__` by `convert_units`. Results have `to_dataset()` (xarray, with `long_name` and
`units` attributes, built with `datasets.variable`); `datasets.stack` joins scans.

0D runs. Build `GlobalModel(species, reactions, chamber, power=..., feed=..., ...)` and call
`steady_state()` (implicit pseudo-time integration in the logarithms of the unknowns, then a
root finder), `evolve(times)` or `scan(parameter, values)`. `RFDriver`, `Neutralizer` and
`Magnetron` each build a `GlobalModel` internally (`model()` / `plasma_model()`) and wrap
it: RFDriver adds the transformer circuit, Neutralizer iterates beam fractions
(`plasmacoll.charge_state_fractions`) and plasma to a fixed point in `solve`, Magnetron adds
target currents, sputtering (the yields of `plasmacoll.surfaces`) and the sputter wind. `IonizationRegion` (irm.py)
is a separate time-dependent ODE model integrated with scipy, not a GlobalModel.

1D/2D implicit fluids. `Fluid1D` and `spatial.Fluid` share the structure: `pack(...)` builds
a vector of unknowns (log densities, log energy, potential, optional ion fluxes/velocities),
`step(u, dt)` is one backward-Euler Newton step, `advance` and `steady_state` drive it, and
`state(u)` returns a `FluidState`. `Neutralizer.beam_sources` produces `VolumeSource`s usable
by both GlobalModel and Fluid1D.

RF driver chain (carafe.spatial). Grid (`CellGrid` or `PatchGrid`) -> `InductiveField2D`
with `Winding`s, `Conductor`s and a plasma -> `InductiveSolution` (power density, Lorentz
force) -> `Fluid.set_field` heats the plasma -> `Fluid.plasma_profile` back to the field.
`DriverCoupling` iterates this at a given absorbed or RF power, with the plasma from
`global_model_plasma` (0D) or `fluid_plasma` (Fluid). `couple_neutrals` adds
`NeutralFluid2D`. The 3D field (`InductiveField3D`) is separate: it runs on `EdgeGrid` or
`PatchEdgeGrid`, optionally with `cut_cells` for impedance conductors, solved by sparse LU or
`iterative.cocg`.

Explicit time-stepped models. `DriftFluid2D/3D` work on their own uniform NumPy arrays
(state objects of shape `(nx, ny)` / 3D), SSP-RK3, a sparse Poisson solve each stage; `run`
returns a `Run` record. `HallThruster1D` and `IonizationFront1D` likewise step explicitly.
`GasDynamics`, `MHD2D` and `MHD3D` live on a `patchwork.AMRHierarchy`: fields are allocated
on the hierarchy's patches under a `prefix`, every stage loops over
`hierarchy.local_patches` calling a kernel per patch, `patchwork.FluxRegister` refluxes at
coarse-fine faces, `regrid` re-meshes. `GasCoupledDriftFluid` alternates DriftFluid2D and
GasDynamics over windows.

Compiled kernels. `src/carafe/kernels/<name>/__init__.py` exposes `kernel`, built by
`KERNEL_PACKAGE.from_folder(...)` (`kernels/__init__.py`, a `cunumpy.kernels.KernelPackage`):
the Pyccel file is compiled on first call and cached (`CARAFE_KERNEL_CACHE`, default
`~/.cache/carafe/kernels`), the NumPy file is the fallback. Every folder also has a CUDA
version (`<name>_cuda.cu`, one thread per cell, face or node) that runs when the arrays
are CuPy arrays; `mhd_primitive` writes its bad-cell count to a one-element array and
`mhd_rate` accumulates into `out` with atomics, so its caller sets `out` to `[0, inf]`.
Only mhd.py, mhd3d.py and gasdynamics.py use kernels. `MHD2D` takes `backend="cupy"`: the
hierarchy's fields stay NumPy (patchwork exchanges their halos, refluxes and restricts them
with NumPy code), while its per-patch buffers, the seven kernels and the stable-step
reduction run on the device, with the fields copied per patch and stage. `MHD3D` and
`GasDynamics` still build NumPy arrays, so their device path is the next step.

MPI. Only the patchwork-based models: parallel over patches (a patch is never split);
reductions (stable step, totals) use `hierarchy.comm.allreduce` with `maybempi.MPI`,
imported lazily inside the methods. Everything else is serial. No GPU paths in the
models yet; the kernels are ready for them.

Profiling. Coarse operations carry `@profile(..., tags=_PROFILE_TAGS)` from scope-profiler;
the "carafe" tag is opt-in (registered in `__init__.py` and as an entry point in
pyproject.toml).

Method cards. Most public functions are decorated with methodcard's `@method(equations=...,
assumptions=..., references=..., symbolic=...)`; `_*_rules` functions give SymPy checks,
`ConvergenceProblem`s give order-of-accuracy tests. The docs Numerics section is generated
from these cards.

## Where to look for ...

- Add a species or reaction set -> species.py, reactions.py (`Reaction.from_process`); hydrogen CR rates -> cr.py (`opencr_hydrogen_reactions`, `hydrogen_driver`, `deuterium_neutralizer`).
- Change wall losses / Bohm flux / sheath energy in 0D -> global_model.py (`GlobalModel` card, `Chamber.ion_area`, `Cusp`).
- Change the 0D solver -> `GlobalModel.steady_state`, `GlobalModel.evolve`.
- Transformer / coil model of the 0D driver -> driver.py (`transformer_impedance`, `nagaoka_coefficient`, `plasma_conductivity`).
- Beam charge states, neutralizer gas profile -> neutralizer.py (`Neutralizer.fractions`, `GasProfile.knudsen`).
- Target material, sputter yields, secondary electrons -> magnetron.py (`MATERIALS`, `TargetMaterial`); the yield laws and target data are `plasmacoll.surfaces`.
- HiPIMS pulse fitting to measured currents -> irm.py (`IonizationRegion.fit`, `load_case`), data in examples/data/.
- 1D fluid boundaries or fluxes -> fluid1d.py (`Boundary`, `scharfetter_gummel`, `Fluid1D.set_boundary`).
- Spoke model physics (mobility, Hall tensor, secondary emission) -> driftfluid2d.py (`DriftFluid2D`, `_DriftFluidCore`), 3D field shapes -> driftfluid3d.py (`arch_field`, `mobility_tensor`).
- Spoke diagnostics (mode number, phase velocity) -> driftfluid2d.py (`spoke_report`, `fit_mode`, `mode_amplitudes`).
- Linear gradient-drift theory -> dispersion/__init__.py (local), dispersion/eigenmodes.py (nonlocal), cold-ion roots in driftfluid2d.py.
- Gas boundaries, sources, sputter wind -> gasdynamics.py (`Boundary.wall/inflow/outflow`, `VolumeSource`, `IonExchange`); flux kernel -> kernels/gas_sweep/.
- MHD Riemann solver or limiter -> kernels/mhd_sweep/ (both versions), `hlld_flux` in mhd.py, limiters.py.
- MHD test problems / refinement criterion -> mhd.py (`orszag_tang`, `rotor`, `harris_sheets`, `current_tags`), mhd3d.py.
- Add a compiled kernel -> new folder under src/carafe/kernels/ with `<name>_pyccel.py`, `<name>_numpy.py`, `__init__.py` copying an existing one.
- Inductive field (2D, r-z, viscous electrons) -> spatial/inductive.py; geometry/metric -> spatial/grid.py, spatial/patches.py.
- RF driver plasma fluid -> spatial/fluid.py; neutral gas of the driver -> spatial/neutrals.py; field-plasma loop -> spatial/coupling.py.
- 3D field, conductors, feeds -> spatial/inductive3d.py, spatial/edges.py, spatial/patch_edges.py, spatial/cutcell.py; solver -> spatial/iterative.py.
- Transport budget of a 2D run -> transport.py.
- xarray output names and units -> each class's `to_dataset`, datasets.py.

## Tests, examples and docs

- Tests: src/carafe/tests/unit/, one `test_<module>.py` per module (plus test_units.py for
  quantity input, test_method_cards.py running `methodcard.testing.method_suite("carafe")`
  over all cards, test_mhd_mpi.py which runs `_mpi_mhd_job.py` / `_mpi_mhd3d_job.py` under
  `mpirun` and is skipped without mpirun, mpi4py and patchwork). `_grids.py` parametrizes
  spatial tests over `CellGrid` and `PatchGrid`. Marker `convergence` for order tests.
  Run `pytest` (testpaths = src); coverage omits tests and `*_pyccel.py`.
- examples/: standalone scripts; the first docstring line is the page title.
  `docs/tools/examples.py` runs each and builds a "Full examples" page with its figures.
- tutorials/: notebooks converted by starlight-notebooks (`make docs-notebooks`).
- docs/: Starlight site via `@max-models/starlight-theme` (`docs/astro.config.mjs`):
  getting-started, numerics/index.mdx (overview; per-module pages generated from the method
  cards with labels in astro.config.mjs), development notes (field-3d.md), the API reference,
  and a Pyodide live demo (docs/src/components/carafe_demo.py, checked by
  .github/workflows/pyodide.yml).
- benchmarks/: scripts that time or verify (GasDynamics step, 3D field against NGSolve
  references) with their stored JSON output; not part of the test suite.
- CI (.github/workflows): pytest, static analysis, docs, pyodide, release.

## Conventions and gotchas

- Units: SI except temperatures and energies in eV (`T_e`, `T_g`, energy losses, yields'
  energies); densities m^-3. Every physical setting also accepts an astropy Quantity or a
  string like `"300 K"`, `"1 Pa"`, converted once at construction (plasmacoll.units).
- MHD2D/MHD3D are not in SI: Heaviside-Lorentz units with `mu_0 = 1`.
- The electron species must be named `"e"`; reactions refer to species by name. Species
  not carried by a fluid model (the gas) go in `fixed`.
- Implicit models (`GlobalModel`, `Fluid1D`, `spatial.Fluid`) solve for logarithms of
  densities/energies; use `pack` to build unknowns and `state` to read them, not raw vectors.
- Grids: `CellGrid` fields are `(nx, ny)`, `PatchGrid` fields are flat `(n,)` over leaf
  cells; spatial code must not assume either. DriftFluid2D state arrays are `(nx, ny)` with
  vectors `(2, nx, ny)`; x is axial (cathode at 0), y azimuthal and periodic.
- patchwork and simgeometry are not core dependencies (maybempi only arrives via cunumpy): they are imported lazily
  or under `TYPE_CHECKING`; install the `spatial` (or `test`) extra for the spatial models,
  GasDynamics, MHD2D/3D and IonizationFront1D.
- GasDynamics boundaries are keyed by domain face (`"x_lower"`, `"x_upper"`, ...); faces not
  given are walls except `x_upper` (outflow). Periodicity comes from the hierarchy.
- Patchwork models allocate named fields on the hierarchy with a `prefix` (`"mhd_"` by
  default for MHD2D); use different prefixes to put two models on one hierarchy.
- Kernels: both the Pyccel and NumPy versions must keep the same arguments and arithmetic;
  the limiter is passed as an integer code (`LIMITER_CODES` in kernels/mhd_sweep).
- Every public method with physics should carry a `@method` card; test_method_cards.py
  fails on incomplete cards.
- Docstrings use the Google convention (ruff D rules); statements are ordered by ssort.
- README.md is generated from README.qmd (`make readme`); edit the .qmd.
- On devel the max-models dependencies come from their GitHub devel branches
  (`[tool.uv.sources]`, uv.lock); CI on main sets `UV_NO_SOURCES` to use PyPI.
