"""The time of a `GasDynamics` step on uniform grids, with and without diffusion.

A wall emitting the sputter wind at ``x = 0`` and an outflow at the other end, argon at
1 Pa and 300 K, a 5 cm box; 1D with 200 cells and 2D with 64 x 32 and 128 x 64 cells
(periodic along ``y``), with the metal diffusion and heat conduction implicit or none.
The time per step is the best of three runs of 50 steps after a first step. The former
array implementation (before `GasDynamics` moved onto patchwork) took, on the same
machine as the first rows of ``benchmarks/gas_dynamics_step.json``: 0.74 and 2.60 ms
(1D without and with diffusion), 3.47 and 5.30 ms (64 x 32), 17.0 ms (128 x 64).

Run ``python benchmarks/gas_dynamics_step.py``; a row per case is added to
``benchmarks/gas_dynamics_step.json``.
"""

from __future__ import annotations

import json
import platform
import time
from pathlib import Path

from carafe.gasdynamics import Boundary, GasDynamics

CASES = ((200, None, False), (200, None, True), (64, 32, False), (64, 32, True))
CASES += ((128, 64, False),)


def model(cells: int, cells_y: int | None, diffusion: bool) -> GasDynamics:
    """The gas of one case, at rest at 1 Pa and 300 K."""
    wall = Boundary.wall(temperature=300.0, metal_flux=1e20, metal_energy=5.0)
    gas = GasDynamics.uniform(
        0.05,
        cells,
        width=0.05,
        cells_y=cells_y,
        boundaries={"x_lower": wall, "x_upper": Boundary.outflow()},
        diffusion=2e-2 if diffusion else None,
        thermal_conductivity=0.02 if diffusion else 0.0,
    )
    gas.set_uniform(1.0, 300.0)
    return gas


def seconds_per_step(gas: GasDynamics, steps: int = 50, repeats: int = 3) -> float:
    """The best time per step of ``repeats`` runs of ``steps`` steps."""
    gas.step()
    dt = gas.stable_step()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(steps):
            gas.step(dt)
        best = min(best, (time.perf_counter() - start) / steps)
    return best


def main() -> None:
    """Time every case and add its row to the JSON file."""
    path = Path(__file__).with_suffix(".json")
    rows = json.loads(path.read_text())["results"] if path.exists() else []
    for cells, cells_y, diffusion in CASES:
        seconds = seconds_per_step(model(cells, cells_y, diffusion))
        shape = f"{cells}" if cells_y is None else f"{cells}x{cells_y}"
        print(f"{shape:8s} diffusion={diffusion!s:5s} {1e3 * seconds:6.2f} ms/step")
        rows.append(
            {
                "cells": shape,
                "diffusion": diffusion,
                "ms_per_step": 1e3 * seconds,
                "machine": platform.processor() or platform.machine(),
            }
        )
    path.write_text(json.dumps({"results": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
