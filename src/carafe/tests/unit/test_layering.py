"""The layers of the package: gas dynamics and the global models import no fluid model.

The package is to be split into three (gasdynamics, globalplasma and fluidplasma), so the
gas modules and the global-model modules must import nothing of the fluid modules, and the
two nothing of each other.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]

#: The modules of the neutral-gas package (the sweep kernel folder is checked as well).
GAS = {"gasdynamics", "limiters", "kernels.gas_sweep"}
#: The modules of the global models.
GLOBAL = {
    "reactions",
    "species",
    "global_model",
    "driver",
    "magnetron",
    "irm",
    "cr",
    "neutralizer",
}
#: What every layer may use.
SHARED = {"datasets", "_profiling"}


def carafe_imports(source: str) -> set[str]:
    """The ``carafe`` modules a source imports, as ``a.b`` (anywhere in the file)."""
    found: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module:
            parts = node.module.split(".")
            if parts[0] == "carafe" and len(parts) > 1:
                found.add(".".join(parts[1:]))
        elif isinstance(node, ast.Import):
            for alias in node.names:
                parts = alias.name.split(".")
                if parts[0] == "carafe" and len(parts) > 1:
                    found.add(".".join(parts[1:]))
    return found


def _files(layer: set[str]) -> list[Path]:
    files: list[Path] = []
    for module in layer:
        path = ROOT.joinpath(*module.split("."))
        if path.is_dir():
            files += sorted(path.glob("*.py"))
        else:
            files.append(path.with_suffix(".py"))
    return files


def _belongs(module: str, layer: set[str]) -> bool:
    # the kernel dispatch package itself (carafe.kernels) is every layer's own after the split
    if module == "kernels":
        return True
    return any(module == m or module.startswith(m + ".") for m in layer)


@pytest.mark.parametrize(
    ("name", "layer", "allowed"),
    [("gas", GAS, GAS | SHARED), ("global", GLOBAL, GLOBAL | SHARED)],
)
def test_a_lower_layer_imports_only_its_own_modules(
    name: str, layer: set[str], allowed: set[str]
) -> None:
    for path in _files(layer):
        for module in carafe_imports(path.read_text()):
            assert _belongs(module, allowed), (
                f"{path.name} ({name}) imports carafe.{module}"
            )


def test_the_check_sees_an_import_inside_a_function() -> None:
    source = "def f():\n    from carafe.driftfluid2d import DriftFluid2D\n"
    assert carafe_imports(source) == {"driftfluid2d"}
    assert not _belongs("driftfluid2d", GAS | SHARED)
    assert _belongs("kernels.gas_sweep.gas_sweep_numpy", GAS)
