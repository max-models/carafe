---
title: Installation
description: Create a Python environment and install fluidplasma.
---

Install the package and its requirements with uv:

```bash
uv sync
```

It needs [globalplasma](https://github.com/max-models/globalplasma) (reactions, species and the
global models), [gasdynamics](https://github.com/max-models/gasdynamics) (the neutral gas),
[plasmacoll](https://github.com/max-models/plasmacoll) (cross sections and rate coefficients) and
SciPy, which uv installs with it. The `spatial` extra adds patchwork and simgeometry, which the
mesh-based models need.

## Optional extras

| Extra  | Installs                                                |
| ------ | ------------------------------------------------------- |
| `test` | `pytest` and `coverage`                                 |
| `docs` | the notebook runner and griffe for the API reference    |
| `dev`  | formatters and linters, plus the `test` and `docs` extras |

```bash
uv sync --extra dev
```
