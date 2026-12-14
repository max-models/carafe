---
title: Installation
description: Create a Python environment and install carafe.
---

Install the package and its requirements with uv:

```bash
uv sync
```

It needs [plasmacoll](https://github.com/max-models/plasmacoll) (cross sections and
rate coefficients) and SciPy, which uv installs with it.

## Optional extras

| Extra  | Installs                                                |
| ------ | ------------------------------------------------------- |
| `test` | `pytest` and `coverage`                                 |
| `docs` | the notebook runner and griffe for the API reference    |
| `dev`  | formatters and linters, plus the `test` and `docs` extras |

```bash
uv sync --extra dev
```
