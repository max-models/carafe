"""The mhd_primitive kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose). All versions write the
number of bad cells to the one-element array ``bad``, which the caller zeroes first. The
CUDA version runs one thread per face field entry and per cell.
"""

from fluidplasma.kernels import KERNEL_PACKAGE


def _entries(args: tuple) -> int:
    nx, ny = (int(size) for size in args[0].shape)
    return (nx + 1) * ny + nx * (ny + 1) + nx * ny


kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=_entries)
