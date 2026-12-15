"""The mhd_rate kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose). All versions write the
largest rate to ``out[0]`` and the smallest density to ``out[1]``; the CUDA version
accumulates with atomics, so it needs ``out`` to hold 0 and inf. It runs one thread per
cell of the block.
"""

from fluidplasma.kernels import KERNEL_PACKAGE


def _cells(args: tuple) -> int:
    halo = int(args[7])
    nx = int(args[0].shape[0]) - 2 * halo
    ny = int(args[0].shape[1]) - 2 * halo
    return nx * ny


kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=_cells)
