"""The mhd_resistive kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose). The CUDA version runs one
thread per x-face, y-face and node of the block.
"""

from fluidplasma.kernels import KERNEL_PACKAGE


def _faces(args: tuple) -> int:
    nx = int(args[0].shape[1]) - 4
    ny = int(args[0].shape[2]) - 4
    return (nx + 1) * ny + nx * (ny + 1) + (nx + 1) * (ny + 1)


kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=_faces)
