"""The mhd_conductive kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose). The CUDA version runs one
thread per x-face and y-face of the block.
"""

from fluidplasma.kernels import KERNEL_PACKAGE


def _faces(args: tuple) -> int:
    nx = int(args[0].shape[1])
    ny = int(args[0].shape[2])
    return (nx - 3) * ny + nx * (ny - 3)


kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=_faces)
