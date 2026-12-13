"""The mhd_sweep kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose). The CUDA version runs one
thread per face of one line of the block.
"""

from carafe.kernels import KERNEL_PACKAGE


def _faces(args: tuple) -> int:
    prim, axis = args[0], int(args[2])
    return (int(prim.shape[1 + axis]) - 3) * int(prim.shape[2 - axis])


kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=_faces)

#: The slope limiters by their code in the kernel's ``limiter`` argument.
LIMITER_CODES = ("minmod", "vanleer", "mc", "none")
