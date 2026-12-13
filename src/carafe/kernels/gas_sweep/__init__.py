"""The gas_sweep kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose). The CUDA version runs one
thread per face of one line of the block.
"""

from carafe.kernels import KERNEL_PACKAGE


def _faces(args: tuple) -> int:
    q = args[0]
    return (int(q.shape[1]) - 3) * int(q.shape[2])


kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=_faces)
