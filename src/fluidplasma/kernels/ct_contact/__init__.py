"""The ct_contact kernel: Pyccel, NumPy and CUDA versions with the same arguments.

``kernel(...)`` runs the CUDA version when the arrays are CuPy arrays, and otherwise the
Pyccel version, or the NumPy version if Pyccel is unavailable (see
``cunumpy.kernels.set_host_kernel_implementation`` to choose). The CUDA version runs one
thread per node of the block.
"""

from fluidplasma.kernels import KERNEL_PACKAGE


def _nodes(args: tuple) -> int:
    return int(args[5].shape[0] * args[5].shape[1])


kernel = KERNEL_PACKAGE.from_folder(__name__, n_threads_from=_nodes)
