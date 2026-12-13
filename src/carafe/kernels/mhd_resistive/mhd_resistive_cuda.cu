// The CUDA version (GPU) of the mhd_resistive kernel; mhd_resistive_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments. One
// thread per x-face, y-face and node of the block: J_z of the haloed block,
// J_y at the x-faces and J_x at the y-faces are recomputed where they are used
// instead of in a scratch array, with the same arithmetic as the host versions.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

namespace {

// ``J_z`` at node ``(i, j)`` of the haloed block, ``i, j >= 1``.
__device__ inline double current_z(
    Array2D<double> bxf, Array2D<double> byf, double dx, double dy, long long i,
    long long j) {
    return (byf(i, j) - byf(i - 1, j)) / dx
        - (bxf(i, j) - bxf(i, j - 1)) / dy;
}

}  // namespace

extern "C" __global__
void mhd_resistive(
    Array3D<double> prim,
    Array2D<double> bxf,
    Array2D<double> byf,
    double dx,
    double dy,
    double eta,
    Array3D<double> fx,
    Array3D<double> fy,
    Array2D<double> ez
) {
    const long long h = 2;
    const long long nx = prim.shape[1] - 2 * h;
    const long long ny = prim.shape[2] - 2 * h;
    const long long x_faces = (nx + 1) * ny;
    const long long y_faces = nx * (ny + 1);
    CUNUMPY_THREAD_1D(index, x_faces + y_faces + (nx + 1) * (ny + 1));
    if (index < x_faces) {
        // x-faces I = h + f between cells I - 1 and I, rows J = h .. h + ny - 1
        const long long f = index / ny;
        const long long j = index % ny + h;
        const long long i = h + f;
        const double jy = -(prim(7, i, j) - prim(7, i - 1, j)) / dx;
        const double bz_x = 0.5 * (prim(7, i, j) + prim(7, i - 1, j));
        const double by_x = 0.5 * (prim(6, i, j) + prim(6, i - 1, j));
        const double jz_x = 0.5
            * (current_z(bxf, byf, dx, dy, i, j)
               + current_z(bxf, byf, dx, dy, i, j + 1));
        fx(6, f, j) += eta * jy;
        fx(4, f, j) += eta * (jy * bz_x - jz_x * by_x);
        return;
    }
    if (index < x_faces + y_faces) {
        // y-faces J = h + f between cells J - 1 and J, columns I = h .. h + nx - 1
        const long long f = (index - x_faces) / nx;
        const long long i = (index - x_faces) % nx + h;
        const long long j = h + f;
        const double jx = (prim(7, i, j) - prim(7, i, j - 1)) / dy;
        const double bz_y = 0.5 * (prim(7, i, j) + prim(7, i, j - 1));
        const double bx_y = 0.5 * (prim(5, i, j) + prim(5, i, j - 1));
        const double jz_y = 0.5
            * (current_z(bxf, byf, dx, dy, i, j)
               + current_z(bxf, byf, dx, dy, i + 1, j));
        fy(6, i, f) += -eta * jx;
        fy(4, i, f) += eta * (jz_y * bx_y - jx * bz_y);
        return;
    }
    const long long node = index - x_faces - y_faces;
    const long long a = node / (ny + 1);
    const long long b = node % (ny + 1);
    ez(a, b) += eta * current_z(bxf, byf, dx, dy, h + a, h + b);
}
