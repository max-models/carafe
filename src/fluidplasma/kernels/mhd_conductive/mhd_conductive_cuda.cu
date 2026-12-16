// The CUDA version (GPU) of the mhd_conductive kernel;
// mhd_conductive_pyccel.py next to this file is the Pyccel version (CPU), with
// the same arguments. One thread per x-face and y-face of the block: the
// temperature and the limited transverse gradients of the two cells are
// recomputed where they are used instead of in scratch arrays, with the same
// arithmetic as the host versions (Sharma and Hammett 2007).

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

namespace {

// The monotonized-central limiter of two differences.
__device__ inline double mc(double a, double b) {
    double slope = 0.0;
    if (a * b > 0.0) {
        const double central = 0.5 * (a + b);
        double limit = 2.0 * b;
        if (fabs(a) < fabs(b)) limit = 2.0 * a;
        const double size = fmin(fabs(central), fabs(limit));
        if (central > 0.0) slope = size;
        else if (central < 0.0) slope = -size;
    }
    return slope;
}

__device__ inline double temperature(Array3D<double> prim, long long i, long long j) {
    return prim(4, i, j) / prim(0, i, j);
}

// The limited gradient of cell ``(i, j)`` along y, of the x-faces of the block.
__device__ inline double across_y(
    Array3D<double> prim, long long i, long long j, long long ny, double dy) {
    if (j < 1 || j >= ny - 1) return 0.0;
    return mc(
        (temperature(prim, i, j + 1) - temperature(prim, i, j)) / dy,
        (temperature(prim, i, j) - temperature(prim, i, j - 1)) / dy);
}

// The limited gradient of cell ``(i, j)`` along x, of the y-faces of the block.
__device__ inline double across_x(
    Array3D<double> prim, long long i, long long j, long long nx, double dx) {
    if (i < 1 || i >= nx - 1) return 0.0;
    return mc(
        (temperature(prim, i + 1, j) - temperature(prim, i, j)) / dx,
        (temperature(prim, i, j) - temperature(prim, i - 1, j)) / dx);
}

}  // namespace

extern "C" __global__
void mhd_conductive(
    Array3D<double> prim,
    Array2D<double> bxf,
    Array2D<double> byf,
    double dx,
    double dy,
    double parallel,
    double perpendicular,
    Array3D<double> fx,
    Array3D<double> fy
) {
    const long long nx = prim.shape[1];
    const long long ny = prim.shape[2];
    const double tiny = 2.2250738585072014e-308;
    const long long x_faces = (nx - 3) * ny;
    CUNUMPY_THREAD_1D(index, x_faces + nx * (ny - 3));
    if (index < x_faces) {
        const long long k = index / ny;
        const long long j = index % ny;
        const double bn = bxf(k + 2, j);
        const double bt = 0.5 * (prim(6, k + 1, j) + prim(6, k + 2, j));
        const double bzf = 0.5 * (prim(7, k + 1, j) + prim(7, k + 2, j));
        const double magnitude = fmax(sqrt(bn * bn + bt * bt + bzf * bzf), tiny);
        const double b_n = bn / magnitude;
        const double b_t = bt / magnitude;
        const double normal = (temperature(prim, k + 2, j) - temperature(prim, k + 1, j))
            / dx;
        const double transverse = mc(
            across_y(prim, k + 1, j, ny, dy), across_y(prim, k + 2, j, ny, dy));
        fx(4, k, j) -= parallel * b_n * (b_n * normal + b_t * transverse)
            + perpendicular * normal;
        return;
    }
    const long long face = index - x_faces;
    const long long i = face / (ny - 3);
    const long long k = face % (ny - 3);
    const double bn = byf(i, k + 2);
    const double bt = 0.5 * (prim(5, i, k + 1) + prim(5, i, k + 2));
    const double bzf = 0.5 * (prim(7, i, k + 1) + prim(7, i, k + 2));
    const double magnitude = fmax(sqrt(bn * bn + bt * bt + bzf * bzf), tiny);
    const double b_n = bn / magnitude;
    const double b_t = bt / magnitude;
    const double normal = (temperature(prim, i, k + 2) - temperature(prim, i, k + 1))
        / dy;
    const double transverse = mc(
        across_x(prim, i, k + 1, nx, dx), across_x(prim, i, k + 2, nx, dx));
    fy(4, i, k) -= parallel * b_n * (b_n * normal + b_t * transverse)
        + perpendicular * normal;
}
