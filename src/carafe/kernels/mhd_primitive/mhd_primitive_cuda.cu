// The CUDA version (GPU) of the mhd_primitive kernel; mhd_primitive_pyccel.py
// next to this file is the Pyccel version (CPU), with the same arguments: one
// thread per face field entry and per cell. The primitive variables, the face
// fields and the cell electric field, with the same arithmetic as the host
// versions; the cells whose density or pressure is not positive or whose
// variables are not finite are counted into ``bad[0]`` with one atomic each, so
// the caller zeroes it before the launch.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

namespace {

//: Whether ``x`` is neither infinite nor NaN.
__device__ inline bool finite(double x) { return fabs(x) <= 1.7976931348623157e308; }

}  // namespace

extern "C" __global__
void mhd_primitive(
    Array2D<double> rho,
    Array2D<double> mx,
    Array2D<double> my,
    Array2D<double> mz,
    Array2D<double> energy,
    Array2D<double> bz,
    Array2D<double> az,
    double dx,
    double dy,
    double b0x,
    double b0y,
    double gamma,
    Array3D<double> prim,
    Array2D<double> bxf,
    Array2D<double> byf,
    Array2D<double> ecc,
    Array1D<long long> bad
) {
    const long long nx = rho.shape[0];
    const long long ny = rho.shape[1];
    const long long x_faces = (nx + 1) * ny;
    const long long y_faces = nx * (ny + 1);
    CUNUMPY_THREAD_1D(index, x_faces + y_faces + nx * ny);
    if (index < x_faces) {
        const long long i = index / ny;
        const long long j = index % ny;
        bxf(i, j) = (az(i, j + 1) - az(i, j)) / dy + b0x;
        return;
    }
    if (index < x_faces + y_faces) {
        const long long offset = index - x_faces;
        const long long i = offset / (ny + 1);
        const long long j = offset % (ny + 1);
        byf(i, j) = -(az(i + 1, j) - az(i, j)) / dx + b0y;
        return;
    }
    const long long cell = index - x_faces - y_faces;
    const long long i = cell / ny;
    const long long j = cell % ny;
    const double r = rho(i, j);
    const double u = mx(i, j) / r;
    const double v = my(i, j) / r;
    const double w = mz(i, j) / r;
    const double bx = 0.5 * (bxf(i, j) + bxf(i + 1, j));
    const double by = 0.5 * (byf(i, j) + byf(i, j + 1));
    const double b = bz(i, j);
    const double p = (gamma - 1.0)
        * (energy(i, j) - 0.5 * r * (u * u + v * v + w * w)
           - 0.5 * (bx * bx + by * by + b * b));
    prim(0, i, j) = r;
    prim(1, i, j) = u;
    prim(2, i, j) = v;
    prim(3, i, j) = w;
    prim(4, i, j) = p;
    prim(5, i, j) = bx;
    prim(6, i, j) = by;
    prim(7, i, j) = b;
    ecc(i, j) = bx * v - by * u;
    if (!(r > 0.0 && p > 0.0)) {
        atomicAdd(reinterpret_cast<unsigned long long*>(bad.data), 1ULL);
    } else if (!(finite(r) && finite(u) && finite(v) && finite(w) && finite(p)
                 && finite(bx) && finite(by) && finite(b))) {
        atomicAdd(reinterpret_cast<unsigned long long*>(bad.data), 1ULL);
    }
}
