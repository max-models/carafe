// The CUDA version (GPU) of the mhd_rate kernel; mhd_rate_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments: one thread per
// cell of the block. ``out[0]`` gets the largest fast-wave rate and ``out[1]``
// the smallest density, with one atomic each; the caller sets ``out[0]`` to 0 and
// ``out[1]`` to inf before the launch. Doubles are compared by a key that keeps
// their order, so the atomics work on unsigned integers.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

namespace {

// One unsigned atomic each, over the bit pattern of a double (compare and swap).
__device__ inline void atomic_max_double(double *address, double value) {
    unsigned long long *p = reinterpret_cast<unsigned long long *>(address);
    unsigned long long old = *p;
    unsigned long long assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) >= value) break;
        old = atomicCAS(p, assumed, __double_as_longlong(value));
    } while (assumed != old);
}

__device__ inline void atomic_min_double(double *address, double value) {
    unsigned long long *p = reinterpret_cast<unsigned long long *>(address);
    unsigned long long old = *p;
    unsigned long long assumed;
    do {
        assumed = old;
        if (__longlong_as_double(assumed) <= value) break;
        old = atomicCAS(p, assumed, __double_as_longlong(value));
    } while (assumed != old);
}

// The fast magnetosonic speed along the normal.
__device__ inline double fast_speed(
    double rho, double p, double bn, double bt1, double bt2, double gamma) {
    const double a2 = gamma * p / rho;
    const double b2 = (bn * bn + bt1 * bt1 + bt2 * bt2) / rho;
    const double disc = (a2 + b2) * (a2 + b2) - 4.0 * a2 * (bn * bn) / rho;
    double root = 0.0;
    if (disc > 0.0) root = sqrt(disc);
    return sqrt(0.5 * (a2 + b2 + root));
}

}  // namespace

extern "C" __global__
void mhd_rate(
    Array2D<double> rho,
    Array2D<double> mx,
    Array2D<double> my,
    Array2D<double> mz,
    Array2D<double> energy,
    Array2D<double> bz,
    Array2D<double> az,
    long long halo,
    double dx,
    double dy,
    double b0x,
    double b0y,
    double gamma,
    Array1D<double> out
) {
    const long long nx = rho.shape[0] - 2 * halo;
    const long long ny = rho.shape[1] - 2 * halo;
    CUNUMPY_THREAD_1D(cell, nx * ny);
    const long long i = cell / ny + halo;
    const long long j = cell % ny + halo;
    const double r = rho(i, j);
    const double u = mx(i, j) / r;
    const double v = my(i, j) / r;
    const double w = mz(i, j) / r;
    const double bx = 0.5
        * ((az(i, j + 1) - az(i, j)) / dy + b0x
           + ((az(i + 1, j + 1) - az(i + 1, j)) / dy + b0x));
    const double by = 0.5
        * (-(az(i + 1, j) - az(i, j)) / dx + b0y
           + (-(az(i + 1, j + 1) - az(i, j + 1)) / dx + b0y));
    const double bzc = bz(i, j);
    const double p = (gamma - 1.0)
        * (energy(i, j) - 0.5 * r * (u * u + v * v + w * w)
           - 0.5 * (bx * bx + by * by + bzc * bzc));
    const double rate = (fabs(u) + fast_speed(r, p, bx, by, bzc, gamma)) / dx
        + (fabs(v) + fast_speed(r, p, by, bx, bzc, gamma)) / dy;
    if (isfinite(rate)) atomic_max_double(out.data, rate);
    if (isfinite(r)) atomic_min_double(out.data + out.strides[0], r);
}
