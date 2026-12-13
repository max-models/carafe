// The CUDA version (GPU) of the ct_contact kernel; ct_contact_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments: one thread per
// node of the block. E_z at the nodes by the CT-contact average (Gardiner and
// Stone 2005), the same arithmetic as the host versions.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

namespace {

// ``positive`` or ``negative`` by the sign of the mass flux, their mean at zero.
__device__ inline double upwind(double mass, double positive, double negative) {
    double value = 0.5 * (positive + negative);
    if (mass > 0.0) value = positive;
    else if (mass < 0.0) value = negative;
    return value;
}

}  // namespace

extern "C" __global__
void ct_contact(
    Array2D<double> fx_by,
    Array2D<double> gy_bx,
    Array2D<double> fx_rho,
    Array2D<double> gy_rho,
    Array2D<double> ecc,
    Array2D<double> ez
) {
    const long long ny = ez.shape[1];
    CUNUMPY_THREAD_1D(index, ez.shape[0] * ny);
    const long long a = index / ny;
    const long long b = index % ny;
    const long long i = a + 2;
    const long long j = b + 2;
    const double fxb_lower = fx_by(i - 2, j - 1);
    const double fxb_upper = fx_by(i - 2, j);
    const double gyb_left = gy_bx(i - 1, j - 2);
    const double gyb_right = gy_bx(i, j - 2);
    const double dl2 = upwind(
        fx_rho(i - 2, j - 1), gyb_left - ecc(i - 1, j - 1),
        gyb_right - ecc(i, j - 1));
    const double dr2 = upwind(
        fx_rho(i - 2, j), gyb_left - ecc(i - 1, j), gyb_right - ecc(i, j));
    const double dl1 = upwind(
        gy_rho(i - 1, j - 2), -fxb_lower - ecc(i - 1, j - 1),
        -fxb_upper - ecc(i - 1, j));
    const double dr1 = upwind(
        gy_rho(i, j - 2), -fxb_lower - ecc(i, j - 1), -fxb_upper - ecc(i, j));
    ez(a, b) = 0.25
        * (gyb_right + gyb_left - fxb_upper - fxb_lower + dl1 + dr1 + dl2 + dr2);
}
