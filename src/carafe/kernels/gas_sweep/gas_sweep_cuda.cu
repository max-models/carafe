// The CUDA version (GPU) of the gas_sweep kernel; gas_sweep_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments: one thread per
// face of one line of the block. The MUSCL reconstruction and the HLLC flux
// (Toro) with the same arithmetic as the host versions.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

namespace {

// The limited slope of a cell from its backward and forward differences.
__device__ inline double limited_slope(double a, double b, long long limiter) {
    double slope = 0.0;
    if (limiter == 3) {
        slope = 0.5 * (a + b);
    } else if (a * b > 0.0) {
        if (limiter == 0) {
            slope = b;
            if (fabs(a) < fabs(b)) slope = a;
        } else if (limiter == 1) {
            const double product = a * b;
            slope = 2.0 * product / (a + b);
        } else {
            const double central = 0.5 * (a + b);
            double limit = 2.0 * b;
            if (fabs(a) < fabs(b)) limit = 2.0 * a;
            const double size = fmin(fabs(central), fabs(limit));
            if (central > 0.0) slope = size;
            else if (central < 0.0) slope = -size;
        }
    }
    return slope;
}

// The HLLC flux between two states in normal form.
__device__ inline void hllc_face(
    const double *left, const double *right, double gamma, double *flux) {
    const double rg_l = left[0];
    const double rm_l = left[1];
    const double u_l = left[2];
    const double v_l = left[3];
    const double w_l = left[4];
    const double p_l = left[5];
    const double rg_r = right[0];
    const double rm_r = right[1];
    const double u_r = right[2];
    const double v_r = right[3];
    const double w_r = right[4];
    const double p_r = right[5];
    const double rho_l = rg_l + rm_l;
    const double rho_r = rg_r + rm_r;
    const double e_l = p_l / (gamma - 1.0)
        + 0.5 * rho_l * (u_l * u_l + v_l * v_l + w_l * w_l);
    const double e_r = p_r / (gamma - 1.0)
        + 0.5 * rho_r * (u_r * u_r + v_r * v_r + w_r * w_r);
    const double c_l = sqrt(gamma * p_l / rho_l);
    const double c_r = sqrt(gamma * p_r / rho_r);
    const double s_l = fmin(u_l - c_l, u_r - c_r);
    const double s_r = fmax(u_l + c_l, u_r + c_r);
    const double a_l = rho_l * (s_l - u_l);
    const double a_r = rho_r * (s_r - u_r);
    const double s_star = (p_r - p_l + a_l * u_l - a_r * u_r) / (a_l - a_r);
    if (s_l >= 0.0 || s_star >= 0.0) {
        flux[0] = rg_l * u_l;
        flux[1] = rm_l * u_l;
        flux[2] = rho_l * u_l * u_l + p_l;
        flux[3] = rho_l * u_l * v_l;
        flux[4] = rho_l * u_l * w_l;
        flux[5] = (e_l + p_l) * u_l;
        if (s_l < 0.0) {
            const double factor = (s_l - u_l) / (s_l - s_star);
            const double energy = rho_l * factor
                * (e_l / rho_l + (s_star - u_l) * (s_star + p_l / (rho_l * (s_l - u_l))));
            flux[0] += s_l * (rg_l * factor - rg_l);
            flux[1] += s_l * (rm_l * factor - rm_l);
            flux[2] += s_l * (rho_l * factor * s_star - rho_l * u_l);
            flux[3] += s_l * (rho_l * factor * v_l - rho_l * v_l);
            flux[4] += s_l * (rho_l * factor * w_l - rho_l * w_l);
            flux[5] += s_l * (energy - e_l);
        }
        return;
    }
    flux[0] = rg_r * u_r;
    flux[1] = rm_r * u_r;
    flux[2] = rho_r * u_r * u_r + p_r;
    flux[3] = rho_r * u_r * v_r;
    flux[4] = rho_r * u_r * w_r;
    flux[5] = (e_r + p_r) * u_r;
    if (s_r > 0.0) {
        const double factor = (s_r - u_r) / (s_r - s_star);
        const double energy = rho_r * factor
            * (e_r / rho_r + (s_star - u_r) * (s_star + p_r / (rho_r * (s_r - u_r))));
        flux[0] += s_r * (rg_r * factor - rg_r);
        flux[1] += s_r * (rm_r * factor - rm_r);
        flux[2] += s_r * (rho_r * factor * s_star - rho_r * u_r);
        flux[3] += s_r * (rho_r * factor * v_r - rho_r * v_r);
        flux[4] += s_r * (rho_r * factor * w_r - rho_r * w_r);
        flux[5] += s_r * (energy - e_r);
    }
}

}  // namespace

extern "C" __global__
void gas_sweep(
    Array3D<double> q, long long limiter, double gamma, Array3D<double> flux) {
    const long long n = q.shape[1];
    const long long lines = q.shape[2];
    const long long faces = n - 3;
    CUNUMPY_THREAD_1D(index, faces * lines);
    const long long k = index / lines;
    const long long line = index % lines;
    double left[6];
    double right[6];
    for (long long c = 0; c < 6; ++c) {
        const double a = q(c, k + 1, line) - q(c, k, line);
        const double b = q(c, k + 2, line) - q(c, k + 1, line);
        const double d = q(c, k + 3, line) - q(c, k + 2, line);
        left[c] = q(c, k + 1, line) + 0.5 * limited_slope(a, b, limiter);
        right[c] = q(c, k + 2, line) - 0.5 * limited_slope(b, d, limiter);
    }
    double face_flux[6];
    hllc_face(left, right, gamma, face_flux);
    for (long long c = 0; c < 6; ++c) flux(c, k, line) = face_flux[c];
}
