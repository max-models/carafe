// The CUDA version (GPU) of the mhd_sweep kernel; mhd_sweep_pyccel.py next to
// this file is the Pyccel version (CPU), with the same arguments: one thread per
// face of one line of the block. The MUSCL reconstruction and the HLLD flux
// (Miyoshi and Kusano 2005) with the same arithmetic and the same fallback to
// first order as the host versions.

#include "cunumpy/array_view.cuh"
#include "cunumpy/index.cuh"

namespace {

//: The primitive component of normal form ``c`` of a sweep along ``axis``.
__device__ inline long long component(long long c, long long axis) {
    if (c == 0) return 0;
    if (c == 1) return 1 + axis;
    if (c == 2) return 2 - axis;
    if (c == 3) return 3;
    if (c == 4) return 4;
    if (c == 5) return 6 - axis;
    return 7;
}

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

// The fast magnetosonic speed along the normal.
__device__ inline double fast_speed(
    double rho, double p, double bn, double bt1, double bt2, double gamma) {
    const double a2 = gamma * p / rho;
    const double b2 = (bn * bn + bt1 * bt1 + bt2 * bt2) / rho;
    const double disc = (a2 + b2) * (a2 + b2) - 4.0 * a2 * bn * bn / rho;
    double root = 0.0;
    if (disc > 0.0) root = sqrt(disc);
    return sqrt(0.5 * (a2 + b2 + root));
}

// Conserved variables (row ``u`` of ``work``) and flux (row ``f``) of a state;
// returns the total pressure.
__device__ inline double side_state(
    const double *w, double bn, double gamma, double (*work)[7], long long u,
    long long f) {
    const double rho = w[0];
    const double vn = w[1];
    const double vt1 = w[2];
    const double vt2 = w[3];
    const double p = w[4];
    const double bt1 = w[5];
    const double bt2 = w[6];
    const double magnetic = 0.5 * (bn * bn + bt1 * bt1 + bt2 * bt2);
    const double energy = p / (gamma - 1.0)
        + 0.5 * rho * (vn * vn + vt1 * vt1 + vt2 * vt2) + magnetic;
    const double pt = p + magnetic;
    const double vb = vn * bn + vt1 * bt1 + vt2 * bt2;
    work[u][0] = rho;
    work[u][1] = rho * vn;
    work[u][2] = rho * vt1;
    work[u][3] = rho * vt2;
    work[u][4] = energy;
    work[u][5] = bt1;
    work[u][6] = bt2;
    work[f][0] = rho * vn;
    work[f][1] = rho * vn * vn + pt - bn * bn;
    work[f][2] = rho * vn * vt1 - bn * bt1;
    work[f][3] = rho * vn * vt2 - bn * bt2;
    work[f][4] = (energy + pt) * vn - bn * vb;
    work[f][5] = bt1 * vn - bn * vt1;
    work[f][6] = bt2 * vn - bn * vt2;
    return pt;
}

// The HLLD star state (row ``us`` of ``work``) of a state beside the contact.
__device__ inline void star_state(
    const double *w, double bn, double s, double d, double pt, double sm, double pts,
    double (*work)[7], long long u, long long us, long long vt) {
    const double vn = w[1];
    const double rho_s = d / (s - sm);
    const double den = d * (s - sm) - bn * bn;
    double vt1 = w[2];
    double vt2 = w[3];
    double bt1 = w[5];
    double bt2 = w[6];
    if (fabs(den) >= 1.0e-12 * (pt + bn * bn)) {
        vt1 = w[2] - bn * w[5] * (sm - vn) / den;
        vt2 = w[3] - bn * w[6] * (sm - vn) / den;
        bt1 = w[5] * (d * (s - vn) - bn * bn) / den;
        bt2 = w[6] * (d * (s - vn) - bn * bn) / den;
    }
    const double vb = vn * bn + w[2] * w[5] + w[3] * w[6];
    const double vb_s = sm * bn + vt1 * bt1 + vt2 * bt2;
    const double energy = ((s - vn) * work[u][4] - pt * vn + pts * sm
                           + bn * (vb - vb_s))
        / (s - sm);
    work[us][0] = rho_s;
    work[us][1] = rho_s * sm;
    work[us][2] = rho_s * vt1;
    work[us][3] = rho_s * vt2;
    work[us][4] = energy;
    work[us][5] = bt1;
    work[us][6] = bt2;
    work[vt][0] = vt1;
    work[vt][1] = vt2;
    work[vt][2] = bt1;
    work[vt][3] = bt2;
}

// The HLLD flux of one face between the reconstructed states ``left`` and ``right``.
__device__ inline void hlld_face(
    const double *left, const double *right, double bn, double gamma,
    double (*work)[7], double *flux) {
    const double ptl = side_state(left, bn, gamma, work, 0, 1);
    const double ptr = side_state(right, bn, gamma, work, 2, 3);
    const double rl = left[0];
    const double vl = left[1];
    const double rr = right[0];
    const double vr = right[1];
    const double cf = fmax(
        fast_speed(rl, left[4], bn, left[5], left[6], gamma),
        fast_speed(rr, right[4], bn, right[5], right[6], gamma));
    const double sl = fmin(vl, vr) - cf;
    const double sr = fmax(vl, vr) + cf;
    if (sl >= 0.0) {
        for (long long c = 0; c < 7; ++c) flux[c] = work[1][c];
        return;
    }
    if (sr < 0.0) {
        for (long long c = 0; c < 7; ++c) flux[c] = work[3][c];
        return;
    }
    const double dl = (sl - vl) * rl;
    const double dr = (sr - vr) * rr;
    const double sm = (dr * vr - dl * vl - ptr + ptl) / (dr - dl);
    const double pts = (dr * ptl - dl * ptr + dl * dr * (vr - vl)) / (dr - dl);
    star_state(left, bn, sl, dl, ptl, sm, pts, work, 0, 4, 6);
    star_state(right, bn, sr, dr, ptr, sm, pts, work, 2, 5, 7);
    const double sql = sqrt(work[4][0]);
    const double sqr = sqrt(work[5][0]);
    double sign = 0.0;
    if (bn > 0.0) sign = 1.0;
    else if (bn < 0.0) sign = -1.0;
    const double vt2_1 = (sql * work[6][0] + sqr * work[7][0]
                          + (work[7][2] - work[6][2]) * sign)
        / (sql + sqr);
    const double vt2_2 = (sql * work[6][1] + sqr * work[7][1]
                          + (work[7][3] - work[6][3]) * sign)
        / (sql + sqr);
    const double bt2_1 = (sql * work[7][2] + sqr * work[6][2]
                          + sql * sqr * (work[7][0] - work[6][0]) * sign)
        / (sql + sqr);
    const double bt2_2 = (sql * work[7][3] + sqr * work[6][3]
                          + sql * sqr * (work[7][1] - work[6][1]) * sign)
        / (sql + sqr);
    const double vb2 = sm * bn + vt2_1 * bt2_1 + vt2_2 * bt2_2;
    const double ssl = sm - fabs(bn) / sql;
    const double ssr = sm + fabs(bn) / sqr;
    for (long long side = 0; side < 2; ++side) {
        const long long us = 4 + side;
        const long long vt = 6 + side;
        double sq = sql;
        double sense = -1.0;
        if (side == 1) {
            sq = sqr;
            sense = 1.0;
        }
        const double vb_s = sm * bn + work[vt][0] * work[vt][2]
            + work[vt][1] * work[vt][3];
        const double rho_s = work[us][0];
        work[8 + side][0] = rho_s;
        work[8 + side][1] = rho_s * sm;
        work[8 + side][2] = rho_s * vt2_1;
        work[8 + side][3] = rho_s * vt2_2;
        work[8 + side][4] = work[us][4] + sense * sq * (vb_s - vb2) * sign;
        work[8 + side][5] = bt2_1;
        work[8 + side][6] = bt2_2;
    }
    if (ssl >= 0.0) {
        for (long long c = 0; c < 7; ++c)
            flux[c] = work[1][c] + sl * (work[4][c] - work[0][c]);
    } else if (sm >= 0.0) {
        for (long long c = 0; c < 7; ++c)
            flux[c] = work[1][c] + sl * (work[4][c] - work[0][c])
                + ssl * (work[8][c] - work[4][c]);
    } else if (ssr >= 0.0) {
        for (long long c = 0; c < 7; ++c)
            flux[c] = work[3][c] + sr * (work[5][c] - work[2][c])
                + ssr * (work[9][c] - work[5][c]);
    } else {
        for (long long c = 0; c < 7; ++c)
            flux[c] = work[3][c] + sr * (work[5][c] - work[2][c]);
    }
}

}  // namespace

extern "C" __global__
void mhd_sweep(
    Array3D<double> prim,
    Array2D<double> bn,
    long long axis,
    long long limiter,
    double gamma,
    Array3D<double> flux
) {
    const long long n = prim.shape[1 + axis];
    const long long lines = prim.shape[2 - axis];
    const long long faces = n - 3;
    CUNUMPY_THREAD_1D(index, faces * lines);
    const long long k = index / lines;
    const long long line = index % lines;
    // the primitive variables of the cells around the face in normal form
    double q[4][7];
    for (long long s = 0; s < 4; ++s)
        for (long long c = 0; c < 7; ++c)
            q[s][c] = axis == 0 ? prim(component(c, axis), k + s, line)
                                : prim(component(c, axis), line, k + s);
    double left[7];
    double right[7];
    for (long long c = 0; c < 7; ++c) {
        const double slope_left = limited_slope(
            q[1][c] - q[0][c], q[2][c] - q[1][c], limiter);
        const double slope_right = limited_slope(
            q[2][c] - q[1][c], q[3][c] - q[2][c], limiter);
        left[c] = q[1][c] + 0.5 * slope_left;
        right[c] = q[2][c] - 0.5 * slope_right;
    }
    // first order where a reconstructed density or pressure is not positive
    if (left[0] <= 0.0 || left[4] <= 0.0 || right[0] <= 0.0 || right[4] <= 0.0) {
        for (long long c = 0; c < 7; ++c) {
            left[c] = q[1][c];
            right[c] = q[2][c];
        }
    }
    const double normal = axis == 0 ? bn(k + 2, line) : bn(line, k + 2);
    double work[10][7];
    double face_flux[7];
    hlld_face(left, right, normal, gamma, work, face_flux);
    for (long long c = 0; c < 7; ++c)
        if (axis == 0) flux(c, k, line) = face_flux[c];
        else flux(c, line, k) = face_flux[c];
}
