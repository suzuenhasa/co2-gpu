// ============================================================================
// co2-swath-gpu — Full-Physics 3-Band Polarized GPU CO2 Retrieval Engine
//                 for NASA OCO-2 (v11.2r) & OCO-3 (v11r)
// (co2-gpu/cuda/co2_swath_gpu.cu)
//
// Architecture:
//   - 1 CUDA block (128 threads) = 1 OCO-2/OCO-3 sounding.
//   - Precomputes exact 12-layer HITRAN2020 Voigt + HITRAN2024 O2-air CIA
//     optical depths and exact (dT, dPs) pressure-broadening/column derivatives
//     across all 27,516 fine monochromatic wavenumbers (O2-A + WCO2 + SCO2).
//   - Runs 30 parallel inhomogeneous 12-layer 3-Stokes polarized Adding-Doubling
//     solves (3 bands x 10 ACOS LSI optical-depth anchors) with exact OCO-2/3
//     linear polarizer Stokes projection [m0, m1, m2] and 3 Bohren-Huffman Mie
//     aerosol/cirrus modes (Dust, Fine Sulfate, Cirrus Ice).
//   - Evaluates exact line-by-line Beer-Lambert + LSI scattering + TSIS-1 HSRS
//     solar radiance with exact Doppler shift (v_obs, v_sun) and convolves with
//     the exact measured per-footprint 81-point OCO-2/OCO-3 ILS.
//   - Jointly solves NX = 19 state parameters via FP64 Cholesky Levenberg-Marquardt
//     Optimal Estimation across all ~2,600 valid channels per sounding.
// ============================================================================
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "co2_rt_vector.cuh"
#include "co2_hdf5.hpp"
#include "df64.cuh"

using namespace co2gpu;

#define CUDA_CHECK(call) do { \
    cudaError_t _e = (call); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "[CUDA ERR] %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
        exit(1); \
    } \
} while (0)

static constexpr int BLOCK_THREADS = 128;
static constexpr int MAX_NU = 10496; // >= max(10481, 8534, 8501)

// Per-block scratch workspace in global VRAM (allocated only for concurrent batch size!)
// Stores precomputed exact 12-layer fine-grid gas optical depths & derivatives for 1 sounding
struct SoundingWork {
    // Band 0 (O2-A): base O2+CIA, d(O2+CIA)/dPs, d(O2+CIA)/dT, base H2O
    float o2_base[MAX_NU], o2_dps[MAX_NU], o2_dt[MAX_NU], h2o_0[MAX_NU];
    // Band 1 (WCO2): base CO2(400ppm), CO2_grad, dCO2/dPs, dCO2/dT, H2O, CH4
    float c1_base[MAX_NU], c1_grad[MAX_NU], c1_dps[MAX_NU], c1_dt[MAX_NU], h2o_1[MAX_NU], ch4_1[MAX_NU];
    // Band 2 (SCO2): base CO2(400ppm), CO2_grad, dCO2/dPs, dCO2/dT, H2O
    float c2_base[MAX_NU], c2_grad[MAX_NU], c2_dps[MAX_NU], c2_dt[MAX_NU], h2o_2[MAX_NU];
    // Doppler-shifted solar irradiance * mus / (pi * d_es^2) [3 * MAX_NU]
    float sol_fac[3][MAX_NU];
    // Scratch fine-grid monochromatic radiances & derivatives during ILS convolution (reused per band!)
    // [0]: rad_hi, [1]: drad/d(tau_g) * base_factor, ... actually 10 fine-grid channels for exact ILS convolution!
    //   0: R_tot_hi (for residual + cost)
    //   1: S_unit_hi (unit-albedo surface contribution for exact quadratic albedo derivatives a0,a1,a2!)
    //   2: dR/dx0 (xco2_scale)
    //   3: dR/dx1 (co2_grad)
    //   4: dR/dx2 (d_psurf)
    //   5: dR/dx3 (d_temp)
    //   6: dR/dx4 (log_h2o)
    //   7: dR/dx5 (log_aod_dust)
    //   8: dR/dx6 (p_dust)
    //   9: dR/dx7 (log_aod_sulf)
    //  10: dR/dx8 (log_aod_ice)
    float hi_buf[12][MAX_NU]; // [0..10] + [11]=dR/dx9 (SIF)
    // Per-band convolved weighted residual & NX-col Jacobian for zero-atomic df64 normal equations!
    float j_ch[NX + 1][N_CHAN]; // [0..NX-1]=J_weighted, [NX]=r_weighted
    df64  H_mat[NX][NX];        // normal matrix kept in global scratch to cut shared memory & boost occupancy!
};

struct DevSoundingOut {
    float xco2_raw, co2_grad, psurf_hpa, d_temp_k, h2o_scale;
    float aod_dust, p_dust, aod_sulf, aod_ice, aod_tot, sif_rel;
    float alb_o2, alb_wc, alb_sc;
    float rms_o2_pct, rms_wc_pct, rms_sc_pct;
    int32_t n_iter, converged;
};

// Bilinear interpolation of HITRAN Voigt cross-section LUT [NP_LUT, NT_LUT, N_nu] at (p_hpa, T_K, i_nu)
__device__ __forceinline__ float interp_lut_pt(
    const float* __restrict__ lut, int Nnu,
    int ip, float fp, int it0, float ft0, int it1, float ft1, int inu
) {
    size_t sP = (size_t)NT_LUT * Nnu;
    float v0 = (1.0f - ft0) * lut[ip * sP + it0 * Nnu + inu]
             + ft0 * lut[ip * sP + (it0 + 1) * Nnu + inu];
    float v1 = (1.0f - ft1) * lut[(ip + 1) * sP + it1 * Nnu + inu]
             + ft1 * lut[(ip + 1) * sP + (it1 + 1) * Nnu + inu];
    return (1.0f - fp) * v0 + fp * v1;
}

__device__ __forceinline__ void locate_pt(
    const DevPhysicsBundle& B, float p_hpa, float T_K,
    int& ip, float& fp, int& it0, float& ft0, int& it1, float& ft1
) {
    if (p_hpa <= B.p_grid[0]) { ip = 0; fp = 0.0f; }
    else if (p_hpa >= B.p_grid[NP_LUT - 1]) { ip = NP_LUT - 2; fp = 1.0f; }
    else {
        int lo = 0, hi = NP_LUT - 1;
        while (hi - lo > 1) { int m = (lo + hi) >> 1; if (B.p_grid[m] <= p_hpa) lo = m; else hi = m; }
        ip = lo; fp = (p_hpa - B.p_grid[lo]) / fmaxf(B.p_grid[lo + 1] - B.p_grid[lo], 1e-6f);
    }
    auto loc_t = [&](int idx_p, int& it, float& ft) {
        float dt = T_K - B.t_ref[idx_p];
        if (dt <= B.dt_off[0]) { it = 0; ft = 0.0f; }
        else if (dt >= B.dt_off[NT_LUT - 1]) { it = NT_LUT - 2; ft = 1.0f; }
        else {
            int lo = 0, hi = NT_LUT - 1;
            while (hi - lo > 1) { int m = (lo + hi) >> 1; if (B.dt_off[m] <= dt) lo = m; else hi = m; }
            it = lo; ft = (dt - B.dt_off[lo]) / fmaxf(B.dt_off[lo + 1] - B.dt_off[lo], 1e-6f);
        }
    };
    loc_t(ip, it0, ft0);
    loc_t(ip + 1, it1, ft1);
}

// Build vertical aerosol/cloud + Rayleigh profiles (full 12 Legendre moments) for band b across NLAY=12 layers
__device__ __forceinline__ void build_band_scat_profile(
    const DevPhysicsBundle& B, int b, float ps_hpa,
    float aod_dust, float p_dust, float aod_sulf, float aod_ice,
    float cos_th,
    float tau_ray_l[NLAY], float tau_aer_l[NLAY], float taus_aer_l[NLAY],
    float chi_aer_l[NLAY][N_CHI], float p11_aer_l[NLAY], float& tau_scat_tot
) {
    float tr_tot = (float)B.tau_ray_1atm[b] * (ps_hpa / 1013.25f);
    float td_b = aod_dust * B.ext_m[0 * 3 + b];
    float ts_b = aod_sulf * B.ext_m[1 * 3 + b];
    float ti_b = aod_ice  * B.ext_m[2 * 3 + b];

    float ssa0 = B.ssa_m[0 * 3 + b], ssa1 = B.ssa_m[1 * 3 + b], ssa2 = B.ssa_m[2 * 3 + b];
    const float* c0 = B.chi_m + (0 * 3 + b) * N_CHI;
    const float* c1 = B.chi_m + (1 * 3 + b) * N_CHI;
    const float* c2 = B.chi_m + (2 * 3 + b) * N_CHI;
    float p0 = eval_legendre_p11(c0, cos_th);
    float p1 = eval_legendre_p11(c1, cos_th);
    float p2 = eval_legendre_p11(c2, cos_th);

    // Gaussian vertical weights in normalized pressure sigma = (l+0.5)/NLAY
    float wd[NLAY], ws[NLAY], wi[NLAY];
    float swd = 0.0f, sws = 0.0f, swi = 0.0f;
    for (int l = 0; l < NLAY; ++l) {
        float sig = (l + 0.5f) / (float)NLAY;
        float dd = (sig - p_dust) * (1.0f / 0.14f);
        float ds = (sig - 0.90f)  * (1.0f / 0.12f);
        float di = (sig - 0.28f)  * (1.0f / 0.08f);
        wd[l] = expf(-0.5f * dd * dd); swd += wd[l];
        ws[l] = expf(-0.5f * ds * ds); sws += ws[l];
        wi[l] = expf(-0.5f * di * di); swi += wi[l];
    }
    tau_scat_tot = tr_tot + td_b + ts_b + ti_b;
    for (int l = 0; l < NLAY; ++l) {
        tau_ray_l[l] = tr_tot * (1.0f / (float)NLAY);
        float t0 = td_b * (wd[l] / fmaxf(swd, 1e-9f));
        float t1 = ts_b * (ws[l] / fmaxf(sws, 1e-9f));
        float t2 = ti_b * (wi[l] / fmaxf(swi, 1e-9f));
        float ta = t0 + t1 + t2;
        float tas0 = t0 * ssa0, tas1 = t1 * ssa1, tas2 = t2 * ssa2;
        float tas = tas0 + tas1 + tas2;
        tau_aer_l[l]  = ta;
        taus_aer_l[l] = tas;
        float inv = 1.0f / fmaxf(tas, 1e-12f);
        #pragma unroll
        for (int k = 0; k < N_CHI; ++k) {
            chi_aer_l[l][k] = (tas0 * c0[k] + tas1 * c1[k] + tas2 * c2[k]) * inv;
        }
        p11_aer_l[l] = (tas0 * p0 + tas1 * p1 + tas2 * p2) * inv;
    }
}

// Parallel block-cooperative Cholesky solver for SPD NX x NX matrix in Dekker-Knuth df64 (FP64_OPS = 0!)
// Operates in-place on shared s_A[NX][NX] (lower triangle becomes L) and writes solution to s_dx[NX].
__device__ __noinline__ bool solve_chol_nx_block(df64 s_A[NX][NX], const df64 s_b[NX], df64 s_dx[NX], int& s_ok, int tid) {
    if (tid == 0) s_ok = 1;
    __syncthreads();
    #pragma unroll 1
    for (int k = 0; k < NX; ++k) {
        if (tid == 0) {
            df64 diag = s_A[k][k];
            if (diag.hi <= 1e-18f || !isfinite(diag.hi)) s_ok = 0;
            else s_A[k][k] = df64_sqrt(diag);
        }
        __syncthreads();
        if (!s_ok) return false;
        df64 lkk = s_A[k][k];
        if (tid > k && tid < NX) {
            s_A[tid][k] = df64_div(s_A[tid][k], lkk);
        }
        __syncthreads();
        if (tid > k && tid < NX) {
            df64 lik = s_A[tid][k];
            #pragma unroll 1
            for (int j = k + 1; j <= tid; ++j) {
                s_A[tid][j] = df64_sub(s_A[tid][j], df64_mul(lik, s_A[j][k]));
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        df64 y[NX];
        #pragma unroll 1
        for (int i = 0; i < NX; ++i) {
            df64 s = s_b[i];
            #pragma unroll 1
            for (int k = 0; k < i; ++k) s = df64_sub(s, df64_mul(s_A[i][k], y[k]));
            y[i] = df64_div(s, s_A[i][i]);
        }
        #pragma unroll 1
        for (int i = NX - 1; i >= 0; --i) {
            df64 s = y[i];
            #pragma unroll 1
            for (int k = i + 1; k < NX; ++k) s = df64_sub(s, df64_mul(s_A[k][i], s_dx[k]));
            s_dx[i] = df64_div(s, s_A[i][i]);
        }
    }
    __syncthreads();
    return true;
}

__device__ __forceinline__ void clamp_co2_state(float x[NX], bool is_ocean) {
    x[0] = fmaxf(0.80f, fminf(1.30f, x[0]));    // XCO2 in [320 .. 520 ppm]
    x[1] = fmaxf(-0.12f, fminf(0.12f, x[1]));   // CO2 grad in [-48 .. +48 ppm]
    x[2] = fmaxf(-45.0f, fminf(45.0f, x[2]));   // dPsurf in [-45 .. +45 hPa]
    x[3] = fmaxf(-15.0f, fminf(15.0f, x[3]));   // dTemp in [-15 .. +15 K]
    x[4] = fmaxf(-1.5f, fminf(1.5f, x[4]));     // log(H2O scale)
    x[5] = fmaxf(-6.9f, fminf(0.5f, x[5]));     // log(AOD_dust) in [0.001 .. 1.65]
    x[6] = fmaxf(0.18f, fminf(0.95f, x[6]));    // p_dust / Ps
    x[7] = fmaxf(-6.9f, fminf(0.5f, x[7]));     // log(AOD_sulf)
    x[8] = fmaxf(-7.6f, fminf(0.3f, x[8]));     // log(AOD_ice)
    x[9] = fmaxf(0.0f, fminf(0.020f, x[9]));    // SIF_757 (0..2% of F_sun*mus/pi, physically bounded!)
    float a0_max = is_ocean ? 12.0f : 1.20f;
    float a1_lim = is_ocean ? 1.50f : 0.30f;
    float a2_lim = is_ocean ? 0.80f : 0.20f;
    for (int b = 0; b < 3; ++b) {
        int o = 10 + 3 * b;
        x[o]     = fmaxf(0.005f, fminf(a0_max, x[o]));
        x[o + 1] = fmaxf(-a1_lim, fminf(a1_lim, x[o + 1]));
        x[o + 2] = fmaxf(-a2_lim, fminf(a2_lim, x[o + 2]));
    }
    for (int j = 19; j < NX; ++j) x[j] = fmaxf(-25.0f, fminf(25.0f, x[j]));
}

// Out-of-line 3x3 df64 linear least-squares solver for 757 nm Fe I Fraunhofer SIF pre-retrieval
// (keeps main kernel register count low for maximum RTX 2070 SM occupancy!)
__device__ __noinline__ float solve_sif_3x3_df64(const float* fn_arr, const float* yn_arr, int c0, int c1, float m0) {
    int n_win = c1 - c0 + 1;
    df64 M3[3][3], b3[3];
    #pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        b3[r] = df64_from_float(0.0f);
        #pragma unroll 1
        for (int col = 0; col < 3; ++col) M3[r][col] = df64_from_float(0.0f);
    }
    float cmid = 0.5f * (float)(c0 + c1);
    float inv_h = 2.0f / fmaxf((float)(c1 - c0), 1.0f);
    int n_ok = 0;
    #pragma unroll 1
    for (int k = 0; k < n_win; ++k) {
        float fn = fn_arr[k];
        if (fn <= 0.0f) continue;
        float yn = yn_arr[k];
        float u = ((float)(c0 + k) - cmid) * inv_h;
        float phi[3] = { fn, fn * u, 1.0f };
        #pragma unroll 1
        for (int r = 0; r < 3; ++r) {
            b3[r] = df64_kahan_ff(b3[r], phi[r], yn);
            #pragma unroll 1
            for (int col = 0; col < 3; ++col) {
                M3[r][col] = df64_kahan_ff(M3[r][col], phi[r], phi[col]);
            }
        }
        n_ok++;
    }
    if (n_ok < 15) return 0.002f;
    #pragma unroll 1
    for (int r = 0; r < 3; ++r) {
        b3[r] = df64_renorm(b3[r]);
        #pragma unroll 1
        for (int col = 0; col < 3; ++col) M3[r][col] = df64_renorm(M3[r][col]);
    }
    M3[2][2] = df64_add(M3[2][2], df64_from_float(1e-6f));
    #pragma unroll 1
    for (int p = 0; p < 3; ++p) {
        if (fabsf(M3[p][p].hi) < 1e-12f) return 0.002f;
        df64 piv = M3[p][p];
        #pragma unroll 1
        for (int r = p + 1; r < 3; ++r) {
            df64 f = df64_div(M3[r][p], piv);
            #pragma unroll 1
            for (int col = p; col < 3; ++col) M3[r][col] = df64_sub(M3[r][col], df64_mul(f, M3[p][col]));
            b3[r] = df64_sub(b3[r], df64_mul(f, b3[p]));
        }
    }
    if (fabsf(M3[2][2].hi) <= 1e-12f) return 0.002f;
    float fs_n = df64_to_float(df64_div(b3[2], M3[2][2]));
    float sif_est = fs_n / fmaxf(0.1f, m0);
    return isfinite(sif_est) ? fmaxf(0.0f, fminf(0.012f, sif_est)) : 0.002f;
}

__global__ void co2_retrieve_kernel(
    DevPhysicsBundle B, DevILS ILS,
    const DevSoundingIn* __restrict__ sin_arr,
    const float* __restrict__ rad_obs_all, // [N_b * 3 * N_CHAN]
    const float* __restrict__ rad_sig_all, // [N_b * 3 * N_CHAN]
    SoundingWork* __restrict__ work_pool,  // [N_b]
    DevSoundingOut* __restrict__ sout_arr,
    float* __restrict__ res_dump_all,      // optional [N_b * 3 * N_CHAN] normalized residuals (nullptr if disabled)
    int N_b, int max_iter
) {
    int sid = blockIdx.x;
    if (sid >= N_b) return;
    int tid = threadIdx.x;

    const DevSoundingIn& S = sin_arr[sid];
    SoundingWork& W = work_pool[sid];
    const float* y_obs = rad_obs_all + (size_t)sid * 3 * N_CHAN;
    const float* y_sig = rad_sig_all + (size_t)sid * 3 * N_CHAN;

    constexpr float PI = 3.14159265358979323846f;

    float mus = S.mus;
    float muv = S.muv;
    float cos_dphi = S.cos_dphi, sin_dphi = S.sin_dphi;
    float ss = sqrtf(fmaxf(0.0f, 1.0f - mus * mus));
    float sv = sqrtf(fmaxf(0.0f, 1.0f - muv * muv));
    float cos_th = fmaxf(-1.0f, fminf(1.0f, -mus * muv + ss * sv * cos_dphi));
    float airm = 1.0f / mus + 1.0f / muv;
    bool is_ocean = (S.land_frac < 5.0f);
    float f_pol_glint[3] = { 1.0f, 1.0f, 1.0f };
    float r_glint_prior[3] = { 0.25f, 0.22f, 0.12f };
    if (is_ocean) {
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            eval_coxmunk_glint_pol(b, mus, muv, cos_dphi, sin_dphi,
                                   S.stokes[b][0], S.stokes[b][1], S.stokes[b][2],
                                   S.wind_speed, f_pol_glint[b], r_glint_prior[b]);
        }
    }

    float ps_met = S.ps_met_hpa; // hPa
    // Hydrostatic dry-air layer column prefactor [molec / cm^2 per hPa]:
    //   dp_Pa = 100 * dp_hpa; N_dry = (1 - q) * dp_Pa / (g * m_dry) * 1e-4
    //   100 * 1e-4 / (9.80665 * 28.9647e-3 / 6.02214076e23) = 2.120084e22 molec / (cm^2 hPa)
    constexpr float C_NDRY_HPA = 2.120084e22f;

    // ------------------------------------------------------------------------
    // STEP 1: Precompute exact 12-layer HITRAN2020 Voigt + O2-CIA optical depths
    //         and exact (dPs, dT) derivatives ONCE per sounding across all 27,516 nu!
    // ------------------------------------------------------------------------
    __shared__ float sh_nd[NLAY], sh_nh[NLAY], sh_nair18[NLAY];
    __shared__ int   sh_ip[NLAY], sh_it0[NLAY], sh_it1[NLAY];
    __shared__ float sh_fp[NLAY], sh_ft0[NLAY], sh_ft1[NLAY];
    // Shifted P (+15 hPa) & T (+8 K) for exact finite-difference derivatives of Voigt cross-sections
    __shared__ int   sh_ipP[NLAY], sh_it0P[NLAY], sh_it1P[NLAY];
    __shared__ float sh_fpP[NLAY], sh_ft0P[NLAY], sh_ft1P[NLAY];
    __shared__ int   sh_it0T[NLAY], sh_it1T[NLAY];
    __shared__ float sh_ft0T[NLAY], sh_ft1T[NLAY];

    if (tid < NLAY) {
        int l = tid;
        float dp_hpa = ps_met * (1.0f / (float)NLAY);
        float pm = ps_met * ((l + 0.5f) / (float)NLAY);
        float tk = S.t_lay[l];
        float qk = S.q_lay[l];
        // Exact spherical-shell Chapman slant-path correction relative to flat-Earth airmass
        // (essential for high-SZA polar orbits & OCO-3 late-afternoon ISS passes!)
        float z_km = -8.0f * logf(fmaxf(pm / fmaxf(ps_met, 100.0f), 1e-4f));
        float r_rat = 6371.0f / (6371.0f + z_km);
        float r2 = r_rat * r_rat;
        float mus_l = sqrtf(fmaxf(0.02f, 1.0f - r2 * (1.0f - mus * mus)));
        float muv_l = sqrtf(fmaxf(0.02f, 1.0f - r2 * (1.0f - muv * muv)));
        float f_sph = (1.0f / mus_l + 1.0f / muv_l) / (1.0f / mus + 1.0f / muv);
        sh_nd[l] = f_sph * (1.0f - qk) * dp_hpa * C_NDRY_HPA;
        sh_nh[l] = (qk * 1.60779f / fmaxf(1.0f - qk, 0.5f)) * sh_nd[l];
        // n_air [molec/cm^3] * 1e-18 = (pm*100 / (1.380649e-23 * tk)) * 1e-6 * 1e-18 = 7.24297 * pm / tk
        sh_nair18[l] = 7.24297f * pm / fmaxf(tk, 150.0f);

        locate_pt(B, pm, tk, sh_ip[l], sh_fp[l], sh_it0[l], sh_ft0[l], sh_it1[l], sh_ft1[l]);
        float pm_P = (ps_met + 15.0f) * ((l + 0.5f) / (float)NLAY);
        locate_pt(B, pm_P, tk, sh_ipP[l], sh_fpP[l], sh_it0P[l], sh_ft0P[l], sh_it1P[l], sh_ft1P[l]);
        int dum_ip; float dum_fp;
        locate_pt(B, pm, tk + 8.0f, dum_ip, dum_fp, sh_it0T[l], sh_ft0T[l], sh_it1T[l], sh_ft1T[l]);
    }
    __syncthreads();

    float ps_scale_p15 = (ps_met + 15.0f) / ps_met;
    float inv_dPs = 1.0f / 15.0f;
    float inv_dT  = 1.0f / 8.0f;

    // Band 0 (O2-A) fine grid precomputation (pure FP32 Doppler shift — zero FP64!)
    int N0 = B.n_nu[0];
    float sol_scale = mus / (PI * S.d_es * S.d_es);
    float beta_s = S.beta_sun;
    float r0_nu = B.nu0_over_dnu[0];
    for (int i = tid; i < N0; i += BLOCK_THREADS) {
        float fi = (float)i + (r0_nu + (float)i) * beta_s;
        int i0 = max(0, min(N0 - 2, (int)floorf(fi)));
        float frac = fmaxf(0.0f, fminf(1.0f, fi - i0));
        W.sol_fac[0][i] = ((1.0f - frac) * B.solar[0][i0] + frac * B.solar[0][i0 + 1]) * sol_scale;

        float t_o2 = 0.0f, t_o2P = 0.0f, t_o2T = 0.0f, t_h = 0.0f;
        float kcia = B.cia_o2[i];
        #pragma unroll
        for (int l = 0; l < NLAY; ++l) {
            float no2 = 0.20946f * sh_nd[l];
            float s0 = interp_lut_pt(B.sig_o2_0, N0, sh_ip[l], sh_fp[l], sh_it0[l], sh_ft0[l], sh_it1[l], sh_ft1[l], i);
            float sP = interp_lut_pt(B.sig_o2_0, N0, sh_ipP[l], sh_fpP[l], sh_it0P[l], sh_ft0P[l], sh_it1P[l], sh_ft1P[l], i);
            float sT = interp_lut_pt(B.sig_o2_0, N0, sh_ip[l], sh_fp[l], sh_it0T[l], sh_ft0T[l], sh_it1T[l], sh_ft1T[l], i);
            float sh = interp_lut_pt(B.sig_h2o_0, N0, sh_ip[l], sh_fp[l], sh_it0[l], sh_ft0[l], sh_it1[l], sh_ft1[l], i);
            float cia_l = (no2 * 1e-22f) * sh_nair18[l] * kcia;
            t_o2  += no2 * s0 + cia_l;
            t_o2P += (no2 * ps_scale_p15) * sP + cia_l * (ps_scale_p15 * ps_scale_p15);
            t_o2T += no2 * sT + cia_l * (S.t_lay[l] / (S.t_lay[l] + 8.0f));
            t_h   += sh_nh[l] * sh;
        }
        // Official NASA ABSCO v5.2 includes exact SDV + line mixing + CIA (scale = 1.000);
        // Open HITRAN2020 Voigt fallback applies empirical 1.030 effective O2-A scale
        float C_O2_ABSCO = (B.use_absco != 0) ? 1.000f : 1.030f;
        W.o2_base[i] = C_O2_ABSCO * t_o2;
        W.o2_dps[i]  = C_O2_ABSCO * (t_o2P - t_o2) * inv_dPs;
        W.o2_dt[i]   = C_O2_ABSCO * (t_o2T - t_o2) * inv_dT;
        W.h2o_0[i]   = t_h;
    }

    // Band 1 (WCO2) fine grid precomputation
    int N1 = B.n_nu[1];
    float r1_nu = B.nu0_over_dnu[1];
    for (int i = tid; i < N1; i += BLOCK_THREADS) {
        float fi = (float)i + (r1_nu + (float)i) * beta_s;
        int i0 = max(0, min(N1 - 2, (int)floorf(fi)));
        float frac = fmaxf(0.0f, fminf(1.0f, fi - i0));
        W.sol_fac[1][i] = ((1.0f - frac) * B.solar[1][i0] + frac * B.solar[1][i0 + 1]) * sol_scale;

        float tc = 0.0f, tg = 0.0f, tcP = 0.0f, tcT = 0.0f, th = 0.0f, tm = 0.0f;
        #pragma unroll
        for (int l = 0; l < NLAY; ++l) {
            float nco2 = 400.0e-6f * sh_nd[l];
            float tilt = ((l + 0.5f) / (float)NLAY) - 0.5f; // -0.46 (TOA) .. +0.46 (surface)
            float s0 = interp_lut_pt(B.sig_co2_1, N1, sh_ip[l], sh_fp[l], sh_it0[l], sh_ft0[l], sh_it1[l], sh_ft1[l], i);
            float sP = interp_lut_pt(B.sig_co2_1, N1, sh_ipP[l], sh_fpP[l], sh_it0P[l], sh_ft0P[l], sh_it1P[l], sh_ft1P[l], i);
            float sT = interp_lut_pt(B.sig_co2_1, N1, sh_ip[l], sh_fp[l], sh_it0T[l], sh_ft0T[l], sh_it1T[l], sh_ft1T[l], i);
            float sh = interp_lut_pt(B.sig_h2o_1, N1, sh_ip[l], sh_fp[l], sh_it0[l], sh_ft0[l], sh_it1[l], sh_ft1[l], i);
            float sm = interp_lut_pt(B.sig_ch4_1, N1, sh_ip[l], sh_fp[l], sh_it0[l], sh_ft0[l], sh_it1[l], sh_ft1[l], i);
            tc  += nco2 * s0;
            tg  += nco2 * tilt * s0;
            tcP += (nco2 * ps_scale_p15) * sP;
            tcT += nco2 * sT;
            th  += sh_nh[l] * sh;
            tm  += (1.92e-6f * sh_nd[l]) * sm;
        }
        // Payne et al. (2020) / OCO-2 ACOS v11 WCO2 ABSCO v5.x scaling (0.995)
        float c1_sc = (B.use_absco != 0) ? 0.995f : 1.000f;
        W.c1_base[i] = c1_sc * tc;
        W.c1_grad[i] = c1_sc * tg;
        W.c1_dps[i]  = c1_sc * (tcP - tc) * inv_dPs;
        W.c1_dt[i]   = c1_sc * (tcT - tc) * inv_dT;
        W.h2o_1[i]   = th;
        W.ch4_1[i]   = tm;
    }

    // Band 2 (SCO2) fine grid precomputation
    int N2 = B.n_nu[2];
    float r2_nu = B.nu0_over_dnu[2];
    for (int i = tid; i < N2; i += BLOCK_THREADS) {
        float fi = (float)i + (r2_nu + (float)i) * beta_s;
        int i0 = max(0, min(N2 - 2, (int)floorf(fi)));
        float frac = fmaxf(0.0f, fminf(1.0f, fi - i0));
        W.sol_fac[2][i] = ((1.0f - frac) * B.solar[2][i0] + frac * B.solar[2][i0 + 1]) * sol_scale;

        float tc = 0.0f, tg = 0.0f, tcP = 0.0f, tcT = 0.0f, th = 0.0f;
        #pragma unroll
        for (int l = 0; l < NLAY; ++l) {
            float nco2 = 400.0e-6f * sh_nd[l];
            float tilt = ((l + 0.5f) / (float)NLAY) - 0.5f;
            float s0 = interp_lut_pt(B.sig_co2_2, N2, sh_ip[l], sh_fp[l], sh_it0[l], sh_ft0[l], sh_it1[l], sh_ft1[l], i);
            float sP = interp_lut_pt(B.sig_co2_2, N2, sh_ipP[l], sh_fpP[l], sh_it0P[l], sh_ft0P[l], sh_it1P[l], sh_ft1P[l], i);
            float sT = interp_lut_pt(B.sig_co2_2, N2, sh_ip[l], sh_fp[l], sh_it0T[l], sh_ft0T[l], sh_it1T[l], sh_ft1T[l], i);
            float sh = interp_lut_pt(B.sig_h2o_2, N2, sh_ip[l], sh_fp[l], sh_it0[l], sh_ft0[l], sh_it1[l], sh_ft1[l], i);
            tc  += nco2 * s0;
            tg  += nco2 * tilt * s0;
            tcP += (nco2 * ps_scale_p15) * sP;
            tcT += nco2 * sT;
            th  += sh_nh[l] * sh;
        }
        W.c2_base[i] = tc;
        W.c2_grad[i] = tg;
        W.c2_dps[i]  = (tcP - tc) * inv_dPs;
        W.c2_dt[i]   = (tcT - tc) * inv_dT;
        W.h2o_2[i]   = th;
    }
    __syncthreads();

    // ------------------------------------------------------------------------
    // STEP 1.5 & 2: 757 nm Fraunhofer In-Filling SIF Pre-Retrieval + Smart Init
    // ------------------------------------------------------------------------
    __shared__ float s_x[NX], s_xt[NX], s_lam;
    __shared__ df64  s_A[NX][NX], s_g[NX], s_dx[NX], s_cost;
    __shared__ int   s_done, s_chol_ok;
    __shared__ float s_cont_sol[3]; // band-center solar factor for SIF & albedo normalization
    __shared__ float s_dopp_shift[3]; // fractional fine-grid index shift for satellite Doppler v_obs!
    __shared__ float s_sif_pre;       // independent 757 nm Fraunhofer SIF pre-retrieval!

    if (tid == 0) {
        for (int b = 0; b < 3; ++b) {
            s_cont_sol[b] = W.sol_fac[b][B.n_nu[b] / 2];
            s_dopp_shift[b] = S.dopp_shift[b];
        }
        s_sif_pre = is_ocean ? 0.0f : 0.002f;
    }
    __syncthreads();

    // Independent 757.0-759.25 nm Fe I Fraunhofer line in-filling SIF pre-retrieval (land only, zero O2-A coupling!)
    if (!is_ocean) {
        int c0 = ILS.sif_c0[S.fp], c1 = ILS.sif_c1[S.fp];
        if (c1 > c0 + 12) {
            float shf = s_dopp_shift[0];
            int sh_i = (int)floorf(shf);
            float sh_f = shf - sh_i;
            const int* sidx = ILS.start_idx[0] + S.fp * N_CHAN;
            const float* wt = ILS.weights[0] + S.fp * N_CHAN * K_ILS;
            const uint8_t* bad = ILS.bad[0] + S.fp * N_CHAN;
            float inv_cs = 1.0f / fmaxf(s_cont_sol[0], 1e10f);
            // Convolve solar spectrum onto Fraunhofer micro-window channels [c0..c1]
            int n_win = c1 - c0 + 1;
            for (int k = tid; k < n_win; k += BLOCK_THREADS) {
                int c = c0 + k;
                float sig = y_sig[c];
                if (bad[c] || sig > 1e25f) { W.hi_buf[0][k] = -1.0f; continue; }
                int ic = sidx[c] + sh_i;
                const float* wc = wt + c * K_ILS;
                float f_conv = 0.0f;
                for (int j = 0; j < K_ILS; ++j) {
                    float wk = wc[j];
                    if (wk == 0.0f) continue;
                    int idx0 = max(0, min(N0 - 2, ic + c_ils_off[j]));
                    float v = (1.0f - sh_f) * W.sol_fac[0][idx0] + sh_f * W.sol_fac[0][idx0 + 1];
                    f_conv = fmaf(wk, v, f_conv);
                }
                W.hi_buf[0][k] = f_conv * inv_cs;
                W.hi_buf[1][k] = y_obs[c] * inv_cs;
            }
            __syncthreads();
            // Solve 3x3 linear least-squares y_n = (p0 + p1*u)*f_n + fs_n on thread 0 in df64
            if (tid == 0) {
                s_sif_pre = solve_sif_3x3_df64(W.hi_buf[0], W.hi_buf[1], c0, c1, S.stokes[0][0]);
            }
            __syncthreads();
        }
    }

    if (tid == 0) {
        const float x_pr[NX] = {
            1.060f, // xco2_scale (424 ppm prior)
            0.0f,   // co2_grad
            0.0f,   // d_psurf [hPa]
            0.0f,   // d_temp [K]
            0.0f,   // log_h2o
           -4.4f,   // log_aod_dust (~0.012 clear-sky prior)
            0.80f,  // p_dust / Ps
           -3.0f,   // log_aod_sulf (~0.050 dominant continental fine mode)
           -6.5f,   // log_aod_ice  (~0.0015 clear-sky cirrus prior)
            s_sif_pre, // sif_757 initialized from 757 nm Fraunhofer in-filling!
            0.25f, 0.0f, 0.0f, // alb O2A
            0.22f, 0.0f, 0.0f, // alb WCO2
            0.12f, 0.0f, 0.0f, // alb SCO2
            0.0f, 0.0f, 0.0f,  // O2A EOFs
            0.0f, 0.0f, 0.0f,  // WCO2 EOFs
            0.0f, 0.0f, 0.0f   // SCO2 EOFs
        };
        for (int j = 0; j < NX; ++j) s_x[j] = x_pr[j];
        // Estimate initial albedos (or ocean Cox-Munk glint scale) directly from continuum radiances!
        for (int b = 0; b < 3; ++b) {
            float rmax = 0.0f;
            for (int c = 40; c < 970; c += 8) {
                float rv = y_obs[b * N_CHAN + c];
                if (isfinite(rv) && rv > rmax) rmax = rv;
            }
            float m0 = fmaxf(0.1f, S.stokes[b][0]);
            if (is_ocean) {
                float a0 = fmaxf(0.01f, fminf(10.0f, rmax / fmaxf(m0 * f_pol_glint[b] * s_cont_sol[b], 1e10f)));
                s_x[10 + 3 * b] = a0;
            } else {
                float a0 = fmaxf(0.02f, fminf(0.85f, rmax / fmaxf(m0 * s_cont_sol[b], 1e10f)));
                s_x[10 + 3 * b] = a0;
            }
        }
        s_lam = 1e-2f;
        s_done = 0;
    }
    __syncthreads();

    // Prior mean & inverse variance 1/sigma^2 (ACOS v11 physical priors on Ps/T/aerosol; Fraunhofer SIF anchor!)
    const float x_prior[NX] = {
        1.060f, 0.0f, 0.0f, 0.0f, 0.0f,
       -4.4f, 0.80f, -3.0f, -6.5f, s_sif_pre,
        is_ocean ? r_glint_prior[0] : 0.25f, 0.0f, 0.0f,
        is_ocean ? r_glint_prior[1] : 0.22f, 0.0f, 0.0f,
        is_ocean ? r_glint_prior[2] : 0.12f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f,
        0.0f, 0.0f, 0.0f
    };
    const float eof_inv_sa2 = ILS.has_eof ? (1.0f / (5.0f * 5.0f)) : 1e6f;
    const float sif_inv_sa2 = is_ocean ? (1.0f / (0.0002f * 0.0002f)) : (1.0f / (0.0008f * 0.0008f));
    const float a0_inv_sa2  = is_ocean ? 0.001f : 0.01f;
    const float inv_sa2[NX] = {
        1.0f / (0.15f * 0.15f),     // xco2_scale (sigma = 60 ppm -> practically unregularized!)
        1.0f / (0.015f * 0.015f),   // co2_grad   (sigma = 6 ppm vertical tilt, ACOS-consistent)
        1.0f / (2.5f * 2.5f),       // d_psurf    (sigma = 2.5 hPa vs GEOS-5 FP-IT Met)
        1.0f / (1.5f * 1.5f),       // d_temp     (sigma = 1.5 K vs GEOS-5 Met, matches ACOS v11!)
        1.0f / (0.6f * 0.6f),       // log_h2o
        1.0f / (0.8f * 0.8f),       // log_aod_dust (clear-sky coarse dust prior ~0.012)
        1.0f / (0.25f * 0.25f),     // p_dust
        1.0f / (0.9f * 0.9f),       // log_aod_sulf (continental fine mode prior ~0.050)
        1.0f / (0.7f * 0.7f),       // log_aod_ice (tight clear-sky cirrus prior)
        sif_inv_sa2,                // sif_757 (anchored to 757 nm Fraunhofer pre-retrieval!)
        a0_inv_sa2, 1.0f, 4.0f,     // O2A albedo / ocean glint
        a0_inv_sa2, 1.0f, 4.0f,     // WCO2 albedo / ocean glint
        a0_inv_sa2, 1.0f, 4.0f,     // SCO2 albedo / ocean glint
        eof_inv_sa2, eof_inv_sa2, eof_inv_sa2,
        eof_inv_sa2, eof_inv_sa2, eof_inv_sa2,
        eof_inv_sa2, eof_inv_sa2, eof_inv_sa2
    };

    // Shared arrays for 3-band LSI anchors (base + 4 aerosol finite-diff perturbations!)
    __shared__ AnchorVec sh_anch[3][N_ANCH];
    __shared__ AnchorVec sh_anch_p[4][3][N_ANCH]; // pert of x[5], x[6], x[7], x[8]
    __shared__ float sh_tau_s[3], sh_tau_s_p[4][3];
    __shared__ df64  sh_red[BLOCK_THREADS];

    // Helper: compute 30 parallel (3 bands x 10 anchors) polarized layered RT solves
    auto compute_anchors = [&](const float xv[NX], AnchorVec dst[3][N_ANCH], float dst_ts[3]) {
        float ps = ps_met + xv[2];
        float ad = expf(xv[5]), pd = xv[6], as = expf(xv[7]), ai = expf(xv[8]);
        if (tid < 3 * N_ANCH) {
            int b = tid / N_ANCH;
            int ia = tid % N_ANCH;
            float f_gas[NLAY];
            #pragma unroll
            for (int l = 0; l < NLAY; ++l) f_gas[l] = 1.0f / (float)NLAY;
            float tr_l[NLAY], ta_l[NLAY], tas_l[NLAY], chi_l[NLAY][N_CHI], p11_l[NLAY], ts_tot;
            build_band_scat_profile(B, b, ps, ad, pd, as, ai, cos_th, tr_l, ta_l, tas_l, chi_l, p11_l, ts_tot);
            eval_anchor_layered_pol(b, c_tau_anch[ia], f_gas, tr_l, ta_l, tas_l, chi_l, p11_l,
                                    mus, muv, cos_dphi, sin_dphi,
                                    S.stokes[b][0], S.stokes[b][1], S.stokes[b][2], dst[b][ia]);
            if (ia == 0) dst_ts[b] = ts_tot;
        }
        __syncthreads();
    };

    // Helper: evaluate exact band fine-grid reflectance R_hi(tau_g) + EXACT analytical derivatives!
    // Land: Lambertian multiple-reflection coupling; Ocean: Polarized Cox-Munk direct-beam glint + diffuse water!
    auto eval_rad_hi = [&](int b, float tau_g, float alb_nu, float sif_term,
                           const AnchorVec anch[N_ANCH], float tau_scat,
                           float& R_tot, float& dR_dtaug, float& dR_dalb) {
        float R_p, T_p, s_b, dRp, dTp, dsb;
        interp_anchor(anch, tau_g, R_p, T_p, s_b, dRp, dTp, dsb);
        float dsif_dg = (b == 0) ? (-sif_term / muv) : 0.0f;
        if (!is_ocean) {
            float den = fmaxf(1.0f - s_b * alb_nu, 0.25f);
            float inv_den = 1.0f / den;
            float R_unit_alb = T_p * inv_den;
            R_tot = R_p + alb_nu * R_unit_alb + sif_term;
            dR_dalb = R_unit_alb * inv_den;
            float dsurf_dg = alb_nu * (dTp * inv_den + R_unit_alb * alb_nu * dsb * inv_den);
            dR_dtaug = dRp + dsurf_dg + dsif_dg;
        } else {
            // Exact polarized Cox-Munk direct-beam specular glint + realistic open-ocean water-leaving term
            // (liquid water is pitch black in NIR/SWIR: alb_d = 0.001 O2-A, 0.0002 WCO2/SCO2!)
            float m0 = S.stokes[b][0];
            float R_dir = m0 * expf(-fminf((tau_g + tau_scat) * airm, 40.0f));
            float R_spec_unit = f_pol_glint[b] * R_dir;
            float alb_d = (b == 0) ? 0.001f : 0.0002f;
            float inv_dd = 1.0f / fmaxf(1.0f - s_b * alb_d, 0.25f);
            float R_ua_d = T_p * inv_dd;
            R_tot = R_p + alb_nu * R_spec_unit + alb_d * R_ua_d + sif_term;
            dR_dalb = R_spec_unit;
            float ddiff_dg = alb_d * (dTp * inv_dd + R_ua_d * alb_d * dsb * inv_dd);
            dR_dtaug = dRp - airm * alb_nu * R_spec_unit + ddiff_dg + dsif_dg;
        }
    };

    // Helper: evaluate total cost (chi^2 + prior) for a state vector xv[NX] across all 3 bands in df64 (FP64_OPS = 0!)
    auto eval_cost_block = [&](const float xv[NX]) -> df64 {
        compute_anchors(xv, sh_anch, sh_tau_s);
        df64 loc_c = df64_from_float(0.0f);
        float xco2 = xv[0], cgrad = xv[1], dps = xv[2], dtk = xv[3], fh2o = expf(xv[4]);
        for (int b = 0; b < 3; ++b) {
            int Nnu = B.n_nu[b];
            float a0 = xv[10 + 3 * b], a1 = xv[11 + 3 * b], a2 = xv[12 + 3 * b];
            float inv_n = 2.0f / (float)(Nnu - 1);
            float m0 = S.stokes[b][0];
            float sif_b = (b == 0) ? (m0 * xv[9]) : 0.0f;
            float ts_b = sh_tau_s[b];
            for (int i = tid; i < Nnu; i += BLOCK_THREADS) {
                float xn = 1.0f - i * inv_n;
                float alb = fmaxf(0.002f, a0 + a1 * xn + a2 * xn * xn);
                float tg;
                if (b == 0) {
                    tg = fmaxf(0.0f, W.o2_base[i] + dps * W.o2_dps[i] + dtk * W.o2_dt[i] + fh2o * W.h2o_0[i]);
                } else if (b == 1) {
                    tg = fmaxf(0.0f, xco2 * W.c1_base[i] + cgrad * W.c1_grad[i] + dps * W.c1_dps[i] + dtk * W.c1_dt[i]
                                   + fh2o * W.h2o_1[i] + W.ch4_1[i]);
                } else {
                    tg = fmaxf(0.0f, xco2 * W.c2_base[i] + cgrad * W.c2_grad[i] + dps * W.c2_dps[i] + dtk * W.c2_dt[i]
                                   + fh2o * W.h2o_2[i]);
                }
                float R_tot, dR_dg, R_ua;
                float sif_i = (b == 0) ? (sif_b * expf(-fminf(tg / muv, 30.0f))) : 0.0f;
                eval_rad_hi(b, tg, alb, sif_i, sh_anch[b], ts_b, R_tot, dR_dg, R_ua);
                W.hi_buf[0][i] = W.sol_fac[b][i] * R_tot;
            }
            __syncthreads();

            // Convolve with exact measured 81-point ILS + Doppler shift (with zero-weight skip!)
            float shf = s_dopp_shift[b];
            int sh_i = (int)floorf(shf);
            float sh_f = shf - sh_i;
            float omf = 1.0f - sh_f;
            const int* sidx = ILS.start_idx[b] + S.fp * N_CHAN;
            const float* wt = ILS.weights[b] + S.fp * N_CHAN * K_ILS;
            const uint8_t* bad = ILS.bad[b] + S.fp * N_CHAN;
            const float* eof_fp = ILS.has_eof ? (ILS.eof[b] + S.fp * K_EOF * N_CHAN) : nullptr;
            float cont_b = fmaxf(1e10f, m0 * (is_ocean ? f_pol_glint[b] : 1.0f) * a0 * s_cont_sol[b]);
            int eo = 19 + K_EOF * b;
            for (int c = tid; c < N_CHAN; c += BLOCK_THREADS) {
                float sig = y_sig[b * N_CHAN + c];
                if (bad[c] || sig > 1e25f) continue;
                int ic = sidx[c] + sh_i;
                const float* wc = wt + c * K_ILS;
                float r_m = 0.0f;
                for (int k = 0; k < K_ILS; ++k) {
                    int idx0 = max(0, min(Nnu - 2, ic + c_ils_off[k]));
                    float v = omf * W.hi_buf[0][idx0] + sh_f * W.hi_buf[0][idx0 + 1];
                    r_m = fmaf(wc[k], v, r_m);
                }
                if (eof_fp) {
                    #pragma unroll
                    for (int ke = 0; ke < K_EOF; ++ke) {
                        r_m = fmaf(xv[eo + ke] * cont_b, eof_fp[ke * N_CHAN + c], r_m);
                    }
                }
                float res = (y_obs[b * N_CHAN + c] - r_m) / sig;
                loc_c = df64_kahan_ff(loc_c, res, res);
            }
            __syncthreads();
        }
        sh_red[tid] = df64_renorm(loc_c);
        __syncthreads();
        #pragma unroll 1
        for (int off = BLOCK_THREADS >> 1; off > 0; off >>= 1) {
            if (tid < off) sh_red[tid] = df64_add(sh_red[tid], sh_red[tid + off]);
            __syncthreads();
        }
        if (tid == 0) {
            df64 tot = sh_red[0];
            #pragma unroll 1
            for (int j = 0; j < NX; ++j) {
                float dx = xv[j] - x_prior[j];
                tot = df64_add(tot, df64_mul(df64_from_float(inv_sa2[j]), df64_mul(df64_from_float(dx), df64_from_float(dx))));
            }
            sh_red[0] = tot;
        }
        __syncthreads();
        return sh_red[0];
    };

    // Initial cost
    df64 c_init = eval_cost_block(s_x);
    if (tid == 0) s_cost = c_init;
    __syncthreads();

    // ------------------------------------------------------------------------
    // STEP 3: Levenberg-Marquardt Full-Physics 3-Band Optimal Estimation Loop
    // ------------------------------------------------------------------------
    int it_done = 0;
    constexpr float AER_EPS[4] = { 0.05f, 0.03f, 0.05f, 0.05f };

    for (int it = 0; it < max_iter; ++it) {
        if (s_done) break;
        it_done = it + 1;

        // 3a. Compute base LSI anchors + 4 aerosol/cirrus perturbed LSI anchors
        compute_anchors(s_x, sh_anch, sh_tau_s);
        for (int ap = 0; ap < 4; ++ap) {
            float xp[NX];
            for (int j = 0; j < NX; ++j) xp[j] = s_x[j];
            xp[5 + ap] += AER_EPS[ap];
            compute_anchors(xp, sh_anch_p[ap], sh_tau_s_p[ap]);
        }

        // Zero normal equations in df64
        for (int idx = tid; idx < NX * NX; idx += BLOCK_THREADS) W.H_mat[idx / NX][idx % NX] = df64_from_float(0.0f);
        if (tid < NX) s_g[tid] = df64_from_float(0.0f);
        __syncthreads();

        float xco2 = s_x[0], cgrad = s_x[1], dps = s_x[2], dtk = s_x[3], fh2o = expf(s_x[4]);
        for (int b = 0; b < 3; ++b) {
            int Nnu = B.n_nu[b];
            float a0 = s_x[10 + 3 * b], a1 = s_x[11 + 3 * b], a2 = s_x[12 + 3 * b];
            float inv_n = 2.0f / (float)(Nnu - 1);
            float m0 = S.stokes[b][0];
            float sif_b = (b == 0) ? (m0 * s_x[9]) : 0.0f;
            float ts_b = sh_tau_s[b];

            // Compute fine-grid radiance & all gas + aerosol derivatives
            for (int i = tid; i < Nnu; i += BLOCK_THREADS) {
                float xn = 1.0f - i * inv_n;
                float alb = fmaxf(0.002f, a0 + a1 * xn + a2 * xn * xn);
                float tg, dtg_dx0 = 0.0f, dtg_dx1 = 0.0f, dtg_dx2 = 0.0f, dtg_dx3 = 0.0f, dtg_dx4 = 0.0f;
                if (b == 0) {
                    tg = fmaxf(0.0f, W.o2_base[i] + dps * W.o2_dps[i] + dtk * W.o2_dt[i] + fh2o * W.h2o_0[i]);
                    dtg_dx2 = W.o2_dps[i]; dtg_dx3 = W.o2_dt[i]; dtg_dx4 = fh2o * W.h2o_0[i];
                } else if (b == 1) {
                    tg = fmaxf(0.0f, xco2 * W.c1_base[i] + cgrad * W.c1_grad[i] + dps * W.c1_dps[i] + dtk * W.c1_dt[i]
                                   + fh2o * W.h2o_1[i] + W.ch4_1[i]);
                    dtg_dx0 = W.c1_base[i]; dtg_dx1 = W.c1_grad[i]; dtg_dx2 = W.c1_dps[i];
                    dtg_dx3 = W.c1_dt[i];   dtg_dx4 = fh2o * W.h2o_1[i];
                } else {
                    tg = fmaxf(0.0f, xco2 * W.c2_base[i] + cgrad * W.c2_grad[i] + dps * W.c2_dps[i] + dtk * W.c2_dt[i]
                                   + fh2o * W.h2o_2[i]);
                    dtg_dx0 = W.c2_base[i]; dtg_dx1 = W.c2_grad[i]; dtg_dx2 = W.c2_dps[i];
                    dtg_dx3 = W.c2_dt[i];   dtg_dx4 = fh2o * W.h2o_2[i];
                }
                float sf = W.sol_fac[b][i];
                float sif_att = (b == 0) ? expf(-fminf(tg / muv, 30.0f)) : 0.0f;
                float sif_i = (b == 0) ? (sif_b * sif_att) : 0.0f;
                float R_tot, dR_dg, R_ua;
                eval_rad_hi(b, tg, alb, sif_i, sh_anch[b], ts_b, R_tot, dR_dg, R_ua);

                W.hi_buf[0][i] = sf * R_tot;
                W.hi_buf[1][i] = sf * R_ua;
                if (b != 0) {
                    W.hi_buf[2][i] = sf * dR_dg * dtg_dx0;
                    W.hi_buf[3][i] = sf * dR_dg * dtg_dx1;
                }
                W.hi_buf[4][i] = sf * dR_dg * dtg_dx2;
                W.hi_buf[5][i] = sf * dR_dg * dtg_dx3;
                W.hi_buf[6][i] = sf * dR_dg * dtg_dx4;

                #pragma unroll
                for (int ap = 0; ap < 4; ++ap) {
                    float Rp, dRp, Rup;
                    eval_rad_hi(b, tg, alb, sif_i, sh_anch_p[ap][b], sh_tau_s_p[ap][b], Rp, dRp, Rup);
                    W.hi_buf[7 + ap][i] = sf * (Rp - R_tot) * (1.0f / AER_EPS[ap]);
                }
                if (b == 0) W.hi_buf[11][i] = sf * m0 * sif_att;
            }
            __syncthreads();

            // Convolve all 1016 channels with exact measured 81-point ILS + zero-weight skip & band-active channels!
            float shf = s_dopp_shift[b];
            int sh_i = (int)floorf(shf);
            float sh_f = shf - sh_i;
            float omf = 1.0f - sh_f;
            const int* sidx = ILS.start_idx[b] + S.fp * N_CHAN;
            const float* wt = ILS.weights[b] + S.fp * N_CHAN * K_ILS;
            const uint8_t* bad = ILS.bad[b] + S.fp * N_CHAN;
            const float* eof_fp = ILS.has_eof ? (ILS.eof[b] + S.fp * K_EOF * N_CHAN) : nullptr;
            float cont_b = fmaxf(1e10f, m0 * (is_ocean ? f_pol_glint[b] : 1.0f) * a0 * s_cont_sol[b]);
            int eo = 19 + K_EOF * b;
            int ao = 10 + 3 * b;
            for (int c = tid; c < N_CHAN; c += BLOCK_THREADS) {
                float sig = y_sig[b * N_CHAN + c];
                if (bad[c] || sig > 1e25f) {
                    // Only need to zero active columns of this band + residual!
                    if (b == 0) {
                        for (int j = 2; j <= 9; ++j) W.j_ch[j][c] = 0.0f;
                    } else {
                        for (int j = 0; j <= 8; ++j) W.j_ch[j][c] = 0.0f;
                    }
                    W.j_ch[ao][c] = 0.0f; W.j_ch[ao + 1][c] = 0.0f; W.j_ch[ao + 2][c] = 0.0f;
                    if (eof_fp) {
                        for (int ke = 0; ke < K_EOF; ++ke) W.j_ch[eo + ke][c] = 0.0f;
                    }
                    W.j_ch[NX][c] = 0.0f;
                    continue;
                }
                int ic = sidx[c] + sh_i;
                const float* wc = wt + c * K_ILS;
                float acc[12] = {0};
                if (b == 0) {
                    for (int k = 0; k < K_ILS; ++k) {
                        float wk = wc[k];
                        int idx0 = max(0, min(Nnu - 2, ic + c_ils_off[k]));
                        acc[0]  = fmaf(wk, omf * W.hi_buf[0][idx0]  + sh_f * W.hi_buf[0][idx0 + 1],  acc[0]);
                        acc[1]  = fmaf(wk, omf * W.hi_buf[1][idx0]  + sh_f * W.hi_buf[1][idx0 + 1],  acc[1]);
                        acc[4]  = fmaf(wk, omf * W.hi_buf[4][idx0]  + sh_f * W.hi_buf[4][idx0 + 1],  acc[4]);
                        acc[5]  = fmaf(wk, omf * W.hi_buf[5][idx0]  + sh_f * W.hi_buf[5][idx0 + 1],  acc[5]);
                        acc[6]  = fmaf(wk, omf * W.hi_buf[6][idx0]  + sh_f * W.hi_buf[6][idx0 + 1],  acc[6]);
                        acc[7]  = fmaf(wk, omf * W.hi_buf[7][idx0]  + sh_f * W.hi_buf[7][idx0 + 1],  acc[7]);
                        acc[8]  = fmaf(wk, omf * W.hi_buf[8][idx0]  + sh_f * W.hi_buf[8][idx0 + 1],  acc[8]);
                        acc[9]  = fmaf(wk, omf * W.hi_buf[9][idx0]  + sh_f * W.hi_buf[9][idx0 + 1],  acc[9]);
                        acc[10] = fmaf(wk, omf * W.hi_buf[10][idx0] + sh_f * W.hi_buf[10][idx0 + 1], acc[10]);
                        acc[11] = fmaf(wk, omf * W.hi_buf[11][idx0] + sh_f * W.hi_buf[11][idx0 + 1], acc[11]);
                    }
                } else {
                    for (int k = 0; k < K_ILS; ++k) {
                        float wk = wc[k];
                        int idx0 = max(0, min(Nnu - 2, ic + c_ils_off[k]));
                        #pragma unroll
                        for (int m = 0; m < 11; ++m) {
                            float v = omf * W.hi_buf[m][idx0] + sh_f * W.hi_buf[m][idx0 + 1];
                            acc[m] = fmaf(wk, v, acc[m]);
                        }
                    }
                }
                float r_m = acc[0];
                if (eof_fp) {
                    #pragma unroll
                    for (int ke = 0; ke < K_EOF; ++ke) {
                        r_m = fmaf(s_x[eo + ke] * cont_b, eof_fp[ke * N_CHAN + c], r_m);
                    }
                }
                float inv_s = 1.0f / sig;
                float xn_c = 1.0f - (float)ic * inv_n;
                if (b != 0) {
                    W.j_ch[0][c] = acc[2] * inv_s;
                    W.j_ch[1][c] = acc[3] * inv_s;
                }
                W.j_ch[2][c] = acc[4] * inv_s;
                W.j_ch[3][c] = acc[5] * inv_s;
                W.j_ch[4][c] = acc[6] * inv_s;
                W.j_ch[5][c] = acc[7] * inv_s;
                W.j_ch[6][c] = acc[8] * inv_s;
                W.j_ch[7][c] = acc[9] * inv_s;
                W.j_ch[8][c] = acc[10] * inv_s;
                if (b == 0) W.j_ch[9][c] = acc[11] * inv_s;
                float su = acc[1] * inv_s;
                W.j_ch[ao][c]     = su;
                W.j_ch[ao + 1][c] = su * xn_c;
                W.j_ch[ao + 2][c] = su * xn_c * xn_c;
                if (eof_fp) {
                    float cf = cont_b * inv_s;
                    #pragma unroll
                    for (int ke = 0; ke < K_EOF; ++ke) {
                        W.j_ch[eo + ke][c] = cf * eof_fp[ke * N_CHAN + c];
                    }
                }
                W.j_ch[NX][c] = (y_obs[b * N_CHAN + c] - r_m) * inv_s;
            }
            __syncthreads();

            // Active-column zero-atomic df64 accumulation into s_H & s_g (3.53x fewer pairs than dense 28x28, FP64_OPS = 0!)
            int act[16];
            int n_act = 0;
            if (b == 0) {
                for (int j = 2; j <= 9; ++j) act[n_act++] = j;
            } else {
                for (int j = 0; j <= 8; ++j) act[n_act++] = j;
            }
            act[n_act++] = ao; act[n_act++] = ao + 1; act[n_act++] = ao + 2;
            if (eof_fp) {
                for (int ke = 0; ke < K_EOF; ++ke) act[n_act++] = eo + ke;
            }
            int n_pairs = n_act * (n_act + 1) / 2;
            for (int pair = tid; pair < n_pairs; pair += BLOCK_THREADS) {
                int ir = 0, rem = pair;
                while (rem >= n_act - ir) { rem -= (n_act - ir); ++ir; }
                int ic_a = ir + rem;
                int r = act[ir], col = act[ic_a];
                df64 s = df64_from_float(0.0f);
                const float* jr = W.j_ch[r];
                const float* jc = W.j_ch[col];
                for (int k = 0; k < N_CHAN; ++k) s = df64_kahan_ff(s, jr[k], jc[k]);
                s = df64_renorm(s);
                W.H_mat[r][col] = df64_add(W.H_mat[r][col], s);
                if (r != col) W.H_mat[col][r] = df64_add(W.H_mat[col][r], s);
            }
            if (tid < n_act) {
                int r = act[tid];
                df64 s = df64_from_float(0.0f);
                const float* jr = W.j_ch[r];
                const float* rr = W.j_ch[NX];
                for (int k = 0; k < N_CHAN; ++k) s = df64_kahan_ff(s, jr[k], rr[k]);
                s_g[r] = df64_add(s_g[r], df64_renorm(s));
            }
            __syncthreads();
        }

        // Add prior gradient in parallel across tid < NX & try up to 3 LM damping retries
        if (tid < NX) {
            float dxp = s_x[tid] - x_prior[tid];
            s_g[tid] = df64_sub(s_g[tid], df64_mul(df64_from_float(inv_sa2[tid]), df64_from_float(dxp)));
        }
        __syncthreads();

        for (int tri = 0; tri < 3; ++tri) {
            // Assemble damped normal matrix s_A in parallel across block
            df64 d_lam = df64_from_float(s_lam);
            for (int idx = tid; idx < NX * NX; idx += BLOCK_THREADS) {
                int i = idx / NX, j = idx % NX;
                df64 v = W.H_mat[i][j];
                if (i == j) {
                    v = df64_add(v, df64_from_float(inv_sa2[i]));
                    df64 dscale = (v.hi > 1.0f) ? v : df64_from_float(1.0f);
                    v = df64_add(v, df64_add(df64_mul(d_lam, dscale), df64_from_float(1e-6f)));
                }
                s_A[i][j] = v;
            }
            __syncthreads();

            bool chol_ok = solve_chol_nx_block(s_A, s_g, s_dx, s_chol_ok, tid);
            if (tid == 0) {
                if (chol_ok) {
                    float max_step = 0.0f;
                    for (int j = 0; j < NX; ++j) {
                        float slim = (j == 2) ? 10.0f : ((j == 3) ? 4.0f : ((j >= 5 && j <= 8) ? 1.0f : ((j >= 19) ? 4.0f : (is_ocean && j >= 10 && j < 19 ? 1.5f : 0.15f))));
                        float d = fmaxf(-slim, fminf(slim, df64_to_float(s_dx[j])));
                        s_xt[j] = s_x[j] + d;
                        max_step = fmaxf(max_step, fabsf(d));
                    }
                    clamp_co2_state(s_xt, is_ocean);
                    if (max_step < 2e-4f) s_done = 1;
                } else {
                    for (int j = 0; j < NX; ++j) s_xt[j] = s_x[j];
                    s_lam = fminf(1e5f, s_lam * 10.0f);
                }
            }
            __syncthreads();

            df64 c_try = eval_cost_block(s_xt);
            __shared__ int s_acc;
            if (tid == 0) {
                df64 c_diff = df64_sub(s_cost, c_try);
                if (c_diff.hi > 0.0f) {
                    float rel = df64_to_float(c_diff) / fmaxf(s_cost.hi, 1.0f);
                    s_cost = c_try;
                    for (int j = 0; j < NX; ++j) s_x[j] = s_xt[j];
                    s_lam = fmaxf(1e-4f, s_lam * 0.35f);
                    if (rel < 5e-4f) s_done = 1;
                    s_acc = 1;
                } else {
                    s_lam = fminf(1e5f, s_lam * 5.0f);
                    s_acc = 0;
                }
            }
            __syncthreads();
            if (s_acc) break;
        }
    }

    // ------------------------------------------------------------------------
    // STEP 4: Final 3-band spectral RMS evaluation & pack output!
    // ------------------------------------------------------------------------
    compute_anchors(s_x, sh_anch, sh_tau_s);
    __shared__ float s_rms_pct[3];
    float xco2 = s_x[0], cgrad = s_x[1], dps = s_x[2], dtk = s_x[3], fh2o = expf(s_x[4]);
    for (int b = 0; b < 3; ++b) {
        int Nnu = B.n_nu[b];
        float a0 = s_x[10 + 3 * b], a1 = s_x[11 + 3 * b], a2 = s_x[12 + 3 * b];
        float inv_n = 2.0f / (float)(Nnu - 1);
        float m0 = S.stokes[b][0];
        float sif_b = (b == 0) ? (m0 * s_x[9]) : 0.0f;
        float ts_b = sh_tau_s[b];
        for (int i = tid; i < Nnu; i += BLOCK_THREADS) {
            float xn = 1.0f - i * inv_n;
            float alb = fmaxf(0.002f, a0 + a1 * xn + a2 * xn * xn);
            float tg;
            if (b == 0) tg = fmaxf(0.0f, W.o2_base[i] + dps * W.o2_dps[i] + dtk * W.o2_dt[i] + fh2o * W.h2o_0[i]);
            else if (b == 1) tg = fmaxf(0.0f, xco2 * W.c1_base[i] + cgrad * W.c1_grad[i] + dps * W.c1_dps[i] + dtk * W.c1_dt[i] + fh2o * W.h2o_1[i] + W.ch4_1[i]);
            else tg = fmaxf(0.0f, xco2 * W.c2_base[i] + cgrad * W.c2_grad[i] + dps * W.c2_dps[i] + dtk * W.c2_dt[i] + fh2o * W.h2o_2[i]);
            float sif_i = (b == 0) ? (sif_b * expf(-fminf(tg / muv, 30.0f))) : 0.0f;
            float R_tot, dR_dg, R_ua;
            eval_rad_hi(b, tg, alb, sif_i, sh_anch[b], ts_b, R_tot, dR_dg, R_ua);
            W.hi_buf[0][i] = W.sol_fac[b][i] * R_tot;
        }
        __syncthreads();
        float shf = s_dopp_shift[b];
        int sh_i = (int)floorf(shf);
        float sh_f = shf - sh_i;
        float omf = 1.0f - sh_f;
        const int* sidx = ILS.start_idx[b] + S.fp * N_CHAN;
        const float* wt = ILS.weights[b] + S.fp * N_CHAN * K_ILS;
        const uint8_t* bad = ILS.bad[b] + S.fp * N_CHAN;
        const float* eof_fp = ILS.has_eof ? (ILS.eof[b] + S.fp * K_EOF * N_CHAN) : nullptr;
        float cont_b = fmaxf(1e10f, m0 * (is_ocean ? f_pol_glint[b] : 1.0f) * a0 * s_cont_sol[b]);
        float inv_cont = 1.0f / cont_b;
        int eo = 19 + K_EOF * b;
        float* rdump = res_dump_all ? (res_dump_all + ((size_t)sid * 3 + b) * N_CHAN) : nullptr;
        df64 s_e2 = df64_from_float(0.0f);
        int n_ok = 0;
        for (int c = tid; c < N_CHAN; c += BLOCK_THREADS) {
            float sig = y_sig[b * N_CHAN + c];
            if (bad[c] || sig > 1e25f) {
                if (rdump) rdump[c] = 0.0f;
                continue;
            }
            int ic = sidx[c] + sh_i;
            const float* wc = wt + c * K_ILS;
            float rm = 0.0f;
            for (int k = 0; k < K_ILS; ++k) {
                int idx0 = max(0, min(Nnu - 2, ic + c_ils_off[k]));
                rm = fmaf(wc[k], omf * W.hi_buf[0][idx0] + sh_f * W.hi_buf[0][idx0 + 1], rm);
            }
            if (eof_fp) {
                #pragma unroll
                for (int ke = 0; ke < K_EOF; ++ke) rm = fmaf(s_x[eo + ke] * cont_b, eof_fp[ke * N_CHAN + c], rm);
            }
            float df_n = (y_obs[b * N_CHAN + c] - rm) * inv_cont;
            if (rdump) rdump[c] = df_n;
            s_e2 = df64_kahan_ff(s_e2, df_n, df_n);
            n_ok++;
        }
        sh_red[tid] = df64_renorm(s_e2);
        __shared__ int sh_cnt[BLOCK_THREADS];
        sh_cnt[tid] = n_ok;
        __syncthreads();
        #pragma unroll 1
        for (int off = BLOCK_THREADS >> 1; off > 0; off >>= 1) {
            if (tid < off) { sh_red[tid] = df64_add(sh_red[tid], sh_red[tid + off]); sh_cnt[tid] += sh_cnt[tid + off]; }
            __syncthreads();
        }
        if (tid == 0) {
            s_rms_pct[b] = (sh_cnt[0] > 0) ? (100.0f * sqrtf(fmaxf(0.0f, sh_red[0].hi / (float)sh_cnt[0]))) : 99.9f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        DevSoundingOut& o = sout_arr[sid];
        o.xco2_raw   = 400.0f * s_x[0];
        o.co2_grad   = 400.0f * s_x[1];
        o.psurf_hpa  = ps_met + s_x[2];
        o.d_temp_k   = s_x[3];
        o.h2o_scale  = expf(s_x[4]);
        o.aod_dust   = expf(s_x[5]);
        o.p_dust     = s_x[6];
        o.aod_sulf   = expf(s_x[7]);
        o.aod_ice    = expf(s_x[8]);
        o.aod_tot    = o.aod_dust + o.aod_sulf + o.aod_ice;
        o.sif_rel    = s_x[9] / fmaxf(s_x[10], 0.02f);
        o.alb_o2     = s_x[10];
        o.alb_wc     = s_x[13];
        o.alb_sc     = s_x[16];
        o.rms_o2_pct = s_rms_pct[0];
        o.rms_wc_pct = s_rms_pct[1];
        o.rms_sc_pct = s_rms_pct[2];
        o.n_iter     = it_done;
        o.converged  = s_done;
    }
}

// ============================================================================
// Host Upload Helpers & Main CLI Driver
// ============================================================================
DevPhysicsBundle upload_physics_bundle(const HostPhysicsBundle& H) {
    DevPhysicsBundle D{};
    D.use_absco = H.use_absco;
    for (int b = 0; b < 3; ++b) {
        D.n_nu[b] = H.n_nu[b];
        D.nu0[b] = (float)H.nu0[b];
        D.dnu[b] = (float)H.dnu[b];
        D.wl_c[b] = (float)H.wl_c[b];
        D.tau_ray_1atm[b] = (float)H.tau_ray_1atm[b];
        D.nu0_over_dnu[b] = (float)(H.nu0[b] / H.dnu[b]);
    }
    auto up = [](const std::vector<float>& v) {
        float* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(float), cudaMemcpyHostToDevice));
        return p;
    };
    D.p_grid = up(H.p_grid); D.t_ref = up(H.t_ref); D.dt_off = up(H.dt_off);
    for (int b = 0; b < 3; ++b) D.solar[b] = up(H.solar[b]);
    D.cia_o2 = up(H.cia_o2);
    D.sig_o2_0 = up(H.sig_o2_0); D.sig_h2o_0 = up(H.sig_h2o_0);
    D.sig_co2_1 = up(H.sig_co2_1); D.sig_h2o_1 = up(H.sig_h2o_1); D.sig_ch4_1 = up(H.sig_ch4_1);
    D.sig_co2_2 = up(H.sig_co2_2); D.sig_h2o_2 = up(H.sig_h2o_2);
    D.ext_m = up(H.ext_m); D.ssa_m = up(H.ssa_m); D.chi_m = up(H.chi_m);
    return D;
}

void free_physics_bundle(DevPhysicsBundle& D) {
    cudaFree(D.p_grid); cudaFree(D.t_ref); cudaFree(D.dt_off);
    for (int b = 0; b < 3; ++b) cudaFree(D.solar[b]);
    cudaFree(D.cia_o2);
    cudaFree(D.sig_o2_0); cudaFree(D.sig_h2o_0);
    cudaFree(D.sig_co2_1); cudaFree(D.sig_h2o_1); cudaFree(D.sig_ch4_1);
    cudaFree(D.sig_co2_2); cudaFree(D.sig_h2o_2);
    cudaFree(D.ext_m); cudaFree(D.ssa_m); cudaFree(D.chi_m);
}

DevILS upload_ils(const HostILS& H) {
    DevILS D{};
    D.has_eof = H.has_eof;
    for (int fp = 0; fp < 8; ++fp) {
        D.sif_c0[fp] = H.sif_c0[fp];
        D.sif_c1[fp] = H.sif_c1[fp];
    }
    for (int b = 0; b < 3; ++b) {
        CUDA_CHECK(cudaMalloc(&D.start_idx[b], H.start_idx[b].size() * sizeof(int)));
        CUDA_CHECK(cudaMemcpy(D.start_idx[b], H.start_idx[b].data(), H.start_idx[b].size() * sizeof(int), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&D.weights[b], H.weights[b].size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpy(D.weights[b], H.weights[b].data(), H.weights[b].size() * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&D.bad[b], H.bad[b].size() * sizeof(uint8_t)));
        CUDA_CHECK(cudaMemcpy(D.bad[b], H.bad[b].data(), H.bad[b].size() * sizeof(uint8_t), cudaMemcpyHostToDevice));
        if (H.has_eof && !H.eof[b].empty()) {
            CUDA_CHECK(cudaMalloc(&D.eof[b], H.eof[b].size() * sizeof(float)));
            CUDA_CHECK(cudaMemcpy(D.eof[b], H.eof[b].data(), H.eof[b].size() * sizeof(float), cudaMemcpyHostToDevice));
        } else {
            D.eof[b] = nullptr;
        }
    }
    return D;
}

void free_ils(DevILS& D) {
    for (int b = 0; b < 3; ++b) {
        cudaFree(D.start_idx[b]); cudaFree(D.weights[b]); cudaFree(D.bad[b]);
        if (D.eof[b]) cudaFree(D.eof[b]);
    }
}

int main(int argc, char** argv) {
    std::string l1b_path, met_path, lite_path, eof_path, dump_res_path;
    std::string bundle_path = "cache/co2_physics_bundle.bin";
    std::string out_path = "out/co2_gpu.co2out";
    int stride = 1, max_iter = 12, batch_sz = 256;
    bool qf0_only = true, standalone_l1b = false;
    double lat_min = -90.0, lat_max = 90.0, lon_min = -180.0, lon_max = 180.0;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() { return (i + 1 < argc) ? std::string(argv[++i]) : std::string(); };
        if (a == "--l1b") l1b_path = next();
        else if (a == "--met") met_path = next();
        else if (a == "--lite") lite_path = next();
        else if (a == "--bundle") bundle_path = next();
        else if (a == "--eof") eof_path = next();
        else if (a == "--dump-res") dump_res_path = next();
        else if (a == "--out") out_path = next();
        else if (a == "--stride") stride = atoi(next().c_str());
        else if (a == "--max-iter") max_iter = atoi(next().c_str());
        else if (a == "--batch") batch_sz = atoi(next().c_str());
        else if (a == "--all-qf") qf0_only = false;
        else if (a == "--standalone-l1b") standalone_l1b = true;
        else if (a == "--bbox") {
            sscanf(next().c_str(), "%lf,%lf,%lf,%lf", &lat_min, &lat_max, &lon_min, &lon_max);
        }
    }
    if (l1b_path.empty() || met_path.empty()) {
        fprintf(stderr, "Usage: co2-swath-gpu --l1b L1BSc.h5 --met L2Met.h5 [--lite LtCO2.nc4] [--eof eof.bin] [--standalone-l1b] [--bbox lat0,lat1,lon0,lon1] [--stride 1] [--out out.co2out]\n");
        return 1;
    }

    auto t_wall0 = std::chrono::steady_clock::now();
    HostPhysicsBundle HB;
    if (!load_physics_bundle(bundle_path, HB)) return 1;

    HostGranule G;
    auto t_io0 = std::chrono::steady_clock::now();
    if (!load_oco_granule(l1b_path, met_path, lite_path, HB, stride, qf0_only, standalone_l1b,
                          lat_min, lat_max, lon_min, lon_max, G)) return 1;
    if (!load_eof_basis(eof_path, G.ils)) return 1;
    double io_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_io0).count();
    printf("[IO] Loaded %d soundings (3 x 1016 ch) in %.2f s\n", G.N, io_s);
    if (G.N == 0) return 0;

    DevPhysicsBundle dB = upload_physics_bundle(HB);
    DevILS dILS = upload_ils(G.ils);

    int Bmax = std::min(batch_sz, G.N);
    DevSoundingIn*  d_sin  = nullptr;
    float*          d_robs = nullptr;
    float*          d_rsig = nullptr;
    SoundingWork*   d_work = nullptr;
    DevSoundingOut* d_sout = nullptr;
    float*          d_rdump = nullptr;
    CUDA_CHECK(cudaMalloc(&d_sin,  (size_t)Bmax * sizeof(DevSoundingIn)));
    CUDA_CHECK(cudaMalloc(&d_robs, (size_t)Bmax * 3 * N_CHAN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_rsig, (size_t)Bmax * 3 * N_CHAN * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_work, (size_t)Bmax * sizeof(SoundingWork)));
    CUDA_CHECK(cudaMalloc(&d_sout, (size_t)Bmax * sizeof(DevSoundingOut)));
    std::vector<float> h_rdump;
    FILE* f_res = nullptr;
    if (!dump_res_path.empty()) {
        CUDA_CHECK(cudaMalloc(&d_rdump, (size_t)Bmax * 3 * N_CHAN * sizeof(float)));
        h_rdump.resize((size_t)Bmax * 3 * N_CHAN);
        f_res = fopen(dump_res_path.c_str(), "wb");
        if (f_res) {
            uint32_t rh[4] = { 0x434F3252u, (uint32_t)G.N, 3u, (uint32_t)N_CHAN };
            fwrite(rh, 4, 4, f_res);
            // Save exact per-footprint wavelengths [3 * 8 * 1016] doubles for wavelength-space SVD!
            fwrite(G.ils.wl_chan, sizeof(double), 3 * 8 * N_CHAN, f_res);
            fwrite(G.fp_idx.data(), sizeof(int32_t), G.N, f_res);
        }
    }

    std::vector<DevSoundingOut> h_sout(Bmax);
    std::vector<Co2SoundingResult> results(G.N);

    cudaEvent_t ev0, ev1;
    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    float gpu_ms_tot = 0.0f;

    for (int p0 = 0; p0 < G.N; p0 += Bmax) {
        int nb = std::min(Bmax, G.N - p0);
        CUDA_CHECK(cudaMemcpy(d_sin, G.sin.data() + p0, (size_t)nb * sizeof(DevSoundingIn), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_robs, G.rad_obs.data() + (size_t)p0 * 3 * N_CHAN, (size_t)nb * 3 * N_CHAN * sizeof(float), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(d_rsig, G.rad_sig.data() + (size_t)p0 * 3 * N_CHAN, (size_t)nb * 3 * N_CHAN * sizeof(float), cudaMemcpyHostToDevice));

        CUDA_CHECK(cudaEventRecord(ev0));
        co2_retrieve_kernel<<<nb, BLOCK_THREADS>>>(dB, dILS, d_sin, d_robs, d_rsig, d_work, d_sout, d_rdump, nb, max_iter);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaEventSynchronize(ev1));
        float bms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&bms, ev0, ev1));
        gpu_ms_tot += bms;

        if (f_res && d_rdump) {
            CUDA_CHECK(cudaMemcpy(h_rdump.data(), d_rdump, (size_t)nb * 3 * N_CHAN * sizeof(float), cudaMemcpyDeviceToHost));
            fwrite(h_rdump.data(), sizeof(float), (size_t)nb * 3 * N_CHAN, f_res);
        }

        CUDA_CHECK(cudaMemcpy(h_sout.data(), d_sout, (size_t)nb * sizeof(DevSoundingOut), cudaMemcpyDeviceToHost));
        for (int i = 0; i < nb; ++i) {
            int p = p0 + i;
            Co2SoundingResult& r = results[p];
            const DevSoundingOut& o = h_sout[i];
            r.sounding_id = G.sounding_id[p];
            r.frame = G.frame_idx[p]; r.fp = G.fp_idx[p];
            r.n_iter = o.n_iter; r.converged = o.converged;
            r.lat = G.lat[p]; r.lon = G.lon[p]; r.alt_m = G.alt_m[p];
            r.sza = G.sin[p].sza; r.vza = G.sin[p].vza; r.saa = G.sin[p].saa; r.vaa = G.sin[p].vaa;
            r.xco2_raw = o.xco2_raw; r.co2_grad = o.co2_grad;
            r.psurf_hpa = o.psurf_hpa; r.psurf_prior = G.sin[p].ps_met_hpa;
            r.d_temp_k = o.d_temp_k; r.h2o_scale = o.h2o_scale;
            r.aod_dust = o.aod_dust; r.p_dust = o.p_dust; r.aod_sulf = o.aod_sulf;
            r.aod_ice = o.aod_ice; r.aod_tot = o.aod_tot; r.sif_rel = o.sif_rel;
            r.alb_o2 = o.alb_o2; r.alb_wc = o.alb_wc; r.alb_sc = o.alb_sc;
            r.rms_o2_pct = o.rms_o2_pct; r.rms_wc_pct = o.rms_wc_pct; r.rms_sc_pct = o.rms_sc_pct;
            const LiteRef& lr = G.lite[p];
            r.l2_xco2 = lr.xco2; r.l2_xco2_raw = lr.xco2_raw; r.l2_xco2_apriori = lr.xco2_apriori;
            r.l2_psurf = lr.psurf; r.l2_aod_tot = lr.aod_tot; r.l2_fs_rel = lr.fs_rel;
            r.l2_alb_o2 = lr.alb_o2; r.l2_alb_wc = lr.alb_wc; r.l2_alb_sc = lr.alb_sc;
            r.l2_qf = lr.qf; r.l2_op_mode = lr.op_mode;
        }
        printf("\r  [GPU] %d / %d soundings (%.1f%%)", p0 + nb, G.N, 100.0 * (p0 + nb) / G.N);
        fflush(stdout);
    }
    printf("\n");

    double gpu_s = gpu_ms_tot * 1e-3;
    double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_wall0).count();
    double tput = (gpu_s > 0.0) ? (G.N / gpu_s) : 0.0;
    printf("[DONE] %d soundings | GPU = %.2f s (%.2f ms/sounding, %.1f soundings/s) | Wall = %.2f s\n",
           G.N, gpu_s, 1e3 / std::max(tput, 1e-6), tput, wall_s);

    // Inline validation summary vs NASA L2Lite
    if (G.has_lite) {
        std::vector<double> d_raw, d_bc, d_ps;
        double rms0 = 0, rms1 = 0, rms2 = 0, sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0;
        int nc = 0;
        for (const auto& r : results) {
            if (!std::isfinite(r.l2_xco2) || !std::isfinite(r.xco2_raw)) continue;
            if (r.rms_wc_pct > 2.5f) continue;
            d_raw.push_back(r.xco2_raw - r.l2_xco2_raw);
            d_bc.push_back(r.xco2_raw - r.l2_xco2);
            if (std::isfinite(r.l2_psurf)) d_ps.push_back(r.psurf_hpa - r.l2_psurf);
            rms0 += r.rms_o2_pct; rms1 += r.rms_wc_pct; rms2 += r.rms_sc_pct;
            sx += r.xco2_raw; sy += r.l2_xco2; sxx += r.xco2_raw * r.xco2_raw;
            syy += r.l2_xco2 * r.l2_xco2; sxy += r.xco2_raw * r.l2_xco2;
            nc++;
        }
        auto stats = [](const std::vector<double>& v, double& mean, double& sd) {
            mean = 0; sd = 0;
            if (v.empty()) return;
            for (double a : v) mean += a;
            mean /= v.size();
            for (double a : v) sd += (a - mean) * (a - mean);
            sd = sqrt(sd / v.size());
        };
        double mr, sdr, mb, sdb, mp, sdp;
        stats(d_raw, mr, sdr); stats(d_bc, mb, sdb); stats(d_ps, mp, sdp);
        double rr = (nc > 2) ? (nc * sxy - sx * sy) / sqrt(std::max(1e-18, (nc * sxx - sx * sx) * (nc * syy - sy * sy))) : 0.0;
        printf("[VAL vs NASA L2Lite] N=%d | vs xco2_raw: bias=%+.2f SD=%.2f ppm | vs xco2_bc: r=%.4f bias=%+.2f SD=%.2f ppm | dPsurf=%+.2f±%.2f hPa | RMS=[%.2f%%, %.2f%%, %.2f%%]\n",
               nc, mr, sdr, rr, mb, sdb, mp, sdp,
               rms0 / std::max(1, nc), rms1 / std::max(1, nc), rms2 / std::max(1, nc));
    }

    Co2OutHeader hdr{};
    hdr.magic = CO2OUT_MAGIC; hdr.version = 1;
    hdr.N_total = (uint32_t)G.N; hdr.has_lite = G.has_lite ? 1u : 0u;
    hdr.elapsed_gpu_s = (float)gpu_s; hdr.elapsed_wall_s = (float)wall_s; hdr.throughput_s_s = (float)tput;
    write_co2out(out_path, hdr, results);

    if (f_res) { fclose(f_res); printf("[RES] Wrote spectral residuals to %s\n", dump_res_path.c_str()); }
    if (d_rdump) cudaFree(d_rdump);
    cudaFree(d_sin); cudaFree(d_robs); cudaFree(d_rsig); cudaFree(d_work); cudaFree(d_sout);
    free_ils(dILS); free_physics_bundle(dB);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1);
    return 0;
}
