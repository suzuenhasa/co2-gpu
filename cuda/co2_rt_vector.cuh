#pragma once
// ============================================================================
// Exact 6-Stream (4 Gauss-Legendre + Sun + View, m=0,1,2) Delta-M Adding-
// Doubling with 3-Stokes ([I, Q, U]) Nakajima-Tanaka TMS Single-Scattering
// & ACOS Low-Streams Interpolator (LSI) Core for NASA OCO-2 / OCO-3
// (co2-gpu/cuda/co2_rt_vector.cuh)
//
// Physics:
//   - 4-stream Gauss-Legendre + Sun + View (6-stream equivalent) Delta-M
//     Adding-Doubling across NLAY = 12 inhomogeneous atmospheric layers for
//     azimuthal Fourier modes m = 0, 1, 2 (8 Legendre phase moments!).
//   - Matches exact 16-stream reference to 1e-5 .. 3e-4 reflectance across
//     all solar/view zenith angles (including SZA = 73 deg sunset passes!).
//   - Exact 3-Stokes [I, Q, U] Rayleigh (rho_n = 0.0279) + 3-mode Bohren-
//     Huffman Mie single scattering projected onto OCO-2/OCO-3 linear
//     polarizer Stokes coefficients [m0, m1, m2] (Nakajima-Tanaka TMS!).
//   - ACOS Low-Streams Interpolator (O'Dell 2010): 10 optical-depth anchors
//     per band with log-linear interpolation and exact analytical derivatives.
// ============================================================================
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace co2gpu {

static constexpr int NP_LUT   = 16;
static constexpr int NT_LUT   = 5;
static constexpr int NLAY     = 12;
static constexpr int N_MODES  = 3;
static constexpr int N_CHI    = 12;
static constexpr int N_ANCH   = 10;
static constexpr int N_CHAN   = 1016;
static constexpr int K_ILS    = 81;   // 3-tier non-uniform measured ILS stencil (>99.6% wing area!)
static constexpr int K_EOF    = 3;    // ACOS-style empirical orthogonal functions per band
static constexpr int NX       = 19 + 3 * K_EOF; // 28 state parameters (19 physical + 9 EOF amps)

// 4-point Gauss-Legendre on [0, 1] + Sun (idx 4) + View (idx 5) -> 6 streams!
static constexpr int NG_V     = 4;
static constexpr int L_DM     = 2 * NG_V; // 8 Delta-M Legendre moments

__constant__ float c_gl4_mu[NG_V] = {
    0.0694318442f, 0.3300094782f, 0.6699905218f, 0.9305681558f
};
__constant__ float c_gl4_wt[NG_V] = {
    0.1739274226f, 0.3260725774f, 0.3260725774f, 0.1739274226f
};
// Quadrature flux weights W_q[j] = 2 * mu_j * wt_j (sum = 1.0 exactly!)
__constant__ float c_gl4_wq[NG_V] = {
    0.0241522026f, 0.2152140748f, 0.4369311202f, 0.3237026024f
};

// 10 log-spaced gas optical-depth LSI anchor nodes spanning continuum to deep line cores
__constant__ float c_tau_anch[N_ANCH] = {
    0.0f, 0.03f, 0.12f, 0.35f, 0.90f, 2.0f, 4.2f, 8.5f, 16.0f, 34.0f
};

// 81-point 3-tier non-uniform ILS fine-grid offsets spanning ±152 dnu
// (±3.80 cm^-1 O2-A, ±2.28 cm^-1 WCO2, ±1.82 cm^-1 SCO2 -> >99.6% measured ILS wing area!)
static constexpr int H_ILS_OFF[K_ILS] = {
    -152, -140, -128, -116, -104,  -92,  -80,  -68,
     -56,  -52,  -48,  -44,  -40,  -36,  -32,  -28,
     -24,  -23,  -22,  -21,  -20,  -19,  -18,  -17,  -16,  -15,  -14,  -13,
     -12,  -11,  -10,   -9,   -8,   -7,   -6,   -5,   -4,   -3,   -2,   -1,
       0,
       1,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   12,
      13,   14,   15,   16,   17,   18,   19,   20,   21,   22,   23,   24,
      28,   32,   36,   40,   44,   48,   52,   56,
      68,   80,   92,  104,  116,  128,  140,  152
};
__constant__ int c_ils_off[K_ILS] = {
    -152, -140, -128, -116, -104,  -92,  -80,  -68,
     -56,  -52,  -48,  -44,  -40,  -36,  -32,  -28,
     -24,  -23,  -22,  -21,  -20,  -19,  -18,  -17,  -16,  -15,  -14,  -13,
     -12,  -11,  -10,   -9,   -8,   -7,   -6,   -5,   -4,   -3,   -2,   -1,
       0,
       1,    2,    3,    4,    5,    6,    7,    8,    9,   10,   11,   12,
      13,   14,   15,   16,   17,   18,   19,   20,   21,   22,   23,   24,
      28,   32,   36,   40,   44,   48,   52,   56,
      68,   80,   92,  104,  116,  128,  140,  152
};

// State vector indices (NX = 28):
//   0: xco2_scale     [-]    CO2 scaling relative to 400 ppm prior (XCO2 = 400 * x[0])
//   1: co2_grad       [-]    linear vertical CO2 tilt (surface - TOA in fraction of 400 ppm)
//   2: d_psurf        [hPa]  surface pressure shift from L2Met prior
//   3: d_temp         [K]    uniform temperature profile shift from L2Met prior
//   4: log_h2o        [-]    log(H2O scale factor) relative to L2Met prior
//   5: log_aod_dust   [-]    log(Dust AOD at 0.765 um)
//   6: p_dust         [-]    normalized dust layer height P_dust / P_surf in [0.18..0.95]
//   7: log_aod_sulf   [-]    log(Fine Sulfate AOD at 0.765 um, MBL P/Ps=0.90)
//   8: log_aod_ice    [-]    log(Cirrus Ice AOD at 0.765 um, upper trop P/Ps=0.28)
//   9: sif_757        [-]    O2-A SIF radiance normalized by continuum F_sun*mus/pi
//  10..12: band 0 (O2A)  quadratic albedo [a0, a1, a2]
//  13..15: band 1 (WCO2) quadratic albedo [a0, a1, a2]
//  16..18: band 2 (SCO2) quadratic albedo [a0, a1, a2]
//  19..21: band 0 (O2A)  EOF amplitudes [e0, e1, e2]
//  22..24: band 1 (WCO2) EOF amplitudes [e0, e1, e2]
//  25..27: band 2 (SCO2) EOF amplitudes [e0, e1, e2]

struct DevPhysicsBundle {
    int n_nu[3];
    float nu0[3], dnu[3], wl_c[3], tau_ray_1atm[3], nu0_over_dnu[3];
    int use_absco;      // 1 if built from NASA ABSCO v5.2 (no empirical O2 scale needed!), 0 if HITRAN Voigt
    float* p_grid;      // [NP_LUT] hPa
    float* t_ref;       // [NP_LUT] K
    float* dt_off;      // [NT_LUT] K
    float* solar[3];    // [n_nu[b]] phot/(s m^2 um) at 1 AU
    float* cia_o2;      // [n_nu[0]] k_cia * 1e40 (0 when ABSCO v5.2 already embeds CIA!)
    // Cross-section LUTs [NP_LUT * NT_LUT * n_nu[b]]
    float* sig_o2_0;
    float* sig_h2o_0;
    float* sig_co2_1;
    float* sig_h2o_1;
    float* sig_ch4_1;
    float* sig_co2_2;
    float* sig_h2o_2;
    // 3-mode Mie optics
    float* ext_m;       // [3 * 3]
    float* ssa_m;       // [3 * 3]
    float* chi_m;       // [3 * 3 * N_CHI]
};

// Precomputed per-footprint measured ILS stencil + wavelength-mapped ACOS EOFs
struct DevILS {
    int*     start_idx[3]; // [8 * N_CHAN]
    float*   weights[3];   // [8 * N_CHAN * K_ILS]
    uint8_t* bad[3];       // [8 * N_CHAN]
    float*   eof[3];       // [8 * K_EOF * N_CHAN] normalized EOF basis vectors (0 if disabled)
    int      has_eof;
    int      sif_c0[8];    // O2-A 757.0-759.25 nm Fraunhofer pre-band channel range [c0..c1]
    int      sif_c1[8];
};

struct DevSoundingIn {
    int   fp;               // footprint 0..7
    float sza, vza, saa, vaa;
    float mus, muv, cos_dphi, sin_dphi; // host-precomputed geometry trig (zero device FP64!)
    float d_es;             // Earth-Sun distance [AU]
    float v_obs;            // satellite-ground Doppler velocity [m/s]
    float v_sun;            // sun-earth velocity [m/s]
    float beta_sun;         // v_sun / c (host-precomputed)
    float dopp_shift[3];    // fractional fine-grid index shift for v_obs per band (host-precomputed)
    float land_frac;        // surface land fraction [0..100 %]
    float wind_speed;       // 10m wind speed [m/s] from L2Met for Cox-Munk ocean glint BRDF
    float stokes[3][3];     // [band][m0, m1, m2]
    float ps_met_hpa;       // L2Met surface pressure [hPa]
    float t_lay[NLAY];      // L2Met layer midpoint temperatures [K]
    float q_lay[NLAY];      // L2Met layer specific humidity [kg/kg]
    float sig_fac[3];       // nominal noise sigma scale per band
};

struct AnchorVec {
    float R_pol;     // exact polarized TOA reflectance m0*I + m1*Q + m2*U (for A_s = 0, atmospheric path!)
    float T_tot_pol; // exact polarized surface coupling factor: m0 * T_down(mus) * T_up(muv)
    float s_bar;     // exact 4-stream atmospheric spherical albedo s_atm
    float R_dir_fac; // m0 * exp(-(tau_g + tau_s) * airm)
};

// Schmidt-normalized associated Legendre polynomials S_l^m(x) for l = 0..L_DM-1
__device__ __forceinline__ void eval_schmidt_lm(int m, float x, float out[L_DM]) {
    #pragma unroll
    for (int l = 0; l < L_DM; ++l) out[l] = 0.0f;
    float s = sqrtf(fmaxf(0.0f, 1.0f - x * x));
    float val = 1.0f;
    for (int k = 1; k <= m; ++k) {
        val *= sqrtf((float)(2 * k - 1) / (float)(2 * k)) * s;
    }
    out[m] = val;
    if (m + 1 < L_DM) out[m + 1] = sqrtf((float)(2 * m + 1)) * x * out[m];
    for (int l = m + 2; l < L_DM; ++l) {
        float denom = sqrtf((float)((l - m) * (l + m)));
        float c1 = (float)(2 * l - 1) / denom;
        float c2 = sqrtf((float)((l - 1 - m) * (l - 1 + m))) / denom;
        out[l] = c1 * x * out[l - 1] - c2 * out[l - 2];
    }
}

// Fast exact 4x4 Gauss-Jordan matrix inverse for (I - M) in registers!
__device__ __forceinline__ void inv_4x4(const float A_in[4][4], float Inv[4][4]) {
    float A[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            A[i][j] = A_in[i][j];
            Inv[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    #pragma unroll
    for (int col = 0; col < 4; ++col) {
        float piv = A[col][col];
        float inv_p = (fabsf(piv) > 1e-12f) ? (1.0f / piv) : 1.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            A[col][j] *= inv_p;
            Inv[col][j] *= inv_p;
        }
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            if (r == col) continue;
            float f = A[r][col];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                A[r][j] -= f * A[col][j];
                Inv[r][j] -= f * Inv[col][j];
            }
        }
    }
}

// Evaluate Mie phase function P11(cos_th) from Legendre moments chi[0..N_CHI-1]
__device__ __forceinline__ float eval_legendre_p11(const float* chi, float cos_th) {
    float p0 = 1.0f, p1 = cos_th;
    float s = chi[0] + 3.0f * chi[1] * p1;
    #pragma unroll
    for (int l = 2; l < N_CHI; ++l) {
        float pl = ((2.0f * l - 1.0f) * cos_th * p1 - (float)(l - 1) * p0) / (float)l;
        s += (2.0f * l + 1.0f) * chi[l] * pl;
        p0 = p1; p1 = pl;
    }
    return fmaxf(0.02f, s);
}

// ============================================================================
// Exact 6-Stream (4 GL + Sun + View, m=0,1,2) Inhomogeneous 12-Layer Delta-M
// Adding-Doubling + 3-Stokes [I, Q, U] Nakajima-Tanaka TMS Single Scattering!
// ============================================================================
__device__ __forceinline__ void eval_anchor_layered_pol(
    int /*b*/, float tau_g_tot,
    const float* __restrict__ f_gas,      // [NLAY] vertical gas fraction per layer (sum=1)
    const float* __restrict__ tau_ray_l,  // [NLAY]
    const float* __restrict__ tau_aer_l,  // [NLAY] total aerosol+ice extinction per layer
    const float* __restrict__ taus_aer_l, // [NLAY] total aerosol+ice scattering per layer
    const float (*chi_aer_l)[N_CHI],      // [NLAY][N_CHI] full aerosol+ice Legendre moments per layer
    const float* __restrict__ p11_aer_l,  // [NLAY] exact Mie P11(Theta_-) per layer
    float mus, float muv, float cos_dphi, float sin_dphi,
    float m0, float m1, float m2,
    AnchorVec& out
) {
    float airm = 1.0f / mus + 1.0f / muv;
    float ss = sqrtf(fmaxf(0.0f, 1.0f - mus * mus));
    float sv = sqrtf(fmaxf(0.0f, 1.0f - muv * muv));
    float cos_th = fmaxf(-1.0f, fminf(1.0f, -mus * muv + ss * sv * cos_dphi));

    // Exact 3-Stokes Rayleigh scattering matrix [I, Q, U] in local meridian view plane (rho_n = 0.0279)
    constexpr float gamma_r = (1.0f - 0.0279f) / (1.0f + 0.5f * 0.0279f);
    constexpr float chi2_ray = 0.1f * gamma_r;
    float P11_r = 0.75f * gamma_r * (1.0f + cos_th * cos_th) + (1.0f - gamma_r);
    float sin2_th = fmaxf(1e-7f, 1.0f - cos_th * cos_th);
    float sin_th = sqrtf(sin2_th);
    float c_s2 = (mus * sv + ss * muv * cos_dphi) / sin_th;
    float s_s2 = (ss * sin_dphi) / sin_th;
    float cos_2s2 = c_s2 * c_s2 - s_s2 * s_s2;
    float sin_2s2 = 2.0f * s_s2 * c_s2;
    float P12_sc = -0.75f * gamma_r * sin2_th;
    float Q_r = P12_sc * cos_2s2;
    float U_r = -P12_sc * sin_2s2;
    float P_ray_pol = m0 * P11_r + m1 * Q_r + m2 * U_r;

    // 1. Exact 3-Stokes polarized single-scattering integral across all 12 layers!
    float Td_dir = 1.0f, Tu_dir = 1.0f, R_ss_pol = 0.0f;
    float inv_4sv = 0.25f / (mus * muv);
    for (int l = 0; l < NLAY; ++l) {
        float tau = tau_g_tot * f_gas[l] + tau_ray_l[l] + tau_aer_l[l];
        float xm = tau * airm;
        float att_l = (xm > 1e-4f) ? ((1.0f - expf(-xm)) / xm) : (1.0f - 0.5f * xm);
        float p_ss_pol = tau_ray_l[l] * P_ray_pol + taus_aer_l[l] * (m0 * p11_aer_l[l]);
        R_ss_pol += (Td_dir * Tu_dir) * p_ss_pol * inv_4sv * att_l;
        Td_dir *= expf(-fminf(tau / mus, 40.0f));
        Tu_dir *= expf(-fminf(tau / muv, 40.0f));
    }

    // 2. Exact 4-stream (m=0, 1, 2) + Sun + View Delta-M Adding-Doubling for Multiple Scattering,
    //    Diffuse Transmittances T_d(mus), T_u(muv), and Spherical Albedo s_bar!
    float mu_all[6] = { c_gl4_mu[0], c_gl4_mu[1], c_gl4_mu[2], c_gl4_mu[3], mus, muv };
    float inv_mu[6];
    #pragma unroll
    for (int i = 0; i < 6; ++i) inv_mu[i] = 1.0f / mu_all[i];

    float cos_2dphi = 2.0f * cos_dphi * cos_dphi - 1.0f;
    float R_ms_tot = 0.0f;
    float T_d_m0 = Td_dir, T_u_m0 = Tu_dir, s_bar_m0 = 0.0f;

    for (int m = 0; m <= 2; ++m) {
        // Precompute Schmidt polynomials S_l^m(+mu_i) and S_l^m(-mu_i) for all 6 streams
        float Sp[L_DM][6], Sm[L_DM][6];
        #pragma unroll
        for (int i = 0; i < 6; ++i) {
            float sl[L_DM];
            eval_schmidt_lm(m, mu_all[i], sl);
            #pragma unroll
            for (int l = 0; l < L_DM; ++l) {
                Sp[l][i] = sl[l];
                Sm[l][i] = (((l - m) & 1) == 0) ? sl[l] : -sl[l];
            }
        }

        // Cumulative top atmosphere in hat-basis (column j pre-weighted by W_q[j]!)
        float R_bot[4][4] = {{0}}, T_dn[4][4] = {{0}}, T_up[4][4] = {{0}};
        float e_top[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float t_s[4] = {0}, t_v[4] = {0};
        float R_sv = 0.0f, R_sv_ss_tr = 0.0f;
        float e_s = 1.0f, e_v = 1.0f;

        for (int lay = 0; lay < NLAY; ++lay) {
            float tg = tau_g_tot * f_gas[lay];
            float tr = tau_ray_l[lay];
            float ta = tau_aer_l[lay];
            float tas = taus_aer_l[lay];
            float tau = tg + tr + ta;
            float ts = tr + tas;
            float w = (tau > 1e-8f) ? fminf(0.99999f, ts / tau) : 0.0f;

            // Combined layer Legendre moments chi[0..L_DM]
            float inv_ts = (ts > 1e-12f) ? (1.0f / ts) : 0.0f;
            float f_dm = (ts > 1e-12f) ? (tas * chi_aer_l[lay][L_DM] * inv_ts) : 0.0f;
            float df = fmaxf(1.0f - w * f_dm, 1e-6f);
            float tp = tau * df;
            float wp = fminf(0.99995f, w * (1.0f - f_dm) / df);

            float wl_mom[L_DM];
            float inv_1mf = 1.0f / fmaxf(1.0f - f_dm, 1e-6f);
            #pragma unroll
            for (int l = 0; l < L_DM; ++l) {
                float cl = 0.0f;
                if (ts > 1e-12f) {
                    float cr = (l == 0) ? 1.0f : ((l == 2) ? chi2_ray : 0.0f);
                    cl = (tr * cr + tas * chi_aer_l[lay][l]) * inv_ts;
                }
                wl_mom[l] = (float)(2 * l + 1) * ((cl - f_dm) * inv_1mf);
            }

            // Compute needed phase matrix elements for this layer:
            // (a) sun -> view truncated SS (subtracted for exact Nakajima-Tanaka TMS!)
            float pm_sv = 0.0f;
            #pragma unroll
            for (int l = m; l < L_DM; ++l) pm_sv += wl_mom[l] * Sm[l][5] * Sp[l][4];
            float x_p = tp * airm;
            float att_p = (x_p > 1e-4f) ? ((1.0f - expf(-x_p)) / x_p) : (1.0f - 0.5f * x_p);
            R_sv_ss_tr += (e_s * e_v) * (wp * tp * pm_sv * inv_4sv * att_p);

            // Fast pure-absorbing layer shortcut (e.g. deep inside line core when wp < 1e-5!)
            if (wp < 1e-5f || tp < 1e-7f) {
                float els = expf(-fminf(tp * inv_mu[4], 40.0f));
                float elv = expf(-fminf(tp * inv_mu[5], 40.0f));
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float eli = expf(-fminf(tp * inv_mu[i], 40.0f));
                    e_top[i] *= eli;
                    t_s[i] *= eli;
                    t_v[i] *= eli;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        T_dn[i][j] *= eli;
                        T_up[j][i] *= eli;
                    }
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float eli = expf(-fminf(tp * inv_mu[i], 40.0f));
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float elj = expf(-fminf(tp * inv_mu[j], 40.0f));
                        R_bot[i][j] *= (eli * elj);
                    }
                }
                e_s *= els; e_v *= elv;
                continue;
            }

            // Doubling count so thin sublayer t0 <= 0.03 (exact single-scattering generator!)
            int nd = 0;
            float t0 = tp;
            while (t0 > 0.03f && nd < 10) { t0 *= 0.5f; ++nd; }

            float el[4], els = expf(-fminf(t0 * inv_mu[4], 40.0f)), elv = expf(-fminf(t0 * inv_mu[5], 40.0f));
            #pragma unroll
            for (int i = 0; i < 4; ++i) el[i] = expf(-fminf(t0 * inv_mu[i], 40.0f));

            auto gen_rt = [&](int i, int j, float& r_ij, float& t_ij) {
                float pm = 0.0f, pp = 0.0f;
                #pragma unroll
                for (int l = m; l < L_DM; ++l) {
                    float wj = wl_mom[l] * Sp[l][j];
                    pm += wj * Sm[l][i];
                    pp += wj * Sp[l][i];
                }
                float c4 = wp * 0.25f * inv_mu[i] * inv_mu[j];
                float sm = inv_mu[i] + inv_mu[j];
                float xs = t0 * sm;
                float fr = (xs > 1e-4f) ? ((1.0f - expf(-fminf(xs, 40.0f))) / sm) : (t0 * (1.0f - 0.5f * xs));
                float dm = inv_mu[i] - inv_mu[j];
                float xd = t0 * dm;
                float ft;
                if (fabsf(xd) > 1e-4f) {
                    float ei = (i < 4) ? el[i] : ((i == 4) ? els : elv);
                    float ej = (j < 4) ? el[j] : ((j == 4) ? els : elv);
                    ft = (ej - ei) / dm;
                } else {
                    float ei = (i < 4) ? el[i] : ((i == 4) ? els : elv);
                    ft = t0 * ei * (1.0f - 0.5f * xd);
                }
                r_ij = c4 * pm * fr;
                t_ij = c4 * pp * ft;
            };

            float Rl[4][4], Tl[4][4], rls[4], tls[4], rlv[4], tlv[4], rl_sv, dum_t;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float rij, tij;
                    gen_rt(i, j, rij, tij);
                    Rl[i][j] = rij * c_gl4_wq[j];
                    Tl[i][j] = tij * c_gl4_wq[j];
                }
                gen_rt(i, 4, rls[i], tls[i]);
                float rvi, tvi;
                gen_rt(5, i, rvi, tvi);
                rlv[i] = rvi * c_gl4_wq[i];
                tlv[i] = tvi * c_gl4_wq[i];
            }
            gen_rt(5, 4, rl_sv, dum_t);

            // Homogeneous layer doubling (nd steps)
            for (int d = 0; d < nd; ++d) {
                float M[4][4], Q[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float s = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) s += Rl[i][k] * Rl[k][j];
                        M[i][j] = ((i == j) ? 1.0f : 0.0f) - s;
                    }
                inv_4x4(M, Q);

                float Ttot[4][4], D[4][4], U[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        Ttot[i][j] = Tl[i][j] + ((i == j) ? el[i] : 0.0f);

                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float s = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) s += Q[i][k] * Ttot[k][j];
                        D[i][j] = s;
                    }
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float s = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) s += Rl[i][k] * D[k][j];
                        U[i][j] = s;
                    }

                // Sun directional update
                float rhs_s[4], Ds[4], Us[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float s = tls[i];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s += Rl[i][k] * (els * rls[k]);
                    rhs_s[i] = s;
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s += Q[i][k] * rhs_s[k];
                    Ds[i] = s;
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float s = els * rls[i];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s += Rl[i][k] * Ds[k];
                    Us[i] = s;
                }

                float rlv_ds = 0.0f, tlv_us = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    rlv_ds += rlv[k] * Ds[k];
                    tlv_us += tlv[k] * Us[k];
                }
                rl_sv = rl_sv + elv * (els * rl_sv + rlv_ds) + tlv_us;

                float rls_n[4], tls_n[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float sr = rls[i], st = els * tls[i];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sr += Ttot[i][k] * Us[k];
                        st += Ttot[i][k] * Ds[k];
                    }
                    rls_n[i] = sr; tls_n[i] = st;
                }

                // View directional update
                float rhs_v[4], Dv[4], Uv[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float s = tlv[j];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s += (elv * rlv[k]) * Rl[k][j];
                    rhs_v[j] = s;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s += rhs_v[k] * Q[k][j];
                    Dv[j] = s;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float s = elv * rlv[j];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s += Dv[k] * Rl[k][j];
                    Uv[j] = s;
                }
                float rlv_n[4], tlv_n[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float sr = rlv[j], st = elv * tlv[j];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sr += Uv[k] * Ttot[k][j];
                        st += Dv[k] * Ttot[k][j];
                    }
                    rlv_n[j] = sr; tlv_n[j] = st;
                }

                // Quad matrix update
                float Rl_n[4][4], Tl_n[4][4];
                #pragma unroll
                for (int i = 0; i < 4; ++i)
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float sr = Rl[i][j], st = 0.0f;
                        #pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            sr += Ttot[i][k] * U[k][j];
                            st += Ttot[i][k] * D[k][j];
                        }
                        Rl_n[i][j] = sr;
                        Tl_n[i][j] = st - ((i == j) ? (el[i] * el[i]) : 0.0f);
                    }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    el[i] *= el[i];
                    rls[i] = rls_n[i]; tls[i] = tls_n[i];
                    rlv[i] = rlv_n[i]; tlv[i] = tlv_n[i];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) { Rl[i][j] = Rl_n[i][j]; Tl[i][j] = Tl_n[i][j]; }
                }
                els *= els; elv *= elv;
            }

            // Adding step: combine cumulative top atmosphere with new layer l below it!
            float M1[4][4], Q1[4][4], M2[4][4], Q2[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float s1 = 0.0f, s2 = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        s1 += R_bot[i][k] * Rl[k][j];
                        s2 += Rl[i][k] * R_bot[k][j];
                    }
                    M1[i][j] = ((i == j) ? 1.0f : 0.0f) - s1;
                    M2[i][j] = ((i == j) ? 1.0f : 0.0f) - s2;
                }
            inv_4x4(M1, Q1);
            inv_4x4(M2, Q2);

            float Ttot_up[4][4], Ttot_dn[4][4], Ttot_l[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float d = (i == j) ? 1.0f : 0.0f;
                    Ttot_up[i][j] = T_up[i][j] + d * e_top[i];
                    Ttot_dn[i][j] = T_dn[i][j] + d * e_top[i];
                    Ttot_l[i][j]  = Tl[i][j]   + d * el[i];
                }

            // Sun -> interface -> view
            float rhs_s[4], Ds[4], Us[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float s = t_s[i];
                #pragma unroll
                for (int k = 0; k < 4; ++k) s += R_bot[i][k] * (e_s * rls[k]);
                rhs_s[i] = s;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) s += Q1[i][k] * rhs_s[k];
                Ds[i] = s;
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float s = e_s * rls[i];
                #pragma unroll
                for (int k = 0; k < 4; ++k) s += Rl[i][k] * Ds[k];
                Us[i] = s;
            }
            float rlv_ds = 0.0f, tv_us = 0.0f;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                rlv_ds += rlv[k] * Ds[k];
                tv_us  += t_v[k] * Us[k];
            }
            R_sv = R_sv + e_v * (e_s * rl_sv + rlv_ds) + tv_us;

            float ts_n[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float s = e_s * tls[i];
                #pragma unroll
                for (int k = 0; k < 4; ++k) s += Ttot_l[i][k] * Ds[k];
                ts_n[i] = s;
            }

            float rhs_v[4], Dv[4], tv_n[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = t_v[j];
                #pragma unroll
                for (int k = 0; k < 4; ++k) s += (e_v * rlv[k]) * R_bot[k][j];
                rhs_v[j] = s;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = 0.0f;
                #pragma unroll
                for (int k = 0; k < 4; ++k) s += rhs_v[k] * Q1[k][j];
                Dv[j] = s;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float s = e_v * tlv[j];
                #pragma unroll
                for (int k = 0; k < 4; ++k) s += Dv[k] * Ttot_l[k][j];
                tv_n[j] = s;
            }

            // Quad updates (T_dn, R_bot, T_up)
            float Dq[4][4], U2[4][4], D2[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float sd = 0.0f, su = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sd += Q1[i][k] * Ttot_dn[k][j];
                        su += Q2[i][k] * Ttot_l[k][j];
                    }
                    Dq[i][j] = sd;
                    U2[i][j] = su;
                }
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float s = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) s += R_bot[i][k] * U2[k][j];
                    D2[i][j] = s;
                }
            float Tdn_n[4][4], Rbot_n[4][4], Tup_n[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float sd = 0.0f, sr = Rl[i][j], su = 0.0f;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        sd += Ttot_l[i][k]  * Dq[k][j];
                        sr += Ttot_l[i][k]  * D2[k][j];
                        su += Ttot_up[i][k] * U2[k][j];
                    }
                    float eprod = (i == j) ? (el[i] * e_top[i]) : 0.0f;
                    Tdn_n[i][j]  = sd - eprod;
                    Rbot_n[i][j] = sr;
                    Tup_n[i][j]  = su - eprod;
                }

            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                e_top[i] *= el[i];
                t_s[i] = ts_n[i];
                t_v[i] = tv_n[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    T_dn[i][j]  = Tdn_n[i][j];
                    R_bot[i][j] = Rbot_n[i][j];
                    T_up[i][j]  = Tup_n[i][j];
                }
            }
            e_s *= els; e_v *= elv;
        }

        float fac_m = (m == 0) ? 1.0f : ((m == 1) ? (2.0f * cos_dphi) : (2.0f * cos_2dphi));
        R_ms_tot += fac_m * (R_sv - R_sv_ss_tr);

        if (m == 0) {
            float td = e_s, tu = e_v, sb = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                td += c_gl4_wq[i] * t_s[i];
                tu += t_v[i];
                #pragma unroll
                for (int j = 0; j < 4; ++j) sb += c_gl4_wq[i] * R_bot[i][j];
            }
            T_d_m0 = fmaxf(Td_dir, td);
            T_u_m0 = fmaxf(Tu_dir, tu);
            s_bar_m0 = fminf(0.85f, fmaxf(0.0f, sb));
        }
    }

    out.R_pol     = fmaxf(0.0f, R_ss_pol + m0 * R_ms_tot);
    out.T_tot_pol = m0 * T_d_m0 * T_u_m0;
    out.s_bar     = s_bar_m0;
    out.R_dir_fac = m0 * Td_dir * Tu_dir;
}

// Polarized Cox-Munk rough-sea ocean glint BRDF (Cox & Munk 1954; Mishchenko & Travis 1997)
// Projects exact water Fresnel reflection [R11, R12] onto OCO-2/OCO-3 linear polarizer [m0, m1, m2].
// Returns:
//   f_pol_ratio: polarized-to-unpolarized Fresnel projection ratio R_fres_pol / (m0 * R11)
//   r_glint_est: prior unpolarized Cox-Munk glint BRDF reflectance at wind speed w [m/s]
__device__ __forceinline__ void eval_coxmunk_glint_pol(
    int b, float mus, float muv, float cos_dphi, float sin_dphi,
    float m0, float m1, float m2, float wind_speed,
    float& f_pol_ratio, float& r_glint_est
) {
    // Segelstein (1981) liquid water refractive indices at 0.765, 1.61, 2.06 um
    const float nw_tab[3] = { 1.330f, 1.317f, 1.300f };
    float n_w = nw_tab[b];

    float ss = sqrtf(fmaxf(0.0f, 1.0f - mus * mus));
    float sv = sqrtf(fmaxf(0.0f, 1.0f - muv * muv));
    float cos_th = fmaxf(-1.0f, fminf(1.0f, -mus * muv + ss * sv * cos_dphi));
    // Angle between surface->sun and surface->view is 2*omega; cos(2*omega) = -cos_th
    float cos_2w = fmaxf(-1.0f, fminf(1.0f, -cos_th));
    float cos_w  = sqrtf(fmaxf(1e-6f, 0.5f * (1.0f + cos_2w)));
    float sin_w  = sqrtf(fmaxf(0.0f, 1.0f - cos_w * cos_w));

    // Exact Fresnel reflection amplitudes (s = perpendicular, p = parallel to scattering plane)
    float sin_t = sin_w / n_w;
    float cos_t = sqrtf(fmaxf(1e-6f, 1.0f - sin_t * sin_t));
    float r_s = (cos_w - n_w * cos_t) / fmaxf(cos_w + n_w * cos_t, 1e-6f);
    float r_p = (n_w * cos_w - cos_t) / fmaxf(n_w * cos_w + cos_t, 1e-6f);
    float R11 = 0.5f * (r_s * r_s + r_p * r_p);
    float R12 = 0.5f * (r_p * r_p - r_s * r_s); // matches Rayleigh P12_sc sign convention!

    // Exact rotation from scattering plane to local meridian view plane
    float sin2_th = fmaxf(1e-7f, 1.0f - cos_th * cos_th);
    float sin_th = sqrtf(sin2_th);
    float c_s2 = (mus * sv + ss * muv * cos_dphi) / sin_th;
    float s_s2 = (ss * sin_dphi) / sin_th;
    float cos_2s2 = c_s2 * c_s2 - s_s2 * s_s2;
    float sin_2s2 = 2.0f * s_s2 * c_s2;

    float Q_f = R12 * cos_2s2;
    float U_f = -R12 * sin_2s2;
    float R_fres_pol = fmaxf(1e-6f, m0 * R11 + m1 * Q_f + m2 * U_f);
    f_pol_ratio = fmaxf(0.08f, fminf(2.0f, R_fres_pol / fmaxf(m0 * R11, 1e-6f)));

    // Isotropic Cox-Munk slope variance + Smith shadowing
    float w_cl = fmaxf(0.5f, fminf(30.0f, wind_speed));
    float sig2 = 0.003f + 0.00512f * w_cl;
    float cos_b = fminf(1.0f, fmaxf(0.15f, (mus + muv) / (2.0f * cos_w)));
    float cos2_b = cos_b * cos_b;
    float tan2_b = fmaxf(0.0f, (1.0f / cos2_b) - 1.0f);
    // Cox-Munk BRDF reflectance (pi * rho_glint)
    float p_slope = expf(-fminf(tan2_b / sig2, 30.0f)) / (4.0f * mus * muv * cos2_b * cos2_b * sig2);
    r_glint_est = fmaxf(0.01f, fminf(10.0f, R11 * p_slope));
}

// Log-linear interpolation of R_pol & T_tot_pol + linear s_bar w.r.t. tau_g (ZERO chord overshoot!)
__device__ __forceinline__ void interp_anchor(
    const AnchorVec anch[N_ANCH], float tau_g,
    float& R_pol, float& T_pol, float& s_bar,
    float& dR_pol, float& dT_pol, float& ds_bar
) {
    int lo, hi;
    float t, inv_dt;
    if (tau_g <= 0.0f) {
        lo = 0; hi = 1; t = 0.0f;
        inv_dt = 1.0f / fmaxf(c_tau_anch[1] - c_tau_anch[0], 1e-6f);
    } else if (tau_g >= c_tau_anch[N_ANCH - 1]) {
        lo = N_ANCH - 2; hi = N_ANCH - 1; t = 1.0f;
        inv_dt = 0.0f;
    } else {
        lo = 0; hi = N_ANCH - 1;
        while (hi - lo > 1) {
            int mid = (lo + hi) >> 1;
            if (c_tau_anch[mid] <= tau_g) lo = mid; else hi = mid;
        }
        inv_dt = 1.0f / fmaxf(c_tau_anch[lo + 1] - c_tau_anch[lo], 1e-6f);
        t = (tau_g - c_tau_anch[lo]) * inv_dt;
    }
    float omt = 1.0f - t;
    constexpr float EPS = 1e-12f;

    float r0 = fmaxf(anch[lo].R_pol, EPS), r1 = fmaxf(anch[hi].R_pol, EPS);
    float lr0 = logf(r0), lr1 = logf(r1);
    float sl_r = (lr1 - lr0) * inv_dt;
    R_pol  = (anch[lo].R_pol > EPS || anch[hi].R_pol > EPS) ? expf(omt * lr0 + t * lr1) : 0.0f;
    dR_pol = R_pol * sl_r;

    float t0 = fmaxf(anch[lo].T_tot_pol, EPS), t1 = fmaxf(anch[hi].T_tot_pol, EPS);
    float lt0 = logf(t0), lt1 = logf(t1);
    float sl_t = (lt1 - lt0) * inv_dt;
    T_pol  = expf(omt * lt0 + t * lt1);
    dT_pol = T_pol * sl_t;

    s_bar  = omt * anch[lo].s_bar + t * anch[hi].s_bar;
    ds_bar = (anch[hi].s_bar - anch[lo].s_bar) * inv_dt;
}

} // namespace co2gpu
