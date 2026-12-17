#pragma once
// ============================================================================
// Direct C++ HDF5 Reader for NASA OCO-2 (v11.2r) & OCO-3 (v11r) L1BSc, L2Met,
// and L2Lite + Exact Per-Footprint Measured ILS Stencil Builder
// (co2-gpu/cuda/co2_hdf5.hpp)
// ============================================================================
#include <hdf5.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>
#include "co2_rt_vector.cuh"
#include "s5p_s3_vfd.hpp"

namespace co2gpu {

static constexpr uint32_t BUNDLE_MAGIC = 0x434F3242u; // "CO2B"
static constexpr uint32_t CO2OUT_MAGIC = 0x434F324Fu; // "CO2O"
static constexpr uint32_t EOF_MAGIC    = 0x434F3245u; // "CO2E"

struct HostPhysicsBundle {
    int n_nu[3];
    int use_absco = 0; // 1 = official NASA ABSCO v5.2 (no empirical O2 scaling!), 0 = HITRAN Voigt
    double nu0[3], dnu[3], wl_c[3], tau_ray_1atm[3];
    std::vector<float> p_grid, t_ref, dt_off;
    std::vector<float> solar[3], cia_o2;
    std::vector<float> sig_o2_0, sig_h2o_0;
    std::vector<float> sig_co2_1, sig_h2o_1, sig_ch4_1;
    std::vector<float> sig_co2_2, sig_h2o_2;
    std::vector<float> ext_m, ssa_m, chi_m;
};

inline bool load_physics_bundle(const std::string& path, HostPhysicsBundle& B) {
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[ERR] Cannot open %s\n", path.c_str()); return false; }
    uint32_t hdr[12];
    if (fread(hdr, 4, 12, f) != 12 || hdr[0] != BUNDLE_MAGIC) {
        fprintf(stderr, "[ERR] Invalid CO2 physics bundle header in %s\n", path.c_str());
        fclose(f); return false;
    }
    int np = hdr[2], nt = hdr[3];
    B.n_nu[0] = hdr[4]; B.n_nu[1] = hdr[5]; B.n_nu[2] = hdr[6];
    B.use_absco = (int)hdr[9];
    if (np != NP_LUT || nt != NT_LUT) {
        fprintf(stderr, "[ERR] Bundle NP=%d NT=%d mismatch\n", np, nt);
        fclose(f); return false;
    }
    auto rd_f = [&](std::vector<float>& v, size_t n) { v.resize(n); return fread(v.data(), 4, n, f) == n; };
    bool ok = true;
    ok &= rd_f(B.p_grid, np);
    ok &= rd_f(B.t_ref, np);
    ok &= rd_f(B.dt_off, nt);
    for (int b = 0; b < 3; ++b) {
        double meta[4];
        ok &= (fread(meta, 8, 4, f) == 4);
        B.nu0[b] = meta[0]; B.dnu[b] = meta[1]; B.wl_c[b] = meta[2]; B.tau_ray_1atm[b] = meta[3];
    }
    for (int b = 0; b < 3; ++b) ok &= rd_f(B.solar[b], B.n_nu[b]);
    ok &= rd_f(B.cia_o2, B.n_nu[0]);
    ok &= rd_f(B.sig_o2_0,  (size_t)np * nt * B.n_nu[0]);
    ok &= rd_f(B.sig_h2o_0, (size_t)np * nt * B.n_nu[0]);
    ok &= rd_f(B.sig_co2_1, (size_t)np * nt * B.n_nu[1]);
    ok &= rd_f(B.sig_h2o_1, (size_t)np * nt * B.n_nu[1]);
    ok &= rd_f(B.sig_ch4_1, (size_t)np * nt * B.n_nu[1]);
    ok &= rd_f(B.sig_co2_2, (size_t)np * nt * B.n_nu[2]);
    ok &= rd_f(B.sig_h2o_2, (size_t)np * nt * B.n_nu[2]);
    ok &= rd_f(B.ext_m, 9);
    ok &= rd_f(B.ssa_m, 9);
    ok &= rd_f(B.chi_m, 9 * N_CHI);
    fclose(f);
    if (!ok) { fprintf(stderr, "[ERR] Truncated bundle %s\n", path.c_str()); return false; }
    printf("[BUNDLE] Loaded %s (%s): N_nu=[%d, %d, %d], NP=%d, NT=%d, 3 Mie modes\n",
           path.c_str(), B.use_absco ? "NASA ABSCO v5.2" : "HITRAN2020 Voigt",
           B.n_nu[0], B.n_nu[1], B.n_nu[2], np, nt);
    return true;
}

struct HostILS {
    std::vector<int>     start_idx[3]; // [8 * N_CHAN]
    std::vector<float>   weights[3];   // [8 * N_CHAN * K_ILS]
    std::vector<uint8_t> bad[3];       // [8 * N_CHAN]
    std::vector<float>   eof[3];       // [8 * K_EOF * N_CHAN]
    int                  has_eof = 0;
    int                  sif_c0[8] = {0};
    int                  sif_c1[8] = {0};
    double wl_chan[3][8][N_CHAN];      // exact channel wavelength [um]
};

// Load wavelength-mapped ACOS EOFs (works seamlessly across both OCO-2 and OCO-3!)
inline bool load_eof_basis(const std::string& path, HostILS& ils) {
    for (int b = 0; b < 3; ++b) ils.eof[b].assign(8 * K_EOF * N_CHAN, 0.0f);
    ils.has_eof = 0;
    if (path.empty()) return true;
    FILE* f = fopen(path.c_str(), "rb");
    if (!f) { fprintf(stderr, "[ERR] Cannot open EOF file %s\n", path.c_str()); return false; }
    uint32_t hdr[8];
    if (fread(hdr, 4, 8, f) != 8 || hdr[0] != EOF_MAGIC || hdr[2] != K_EOF) {
        fprintf(stderr, "[ERR] Invalid EOF header in %s\n", path.c_str());
        fclose(f); return false;
    }
    for (int b = 0; b < 3; ++b) {
        uint32_t nw = hdr[3 + b];
        std::vector<double> wl_tab(nw);
        std::vector<float> vecs((size_t)K_EOF * nw);
        if (fread(wl_tab.data(), 8, nw, f) != nw || fread(vecs.data(), 4, (size_t)K_EOF * nw, f) != (size_t)K_EOF * nw) {
            fprintf(stderr, "[ERR] Truncated EOF file %s\n", path.c_str());
            fclose(f); return false;
        }
        // Interpolate wavelength-mapped EOF basis onto each footprint's exact dispersion grid!
        for (int fp = 0; fp < 8; ++fp) {
            for (int k = 0; k < K_EOF; ++k) {
                const float* src = &vecs[(size_t)k * nw];
                float* dst = &ils.eof[b][(fp * K_EOF + k) * N_CHAN];
                for (int c = 0; c < N_CHAN; ++c) {
                    double wl = ils.wl_chan[b][fp][c];
                    if (wl <= wl_tab.front() || wl >= wl_tab.back()) { dst[c] = 0.0f; continue; }
                    auto it = std::lower_bound(wl_tab.begin(), wl_tab.end(), wl);
                    int hi = (int)(it - wl_tab.begin());
                    int lo = std::max(0, hi - 1);
                    double f_w = (wl - wl_tab[lo]) / std::max(wl_tab[hi] - wl_tab[lo], 1e-12);
                    dst[c] = (float)((1.0 - f_w) * src[lo] + f_w * src[hi]);
                }
            }
        }
    }
    fclose(f);
    ils.has_eof = 1;
    printf("[EOF] Loaded wavelength-mapped %d-EOF/band basis from %s\n", K_EOF, path.c_str());
    return true;
}

struct LiteRef {
    float xco2, xco2_raw, xco2_apriori, psurf, aod_tot, fs_rel;
    float alb_o2, alb_wc, alb_sc;
    int32_t qf, op_mode;
};

struct HostGranule {
    int N = 0;
    HostILS ils;
    std::vector<int64_t> sounding_id;
    std::vector<int32_t> frame_idx, fp_idx;
    std::vector<float>   lat, lon, alt_m, land_frac;
    std::vector<DevSoundingIn> sin;
    // Observed L1B radiances [N * 3 * N_CHAN] & noise sigma [N * 3 * N_CHAN]
    std::vector<float> rad_obs;
    std::vector<float> rad_sig;
    // Paired NASA L2Lite reference (for validation ONLY)
    bool has_lite = false;
    std::vector<LiteRef> lite;
};

// Generic HDF5 array readers
inline bool h5_read_f64(hid_t fid, const char* path, std::vector<double>& out, std::vector<hsize_t>& dims) {
    if (H5Lexists(fid, path, H5P_DEFAULT) <= 0) return false;
    hid_t did = H5Dopen2(fid, path, H5P_DEFAULT);
    if (did < 0) return false;
    hid_t sid = H5Dget_space(did);
    int nd = H5Sget_simple_extent_ndims(sid);
    dims.resize(nd);
    H5Sget_simple_extent_dims(sid, dims.data(), nullptr);
    size_t tot = 1;
    for (int i = 0; i < nd; ++i) tot *= dims[i];
    out.resize(tot);
    herr_t e = H5Dread(did, H5T_NATIVE_DOUBLE, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(sid); H5Dclose(did);
    return e >= 0;
}

inline bool h5_read_f32(hid_t fid, const char* path, std::vector<float>& out, std::vector<hsize_t>& dims) {
    if (H5Lexists(fid, path, H5P_DEFAULT) <= 0) return false;
    hid_t did = H5Dopen2(fid, path, H5P_DEFAULT);
    if (did < 0) return false;
    hid_t sid = H5Dget_space(did);
    int nd = H5Sget_simple_extent_ndims(sid);
    dims.resize(nd);
    H5Sget_simple_extent_dims(sid, dims.data(), nullptr);
    size_t tot = 1;
    for (int i = 0; i < nd; ++i) tot *= dims[i];
    out.resize(tot);
    herr_t e = H5Dread(did, H5T_NATIVE_FLOAT, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(sid); H5Dclose(did);
    return e >= 0;
}

inline bool h5_read_i64(hid_t fid, const char* path, std::vector<int64_t>& out, std::vector<hsize_t>& dims) {
    if (H5Lexists(fid, path, H5P_DEFAULT) <= 0) return false;
    hid_t did = H5Dopen2(fid, path, H5P_DEFAULT);
    if (did < 0) return false;
    hid_t sid = H5Dget_space(did);
    int nd = H5Sget_simple_extent_ndims(sid);
    dims.resize(nd);
    H5Sget_simple_extent_dims(sid, dims.data(), nullptr);
    size_t tot = 1;
    for (int i = 0; i < nd; ++i) tot *= dims[i];
    out.resize(tot);
    herr_t e = H5Dread(did, H5T_NATIVE_INT64, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(sid); H5Dclose(did);
    return e >= 0;
}

inline bool h5_read_i32(hid_t fid, const char* path, std::vector<int32_t>& out, std::vector<hsize_t>& dims) {
    if (H5Lexists(fid, path, H5P_DEFAULT) <= 0) return false;
    hid_t did = H5Dopen2(fid, path, H5P_DEFAULT);
    if (did < 0) return false;
    hid_t sid = H5Dget_space(did);
    int nd = H5Sget_simple_extent_ndims(sid);
    dims.resize(nd);
    H5Sget_simple_extent_dims(sid, dims.data(), nullptr);
    size_t tot = 1;
    for (int i = 0; i < nd; ++i) tot *= dims[i];
    out.resize(tot);
    herr_t e = H5Dread(did, H5T_NATIVE_INT32, H5S_ALL, H5S_ALL, H5P_DEFAULT, out.data());
    H5Sclose(sid); H5Dclose(did);
    return e >= 0;
}

// Build exact measured OCO-2/OCO-3 per-footprint ILS stencil on our fine nu grid!
inline void build_ils_stencils(
    const HostPhysicsBundle& B,
    const std::vector<double>& disp,    // [3, 8, 6]
    const std::vector<double>& ils_dl,  // [3, 8, 1016, 200]
    const std::vector<double>& ils_rr,  // [3, 8, 1016, 200]
    const std::vector<int32_t>& bad_in, // [3, 8, 1016]
    HostILS& ils
) {
    // Precompute exact trapezoidal quadrature widths for our 3-tier non-uniform 81-pt ILS stencil!
    double trap_w[K_ILS];
    for (int k = 0; k < K_ILS; ++k) {
        if (k == 0) trap_w[k] = 0.5 * (H_ILS_OFF[1] - H_ILS_OFF[0]);
        else if (k == K_ILS - 1) trap_w[k] = 0.5 * (H_ILS_OFF[K_ILS - 1] - H_ILS_OFF[K_ILS - 2]);
        else trap_w[k] = 0.5 * (H_ILS_OFF[k + 1] - H_ILS_OFF[k - 1]);
    }

    for (int b = 0; b < 3; ++b) {
        ils.start_idx[b].assign(8 * N_CHAN, 0);
        ils.weights[b].assign(8 * N_CHAN * K_ILS, 0.0f);
        ils.bad[b].assign(8 * N_CHAN, 1);

        double nu0 = B.nu0[b], dnu = B.dnu[b];
        int Nnu = B.n_nu[b];

        for (int fp = 0; fp < 8; ++fp) {
            const double* c = &disp[(b * 8 + fp) * 6];
            if (b == 0) { ils.sif_c0[fp] = N_CHAN; ils.sif_c1[fp] = -1; }
            for (int ch = 0; ch < N_CHAN; ++ch) {
                double x = (double)(ch + 1); // exact 1-based OCO-2/3 sample index!
                double wl = c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * (c[4] + x * c[5]))));
                ils.wl_chan[b][fp][ch] = wl;
                if (b == 0 && ch >= 28 && ch <= 160 && wl >= 0.7570 && wl <= 0.75925) {
                    if (ch < ils.sif_c0[fp]) ils.sif_c0[fp] = ch;
                    if (ch > ils.sif_c1[fp]) ils.sif_c1[fp] = ch;
                }
                double nu_c = 1e4 / wl; // cm^-1

                int ic = (int)llround((nu_c - nu0) / dnu);
                bool edge_bad = (ch < 28 || ch > 988 || ic < 45 || ic >= Nnu - 45);
                int bflag = bad_in[(b * 8 + fp) * N_CHAN + ch];
                ils.bad[b][fp * N_CHAN + ch] = (edge_bad || bflag != 0) ? 1 : 0;

                ic = std::max(0, std::min(Nnu - 1, ic));
                ils.start_idx[b][fp * N_CHAN + ch] = ic; // center fine-grid index!

                // Evaluate measured ILS response at each non-uniform stencil point nu_k = nu0 + (ic + off[k])*dnu
                const double* dl_tab = &ils_dl[((b * 8 + fp) * N_CHAN + ch) * 200];
                const double* rr_tab = &ils_rr[((b * 8 + fp) * N_CHAN + ch) * 200];
                float* wout = &ils.weights[b][(fp * N_CHAN + ch) * K_ILS];

                double wsum = 0.0;
                for (int k = 0; k < K_ILS; ++k) {
                    int idx_k = ic + H_ILS_OFF[k];
                    double rval = 0.0;
                    if (idx_k >= 0 && idx_k < Nnu) {
                        double nu_k = nu0 + idx_k * dnu;
                        double dl_k = 1e4 / nu_k - wl;
                        if (dl_k >= dl_tab[0] && dl_k <= dl_tab[199]) {
                            int lo = 0, hi = 199;
                            while (hi - lo > 1) {
                                int mid = (lo + hi) >> 1;
                                if (dl_tab[mid] <= dl_k) lo = mid; else hi = mid;
                            }
                            double f = (dl_k - dl_tab[lo]) / std::max(dl_tab[lo + 1] - dl_tab[lo], 1e-12);
                            rval = std::max(0.0, (1.0 - f) * rr_tab[lo] + f * rr_tab[lo + 1]) * trap_w[k];
                        }
                    }
                    wout[k] = (float)rval;
                    wsum += rval;
                }
                if (wsum > 1e-12) {
                    float inv = (float)(1.0 / wsum);
                    for (int k = 0; k < K_ILS; ++k) wout[k] *= inv;
                } else {
                    ils.bad[b][fp * N_CHAN + ch] = 1;
                }
            }
        }
    }
}

inline bool load_oco_granule(
    const std::string& l1b_path,
    const std::string& met_path,
    const std::string& lite_path,
    const HostPhysicsBundle& B,
    int stride,
    bool qf0_only,
    bool standalone_l1b,
    double lat_min, double lat_max, double lon_min, double lon_max,
    HostGranule& G
) {
    // 1. Optional L2Lite lookup by sounding_id
    std::unordered_map<int64_t, LiteRef> lite_map;
    if (!lite_path.empty()) {
        hid_t fl = s5p_s3::open_h5_readonly(lite_path);
        if (fl >= 0) {
            std::vector<int64_t> sids; std::vector<int32_t> qf, opm;
            std::vector<float> xc, xr, xa, ps, aod, fs, ao2, awc, asc;
            std::vector<hsize_t> d;
            if (h5_read_i64(fl, "sounding_id", sids, d)) {
                h5_read_f32(fl, "xco2", xc, d);
                h5_read_f32(fl, "Retrieval/xco2_raw", xr, d);
                h5_read_f32(fl, "xco2_apriori", xa, d);
                h5_read_f32(fl, "Retrieval/psurf", ps, d);
                h5_read_f32(fl, "Retrieval/aod_total", aod, d);
                h5_read_f32(fl, "Retrieval/fs_rel", fs, d);
                h5_read_f32(fl, "Retrieval/albedo_o2a", ao2, d);
                h5_read_f32(fl, "Retrieval/albedo_wco2", awc, d);
                h5_read_f32(fl, "Retrieval/albedo_sco2", asc, d);
                h5_read_i32(fl, "xco2_quality_flag", qf, d);
                h5_read_i32(fl, "Sounding/operation_mode", opm, d);
                lite_map.reserve(sids.size() * 2);
                for (size_t i = 0; i < sids.size(); ++i) {
                    LiteRef lr{};
                    lr.xco2 = i < xc.size() ? xc[i] : NAN;
                    lr.xco2_raw = i < xr.size() ? xr[i] : lr.xco2;
                    lr.xco2_apriori = i < xa.size() ? xa[i] : 420.0f;
                    lr.psurf = i < ps.size() ? ps[i] : NAN;
                    lr.aod_tot = i < aod.size() ? aod[i] : NAN;
                    lr.fs_rel = i < fs.size() ? fs[i] : 0.0f;
                    lr.alb_o2 = i < ao2.size() ? ao2[i] : NAN;
                    lr.alb_wc = i < awc.size() ? awc[i] : NAN;
                    lr.alb_sc = i < asc.size() ? asc[i] : NAN;
                    lr.qf = i < qf.size() ? qf[i] : 1;
                    lr.op_mode = i < opm.size() ? opm[i] : 0;
                    lite_map[sids[i]] = lr;
                }
                G.has_lite = true;
                printf("[LITE] Indexed %zu NASA L2Lite soundings from %s\n", sids.size(), lite_path.c_str());
            }
            H5Fclose(fl);
        }
    }

    // 2. Open L1BSc & read headers + geometry (supports local paths & zero-disk s3:// / https://!)
    hid_t f1 = s5p_s3::open_h5_readonly(l1b_path);
    if (f1 < 0) { fprintf(stderr, "[ERR] Cannot open L1B %s\n", l1b_path.c_str()); return false; }

    std::vector<double> disp, ils_dl, ils_rr, snr_c;
    std::vector<int32_t> bad_in;
    std::vector<hsize_t> d;
    h5_read_f64(f1, "InstrumentHeader/dispersion_coef_samp", disp, d);
    h5_read_f64(f1, "InstrumentHeader/ils_delta_lambda", ils_dl, d);
    h5_read_f64(f1, "InstrumentHeader/ils_relative_response", ils_rr, d);
    h5_read_i32(f1, "InstrumentHeader/bad_sample_list", bad_in, d);
    h5_read_f64(f1, "InstrumentHeader/snr_coef", snr_c, d);
    build_ils_stencils(B, disp, ils_dl, ils_rr, bad_in, G.ils);

    std::vector<int64_t> sid_all;
    std::vector<double> lat_a, lon_a, alt_a, lf_a, sza_a, vza_a, saa_a, vaa_a, des_a, vobs_a, vsun_a, stokes_a;
    std::vector<double> cont_o2, cont_wc, cont_sc;
    std::vector<int32_t> qflag_a;
    h5_read_i64(f1, "SoundingGeometry/sounding_id", sid_all, d);
    int n_frame = (int)d[0], n_fp = (int)d[1];
    h5_read_f64(f1, "SoundingGeometry/sounding_latitude", lat_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_longitude", lon_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_altitude", alt_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_land_fraction", lf_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_solar_zenith", sza_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_zenith", vza_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_solar_azimuth", saa_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_azimuth", vaa_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_solar_distance", des_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_relative_velocity", vobs_a, d);
    h5_read_f64(f1, "SoundingGeometry/sounding_solar_relative_velocity", vsun_a, d);
    h5_read_i32(f1, "SoundingGeometry/sounding_qual_flag", qflag_a, d);
    h5_read_f64(f1, "FootprintGeometry/footprint_stokes_coefficients", stokes_a, d);
    h5_read_f64(f1, "SoundingMeasurements/rad_continuum_o2", cont_o2, d);
    h5_read_f64(f1, "SoundingMeasurements/rad_continuum_weak_co2", cont_wc, d);
    h5_read_f64(f1, "SoundingMeasurements/rad_continuum_strong_co2", cont_sc, d);

    // 3. Open L2Met & read 72-level GEOS-5 meteorology + 10m wind speed (for Cox-Munk ocean glint!)
    hid_t f2 = s5p_s3::open_h5_readonly(met_path);
    if (f2 < 0) { fprintf(stderr, "[ERR] Cannot open L2Met %s\n", met_path.c_str()); H5Fclose(f1); return false; }
    std::vector<float> ps_met, p72_met, t72_met, q72_met, wind_u, wind_v;
    h5_read_f32(f2, "Meteorology/surface_pressure_met", ps_met, d);
    h5_read_f32(f2, "Meteorology/vector_pressure_levels_met", p72_met, d);
    h5_read_f32(f2, "Meteorology/temperature_profile_met", t72_met, d);
    h5_read_f32(f2, "Meteorology/specific_humidity_profile_met", q72_met, d);
    bool has_wind = h5_read_f32(f2, "Meteorology/windspeed_u_met", wind_u, d)
                 && h5_read_f32(f2, "Meteorology/windspeed_v_met", wind_v, d);
    H5Fclose(f2);

    // 4. Select soundings (either matched to L2Lite QF=0/all or pure-L1B cloud/albedo screen!)
    struct Sel { int fr, fp, flat; int64_t sid; LiteRef lr; };
    std::vector<Sel> sels;
    sels.reserve(16384);

    int tp = 0, fp_s = 0, fn_s = 0;
    for (int fr = 0; fr < n_frame; ++fr) {
        for (int fp = 0; fp < n_fp; ++fp) {
            int idx = fr * n_fp + fp;
            if (qflag_a[idx] != 0) continue;
            double la = lat_a[idx], lo = lon_a[idx];
            if (la < lat_min || la > lat_max || lo < lon_min || lo > lon_max) continue;
            double sza = sza_a[idx], vza = vza_a[idx];
            if (!std::isfinite(sza) || sza > 75.0 || vza > 65.0) continue;

            // Pure-L1B cloud/dark-water pre-screen (supports both clear land AND Cox-Munk ocean glint!)
            double mus = cos(sza * 0.017453292519943295);
            double d_es = des_a[idx] / 149597870700.0;
            double alb_o2_est = (cont_o2[idx] * M_PI * d_es * d_es) / (0.5 * 4.772e21 * std::max(mus, 0.15));
            double alb_sc_est = (cont_sc[idx] * M_PI * d_es * d_es) / (0.5 * 1.071e21 * std::max(mus, 0.15));
            bool is_ocean_s = (lf_a[idx] < 5.0);
            bool l1b_clear = is_ocean_s
                ? (alb_o2_est > 0.025 && alb_o2_est < 10.0 && alb_sc_est > 0.015 && (alb_sc_est / std::max(alb_o2_est, 1e-4)) > 0.22)
                : (alb_o2_est > 0.05 && alb_o2_est < 0.68 && alb_sc_est > 0.025 && (alb_sc_est / std::max(alb_o2_est, 1e-4)) > 0.12);

            auto it = lite_map.find(sid_all[idx]);
            bool in_lite_qf0 = (it != lite_map.end() && it->second.qf == 0);
            if (G.has_lite) {
                if (in_lite_qf0 && l1b_clear) tp++;
                else if (!in_lite_qf0 && l1b_clear) fp_s++;
                else if (in_lite_qf0 && !l1b_clear) fn_s++;
            }

            if (standalone_l1b) {
                if (!l1b_clear) continue;
            } else if (G.has_lite) {
                if (it == lite_map.end()) continue;
                if (qf0_only && it->second.qf != 0) continue;
            } else {
                if (!l1b_clear) continue;
            }

            LiteRef lr{};
            lr.xco2 = NAN; lr.xco2_raw = NAN; lr.xco2_apriori = 420.0f;
            lr.psurf = NAN; lr.aod_tot = NAN; lr.fs_rel = 0.0f;
            lr.alb_o2 = NAN; lr.alb_wc = NAN; lr.alb_sc = NAN; lr.qf = -1; lr.op_mode = 0;
            if (it != lite_map.end()) lr = it->second;
            sels.push_back({fr, fp, idx, sid_all[idx], lr});
        }
    }
    if (G.has_lite && (tp + fn_s) > 0) {
        printf("[L1B-SCREEN] Pure-L1B continuum screen vs NASA L2 QF=0: TP=%d FN=%d (Rec=%.1f%%)\n",
               tp, fn_s, 100.0 * tp / (tp + fn_s));
    }

    // Apply stride
    std::vector<Sel> chosen;
    for (size_t i = 0; i < sels.size(); i += std::max(1, stride)) chosen.push_back(sels[i]);
    G.N = (int)chosen.size();
    printf("[OCO-IO] Selected %d soundings (of %d frames x %d fp, stride=%d, mode=%s)\n",
           G.N, n_frame, n_fp, stride, standalone_l1b ? "STANDALONE-L1B" : (qf0_only ? "L2-QF0" : "L2-ALL"));
    if (G.N == 0) { H5Fclose(f1); return true; }

    // 5. Read the 3 radiance cubes selectively by active frames (super fast!)
    std::vector<std::vector<int>> frame_list(n_frame);
    for (int p = 0; p < G.N; ++p) frame_list[chosen[p].fr].push_back(p);

    G.sounding_id.resize(G.N);
    G.frame_idx.resize(G.N);
    G.fp_idx.resize(G.N);
    G.lat.resize(G.N); G.lon.resize(G.N); G.alt_m.resize(G.N); G.land_frac.resize(G.N);
    G.sin.resize(G.N);
    G.lite.resize(G.N);
    G.rad_obs.assign((size_t)G.N * 3 * N_CHAN, 0.0f);
    G.rad_sig.assign((size_t)G.N * 3 * N_CHAN, 1e30f);

    const char* dnames[3] = {
        "SoundingMeasurements/radiance_o2",
        "SoundingMeasurements/radiance_weak_co2",
        "SoundingMeasurements/radiance_strong_co2"
    };
    for (int b = 0; b < 3; ++b) {
        // Read entire 3D band radiance cube in ONE contiguous HDF5 call (20x faster than per-frame gzip chunk reads!)
        std::vector<float> full_cube;
        std::vector<hsize_t> cd;
        if (!h5_read_f32(f1, dnames[b], full_cube, cd)) {
            fprintf(stderr, "[ERR] Failed reading %s\n", dnames[b]);
            H5Fclose(f1); return false;
        }
        for (int p = 0; p < G.N; ++p) {
            int fr = chosen[p].fr;
            int fp = chosen[p].fp;
            const float* src = &full_cube[((size_t)fr * n_fp + fp) * N_CHAN];
            float* dst_r = &G.rad_obs[((size_t)p * 3 + b) * N_CHAN];
            float* dst_s = &G.rad_sig[((size_t)p * 3 + b) * N_CHAN];
            float rmax = 1e10f;
            for (int c = 30; c < 985; ++c) if (std::isfinite(src[c]) && src[c] > rmax) rmax = src[c];
            for (int c = 0; c < N_CHAN; ++c) {
                float rv = src[c];
                dst_r[c] = rv;
                if (!std::isfinite(rv) || rv <= 0.0f || G.ils.bad[b][fp * N_CHAN + c]) {
                    dst_s[c] = 1e30f;
                } else {
                    // Per-band forward-model spectroscopy noise floor:
                    // NASA ABSCO v5.2 resolves SDV+line-mixing cleanly (~0.25%), whereas open HITRAN Voigt needs wider floor
                    static constexpr double SYS_ABSCO[3]  = { 0.0028, 0.0022, 0.0032 };
                    static constexpr double SYS_HITRAN[3] = { 0.0055, 0.0028, 0.0110 };
                    double c0 = snr_c[((b * 8 + fp) * N_CHAN + c) * 2 + 0];
                    double c1 = snr_c[((b * 8 + fp) * N_CHAN + c) * 2 + 1];
                    double sig_inst = (c0 > 0 && c1 >= 0) ? sqrt(c0 * c0 + c1 * std::max((double)rv, 1e16)) : (0.003 * rmax);
                    double sig_sys  = (B.use_absco ? SYS_ABSCO[b] : SYS_HITRAN[b]) * rmax;
                    dst_s[c] = (float)sqrt(sig_inst * sig_inst + sig_sys * sig_sys);
                }
            }
        }
    }
    H5Fclose(f1);

    // 6. Populate DevSoundingIn & aggregate 72-level GEOS-5 Met -> NLAY=12 uniform pressure layers
    for (int p = 0; p < G.N; ++p) {
        const Sel& s = chosen[p];
        int idx = s.flat;
        G.sounding_id[p] = s.sid;
        G.frame_idx[p] = s.fr;
        G.fp_idx[p] = s.fp;
        G.lat[p] = (float)lat_a[idx];
        G.lon[p] = (float)lon_a[idx];
        G.alt_m[p] = (float)alt_a[idx];
        G.land_frac[p] = (float)lf_a[idx];
        G.lite[p] = s.lr;

        DevSoundingIn& in = G.sin[p];
        in.fp = s.fp;
        in.sza = (float)sza_a[idx];
        in.vza = (float)vza_a[idx];
        in.saa = (float)saa_a[idx];
        in.vaa = (float)vaa_a[idx];
        constexpr double D2R_H = 0.017453292519943295;
        constexpr double C_LIGHT_H = 299792458.0;
        in.mus = (float)std::max(0.15, cos(sza_a[idx] * D2R_H));
        in.muv = (float)std::max(0.15, cos(vza_a[idx] * D2R_H));
        double dphi_h = (vaa_a[idx] - saa_a[idx] - 180.0) * D2R_H;
        in.cos_dphi = (float)cos(dphi_h);
        in.sin_dphi = (float)sin(dphi_h);
        in.d_es = (float)(des_a[idx] / 149597870700.0);
        in.v_obs = (float)vobs_a[idx];
        in.v_sun = (float)vsun_a[idx];
        in.beta_sun = (float)(vsun_a[idx] / C_LIGHT_H);
        for (int b = 0; b < 3; ++b) {
            double nu_mid = B.nu0[b] + 0.5 * B.n_nu[b] * B.dnu[b];
            in.dopp_shift[b] = (float)(-nu_mid * (vobs_a[idx] / C_LIGHT_H) / B.dnu[b]);
        }
        in.land_frac = (float)lf_a[idx];
        in.wind_speed = (has_wind && (size_t)idx < wind_u.size() && std::isfinite(wind_u[idx]) && std::isfinite(wind_v[idx]))
            ? hypotf(wind_u[idx], wind_v[idx]) : 6.0f;
        for (int b = 0; b < 3; ++b) {
            for (int k = 0; k < 3; ++k) {
                in.stokes[b][k] = (float)stokes_a[((size_t)idx * 3 + b) * 4 + k];
            }
        }
        float ps_pa = ps_met[idx];
        in.ps_met_hpa = ps_pa * 0.01f;
        const float* p72 = &p72_met[(size_t)idx * 72];
        const float* t72 = &t72_met[(size_t)idx * 72];
        const float* q72 = &q72_met[(size_t)idx * 72];
        for (int l = 0; l < NLAY; ++l) {
            float pm = ps_pa * ((l + 0.5f) / (float)NLAY);
            // Interpolate pm in p72[0..71]
            int k0 = 0;
            while (k0 < 70 && p72[k0 + 1] < pm) ++k0;
            float f = (pm - p72[k0]) / std::max(p72[k0 + 1] - p72[k0], 1e-3f);
            f = std::max(0.0f, std::min(1.0f, f));
            in.t_lay[l] = (1.0f - f) * t72[k0] + f * t72[k0 + 1];
            in.q_lay[l] = std::max(1e-7f, (1.0f - f) * q72[k0] + f * q72[k0 + 1]);
        }
        in.sig_fac[0] = 1.0f; in.sig_fac[1] = 1.0f; in.sig_fac[2] = 1.0f;
    }
    return true;
}

struct Co2OutHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t N_total;
    uint32_t has_lite;
    float elapsed_gpu_s;
    float elapsed_wall_s;
    float throughput_s_s;
    float reserved[5];
};

struct Co2SoundingResult {
    int64_t sounding_id;
    int32_t frame, fp, n_iter, converged;
    float lat, lon, alt_m, sza, vza, saa, vaa;
    // Retrieved full-physics state
    float xco2_raw;    // direct physics XCO2 [ppm]
    float co2_grad;    // vertical CO2 gradient [ppm]
    float psurf_hpa;   // retrieved surface pressure [hPa]
    float psurf_prior; // L2Met prior surface pressure [hPa]
    float d_temp_k;    // retrieved temperature shift [K]
    float h2o_scale;   // retrieved H2O scale factor
    float aod_dust, p_dust, aod_sulf, aod_ice, aod_tot;
    float sif_rel;     // retrieved O2-A SIF relative to continuum
    float alb_o2, alb_wc, alb_sc;
    float rms_o2_pct, rms_wc_pct, rms_sc_pct;
    // Paired NASA L2Lite reference (validation ONLY)
    float l2_xco2, l2_xco2_raw, l2_xco2_apriori, l2_psurf, l2_aod_tot, l2_fs_rel;
    float l2_alb_o2, l2_alb_wc, l2_alb_sc;
    int32_t l2_qf, l2_op_mode;
};

inline bool write_co2out(const std::string& path, const Co2OutHeader& hdr,
                         const std::vector<Co2SoundingResult>& res) {
    FILE* f = fopen(path.c_str(), "wb");
    if (!f) { fprintf(stderr, "[ERR] Cannot write %s\n", path.c_str()); return false; }
    fwrite(&hdr, sizeof(hdr), 1, f);
    if (!res.empty()) fwrite(res.data(), sizeof(Co2SoundingResult), res.size(), f);
    fclose(f);
    printf("[OUT] Wrote %s (%zu soundings, %.2f MB)\n",
           path.c_str(), res.size(), (sizeof(hdr) + res.size() * sizeof(Co2SoundingResult)) / 1e6);
    return true;
}

} // namespace co2gpu
