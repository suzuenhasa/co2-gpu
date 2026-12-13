#!/usr/bin/env python3
"""
build_absco_bundle.py — Build the official NASA OCO2_L2_ABSCO v5.2 3-band
Speed-Dependent Voigt + Line-Mixing + O2-CIA physics bundle
(cache/co2_physics_bundle_absco52.bin) for co2-gpu.

Uses official NASA GES DISC OCO2_L2_ABSCO.5.2 tables:
  - data/absco/o2_v52.hdf  (Drouin et al. SDV + Line Mixing + O2-air CIA)
  - data/absco/co2_v52.hdf (WCO2 1.61 um & SCO2 2.06 um SDV + Line Mixing)
  - data/absco/h2o_v52.hdf (H2O across all 3 OCO-2/OCO-3 bands)
plus HITRAN2020 CH4 (WCO2 trace absorber), LASP TSIS-1 HSRS solar spectrum,
and 3-mode Bohren-Huffman Mie aerosol/cirrus optics.
"""
import os
import struct
import time
import h5py
import numpy as np
from build_co2_bundle import (
    BUNDLE_MAGIC, P_GRID_HPA, T_REF_P, DT_OFFSETS, BAND_SPECS,
    parse_hitran_par, compute_voigt_lut, load_solar_photon,
    build_aerosol_modes_3band, run_closure_check,
)


def sample_absco_table(hdf_path, dset_name, nu_target, b_vmr_idx=0, tag=""):
    """
    Interpolate an official NASA ABSCO v5.2 HDF5 table [64 P, 17 T, 3 H2O, N_nu_absco]
    bilinearly in (log P, T) and linearly in wavenumber onto [NP=16, NT=5, len(nu_target)]
    in exact cm^2/molecule units!
    """
    t0 = time.time()
    NP, NT, Nnu = len(P_GRID_HPA), len(DT_OFFSETS), len(nu_target)
    out = np.zeros((NP, NT, Nnu), dtype=np.float32)

    with h5py.File(hdf_path, "r") as f:
        p_pa = f["Pressure"][:].astype(np.float64)         # [64] Pa (ascending)
        t_tab = f["Temperature"][:].astype(np.float64)      # [64, 17] K
        nu_all = f["Wavenumber"][:].astype(np.float64)      # [N_all] cm^-1
        ds = f[dset_name]

        # Select contiguous slice covering [nu_target[0]-0.1, nu_target[-1]+0.1]
        m_nu = (nu_all >= nu_target[0] - 0.15) & (nu_all <= nu_target[-1] + 0.15)
        idx_nu = np.where(m_nu)[0]
        if len(idx_nu) < 10:
            raise RuntimeError(f"ABSCO {hdf_path} has no wavenumber coverage for [{nu_target[0]}, {nu_target[-1]}]")
        i0, i1 = int(idx_nu[0]), int(idx_nu[-1]) + 1
        nu_sub = nu_all[i0:i1]
        # Verify strictly increasing
        order = np.argsort(nu_sub)
        nu_sub = nu_sub[order]

        # Precompute wavenumber interpolation indices & weights (nu_sub -> nu_target)
        pos = np.clip(np.searchsorted(nu_sub, nu_target) - 1, 0, len(nu_sub) - 2)
        fw = np.clip((nu_target - nu_sub[pos]) / np.maximum(nu_sub[pos + 1] - nu_sub[pos], 1e-12), 0.0, 1.0)
        pos0 = order[pos]
        pos1 = order[pos + 1]

        log_p_tab = np.log(np.maximum(p_pa, 1e-3))

        # Cache read pressure slabs [17, i1-i0] so each ABSCO pressure level is read at most once
        slab_cache = {}
        def get_slab(ip_a):
            if ip_a not in slab_cache:
                if ds.ndim == 4:
                    # Slight realistic H2O broadening mix (~0.5% VMR = 1/6 of index 1 if available)
                    s0 = ds[ip_a, :, 0, i0:i1].astype(np.float64)
                    if ds.shape[2] > 1 and b_vmr_idx > 0:
                        s1 = ds[ip_a, :, 1, i0:i1].astype(np.float64)
                        slab_cache[ip_a] = (1.0 - b_vmr_idx) * s0 + b_vmr_idx * s1
                    else:
                        slab_cache[ip_a] = s0
                else:
                    slab_cache[ip_a] = ds[ip_a, :, i0:i1].astype(np.float64)
            return slab_cache[ip_a]

        def interp_at_p(ip_a, T_K):
            sl = get_slab(ip_a)
            t_row = t_tab[ip_a]
            it = int(np.clip(np.searchsorted(t_row, T_K) - 1, 0, len(t_row) - 2))
            ft = float(np.clip((T_K - t_row[it]) / max(t_row[it + 1] - t_row[it], 1e-6), 0.0, 1.0))
            row_nu = (1.0 - ft) * sl[it] + ft * sl[it + 1]
            return (1.0 - fw) * row_nu[pos0] + fw * row_nu[pos1]

        for ip, p_hpa in enumerate(P_GRID_HPA):
            p_target_pa = p_hpa * 100.0
            lp = np.log(p_target_pa)
            ip0 = int(np.clip(np.searchsorted(log_p_tab, lp) - 1, 0, len(p_pa) - 2))
            fp = float(np.clip((lp - log_p_tab[ip0]) / max(log_p_tab[ip0 + 1] - log_p_tab[ip0], 1e-9), 0.0, 1.0))
            for it, dt in enumerate(DT_OFFSETS):
                T = max(160.0, float(T_REF_P[ip] + dt))
                v0 = interp_at_p(ip0, T)
                v1 = interp_at_p(ip0 + 1, T)
                # Interpolate linearly in pressure across closely spaced ABSCO 64-level grid
                out[ip, it] = np.maximum(0.0, (1.0 - fp) * v0 + fp * v1).astype(np.float32)

    print(f"  [ABSCO] {tag:10s} ({hdf_path} -> {Nnu} pts) done in {time.time()-t0:.2f}s | max_sigma={out.max():.3e}")
    return out


def main():
    t_all = time.time()
    print("[ABSCO-BUNDLE] Building official NASA OCO2_L2_ABSCO v5.2 + TSIS-1 HSRS + 3-Stokes Mie bundle ...")
    nu_grids = []
    for bname, nu0, nu1, dnu, wlc, tray in BAND_SPECS:
        n = int(round((nu1 - nu0) / dnu)) + 1
        nu_grids.append(nu0 + np.arange(n, dtype=np.float64) * dnu)
        print(f"  Grid {bname:4s}: [{nu0:.1f} .. {nu_grids[-1][-1]:.3f}] cm^-1, dnu={dnu}, N_nu={n}")

    # Inspect H2O dataset name inside h2o_v52.hdf
    with h5py.File("data/absco/h2o_v52.hdf", "r") as fh:
        h2o_dset = [k for k in fh.keys() if "Absorption" in k][0]
        print(f"  H2O ABSCO dataset: {h2o_dset}, shape={fh[h2o_dset].shape}")

    sigmas = {}
    # Note: O2 ABSCO v5.2 already embeds exact O2-air CIA (Drouin et al. 2017)!
    # Use ~0.5% H2O foreign broadening weight (b_vmr_idx = 0.005/0.03 = 0.167) for realistic troposphere
    sigmas["o2_o2a"]   = sample_absco_table("data/absco/o2_v52.hdf",  "Gas_07_Absorption", nu_grids[0], b_vmr_idx=0.167, tag="o2_o2a")
    sigmas["h2o_o2a"]  = sample_absco_table("data/absco/h2o_v52.hdf", h2o_dset,            nu_grids[0], b_vmr_idx=0.167, tag="h2o_o2a")
    sigmas["co2_wco2"] = sample_absco_table("data/absco/co2_v52.hdf", "Gas_02_Absorption", nu_grids[1], b_vmr_idx=0.167, tag="co2_wco2")
    sigmas["h2o_wco2"] = sample_absco_table("data/absco/h2o_v52.hdf", h2o_dset,            nu_grids[1], b_vmr_idx=0.167, tag="h2o_wco2")
    sigmas["co2_sco2"] = sample_absco_table("data/absco/co2_v52.hdf", "Gas_02_Absorption", nu_grids[2], b_vmr_idx=0.167, tag="co2_sco2")
    sigmas["h2o_sco2"] = sample_absco_table("data/absco/h2o_v52.hdf", h2o_dset,            nu_grids[2], b_vmr_idx=0.167, tag="h2o_sco2")

    # Trace CH4 in WCO2 from HITRAN2020 (or reuse from existing bundle if present!)
    ch4_lines = parse_hitran_par("data/hitran/ch4_wco2.par", nu_grids[1][0], nu_grids[1][-1])
    sigmas["ch4_wco2"] = compute_voigt_lut(ch4_lines, nu_grids[1], 6)

    # Zero separate CIA array because O2 ABSCO v5.2 ALREADY includes exact O2-air CIA!
    cia_o2 = np.zeros(len(nu_grids[0]), dtype=np.float32)

    # TSIS-1 HSRS Solar photon irradiance
    solars = [
        load_solar_photon("data/solar/tsis1_hsrs_o2a.csv",  nu_grids[0]),
        load_solar_photon("data/solar/tsis1_hsrs_wco2.csv", nu_grids[1]),
        load_solar_photon("data/solar/tsis1_hsrs_sco2.csv", nu_grids[2]),
    ]

    # 3-band Mie aerosol + cirrus optics
    ext_m, ssa_m, chi_m = build_aerosol_modes_3band()

    os.makedirs("cache", exist_ok=True)
    out_path = "cache/co2_physics_bundle_absco52.bin"
    with open(out_path, "wb") as f:
        # hdr[9] = 1 -> use_absco = 1 (exact ABSCO v5.2, C_O2_ABSCO = 1.000!)
        f.write(struct.pack(
            "<12I", BUNDLE_MAGIC, 1, len(P_GRID_HPA), len(DT_OFFSETS),
            len(nu_grids[0]), len(nu_grids[1]), len(nu_grids[2]), 3, 12, 1, 0, 0
        ))
        P_GRID_HPA.astype(np.float32).tofile(f)
        T_REF_P.astype(np.float32).tofile(f)
        DT_OFFSETS.astype(np.float32).tofile(f)
        for b in range(3):
            np.array([nu_grids[b][0], nu_grids[b][1] - nu_grids[b][0], BAND_SPECS[b][4], BAND_SPECS[b][5]], dtype=np.float64).tofile(f)
        for b in range(3):
            solars[b].astype(np.float32).tofile(f)
        cia_o2.astype(np.float32).tofile(f)
        for key in ["o2_o2a", "h2o_o2a", "co2_wco2", "h2o_wco2", "ch4_wco2", "co2_sco2", "h2o_sco2"]:
            sigmas[key].astype(np.float32).tofile(f)
        ext_m.tofile(f)
        ssa_m.tofile(f)
        chi_m.tofile(f)

    print(f"[ABSCO-BUNDLE] Saved {out_path} ({os.path.getsize(out_path)/1e6:.2f} MB) in {time.time()-t_all:.1f}s")
    run_closure_check(nu_grids, sigmas, cia_o2, solars)


if __name__ == "__main__":
    main()
