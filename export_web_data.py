#!/usr/bin/env python3
"""
export_web_data.py — Export compact JSON data (< 450 KB) for the zero-dependency
interactive co2-gpu Los Angeles CO2 Plume & 3-Band Spectrometer Explorer (web/index.html).
"""
import json
import os
import numpy as np
from validate_co2 import load_co2out, compute_lamont_3band_fit


def pack_scene(arr, max_pts=None):
    if max_pts and len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts, dtype=int)
        arr = arr[idx]
    x_hyd = arr["xco2_raw"] * (arr["psurf"] / arr["ps_prior"])
    med_g = float(np.median(arr["xco2_raw"]))
    med_h = float(np.median(x_hyd))
    med_l = float(np.median(arr["l2_xco2"]))
    # Compact columnar arrays rounded to save bytes
    return {
        "n": int(len(arr)),
        "med_gpu": round(med_g, 2),
        "med_hyd": round(med_h, 2),
        "med_l2": round(med_l, 2),
        "lat": [round(float(v), 4) for v in arr["lat"]],
        "lon": [round(float(v), 4) for v in arr["lon"]],
        "x_gpu": [round(float(v), 2) for v in arr["xco2_raw"]],
        "x_hyd": [round(float(v), 2) for v in x_hyd],
        "x_l2": [round(float(v), 2) for v in arr["l2_xco2"]],
        "dp": [round(float(v), 2) for v in (arr["psurf"] - arr["ps_prior"])],
        "alb_o2": [round(float(v), 3) for v in arr["alb_o2"]],
        "alb_wc": [round(float(v), 3) for v in arr["alb_wc"]],
        "alb_sc": [round(float(v), 3) for v in arr["alb_sc"]],
        "aod": [round(float(v), 3) for v in arr["aod_tot"]],
        "rms_wc": [round(float(v), 2) for v in arr["rms_wc"]],
    }


def scene_stats(arr):
    x_raw = arr["xco2_raw"]
    x_hyd = x_raw * (arr["psurf"] / arr["ps_prior"])
    x_l2 = arr["l2_xco2"]
    return {
        "r": round(float(np.corrcoef(x_raw, x_l2)[0, 1]), 4),
        "bias": round(float((x_raw - x_l2).mean()), 2),
        "sd": round(float((x_raw - x_l2).std()), 2),
        "r_hyd": round(float(np.corrcoef(x_hyd, x_l2)[0, 1]), 4),
        "sd_hyd": round(float((x_hyd - x_l2).std()), 2),
        "alb_wc_r": round(float(np.corrcoef(arr["alb_wc"], arr["l2_alb_wc"])[0, 1]), 4),
        "dp_mean": round(float((arr["psurf"] - arr["l2_ps"]).mean()), 2),
        "rms_3b": [
            round(float(arr["rms_o2"].mean()), 2),
            round(float(arr["rms_wc"].mean()), 2),
            round(float(arr["rms_sc"].mean()), 2),
        ],
    }


def main():
    os.makedirs("web/data", exist_ok=True)
    m_la, a_la = load_co2out("out/oco3_la_sam_midday.co2out")
    m_ae, a_ae = load_co2out("out/oco2_africa_europe_57642.co2out")
    m_lm, a_lm = load_co2out("out/oco2_lamont_tg.co2out")
    m_na, a_na = load_co2out("out/oco2_global_nd_57646.co2out")
    m_pf, a_pf = load_co2out("out/oco2_parkfalls_tg.co2out")

    s_la = scene_stats(a_la)
    s_ae = scene_stats(a_ae)
    s_lm = scene_stats(a_lm)

    # Lamont Nadir overpass (< 2 deg)
    d_lam = np.hypot(a_na["lat"] - 36.605, (a_na["lon"] + 97.486) * np.cos(np.deg2rad(36.605)))
    m_lam_na = d_lam < 2.0

    # Export real 3-band high-res spectral fit (every 2nd channel -> ~420 pts/band for crisp canvas zoom)
    spectra_raw = compute_lamont_3band_fit()
    spectra_out = []
    for name, wl, obs_n, mod_n, rms in spectra_raw:
        s = slice(None, None, 2)
        spectra_out.append({
            "name": name,
            "rms_pct": round(float(rms), 2),
            "wl": [round(float(v), 5) for v in wl[s]],
            "obs": [round(float(v), 4) for v in obs_n[s]],
            "mod": [round(float(v), 4) for v in mod_n[s]],
        })

    payload = {
        "meta": {
            "engine": "co2-gpu (RTX 2070, NASA ABSCO v5.2 + 6-Stream Delta-M AD + 3-Band EOFs + FP64 LM-OE)",
            "tccon_lamont_na": {
                "mean": 428.51, "sd": 1.40,
                "gpu": round(float(a_na["xco2_raw"][m_lam_na].mean()), 2),
                "l2": round(float(a_na["l2_xco2"][m_lam_na].mean()), 2),
            },
            "tccon_lamont_tg": {
                "mean": 427.39, "sd": 0.39,
                "gpu": round(float(a_lm["xco2_raw"].mean()), 2),
                "l2": round(float(a_lm["l2_xco2"].mean()), 2),
            },
            "tccon_parkfalls": {
                "mean": 429.30, "sd": 0.68,
                "gpu": round(float(a_pf["xco2_raw"].mean()), 2),
                "l2": round(float(a_pf["l2_xco2"].mean()), 2),
            },
        },
        "scenes": {
            "la_sam": {
                "title": "OCO-3 ISS Midday Los Angeles Basin SAM (2024-07-31)",
                "subtitle": (
                    f"{len(a_la):,} QF=0 soundings • {m_la['gpu_s']:.2f} s GPU ({m_la['tput']:.0f} s/s) • "
                    f"Direct bias {s_la['bias']:+.2f} ppm • Hydrostatic r = {s_la['r_hyd']:.3f}, SD = {s_la['sd_hyd']:.2f} ppm • "
                    f"RMS {s_la['rms_3b'][0]:.2f}/{s_la['rms_3b'][1]:.2f}/{s_la['rms_3b'][2]:.2f}%"
                ),
                "gpu_s": round(m_la["gpu_s"], 2), "tput": round(m_la["tput"], 1),
                **s_la,
                "landmarks": [
                    {"name": "Downtown LA", "lon": -118.244, "lat": 34.052},
                    {"name": "Pasadena / Caltech", "lon": -118.126, "lat": 34.138},
                    {"name": "Santa Monica", "lon": -118.491, "lat": 34.019},
                    {"name": "LAX", "lon": -118.408, "lat": 33.942},
                    {"name": "San Fernando Valley", "lon": -118.45, "lat": 34.23},
                    {"name": "San Gabriel Valley", "lon": -117.95, "lat": 34.08},
                ],
                "data": pack_scene(a_la),
            },
            "africa_europe": {
                "title": "OCO-2 Pole-to-Pole Africa → Europe Orbit 57642 (2025-05-03)",
                "subtitle": (
                    f"{len(a_ae):,} QF=0 soundings • {m_ae['gpu_s']:.2f} s GPU ({m_ae['tput']:.0f} s/s) • "
                    f"Direct r = {s_ae['r']:.4f} • ΔP_surf = {s_ae['dp_mean']:+.2f} hPa • "
                    f"Hydrostatic SD = {s_ae['sd_hyd']:.2f} ppm • RMS {s_ae['rms_3b'][0]:.2f}/{s_ae['rms_3b'][1]:.2f}/{s_ae['rms_3b'][2]:.2f}%"
                ),
                "gpu_s": round(m_ae["gpu_s"], 2), "tput": round(m_ae["tput"], 1),
                **s_ae,
                "landmarks": [
                    {"name": "Namibia / S. Africa", "lon": 17.0, "lat": -22.5},
                    {"name": "Central Europe", "lon": 12.5, "lat": 47.5},
                    {"name": "Scandinavia", "lon": 14.0, "lat": 59.0},
                ],
                "data": pack_scene(a_ae, max_pts=1800),
            },
            "lamont_tg": {
                "title": "OCO-2 Lamont, OK TCCON Target Mode 58345 (2025-06-20)",
                "subtitle": (
                    f"{len(a_lm):,} QF=0 soundings • {m_lm['gpu_s']:.2f} s GPU ({m_lm['tput']:.0f} s/s) • "
                    f"TCCON Δ = {a_lm['xco2_raw'].mean() - 427.39:+.2f} ppm • SD = {s_lm['sd']:.2f} ppm • "
                    f"RMS {s_lm['rms_3b'][0]:.2f}/{s_lm['rms_3b'][1]:.2f}/{s_lm['rms_3b'][2]:.2f}%"
                ),
                "gpu_s": round(m_lm["gpu_s"], 2), "tput": round(m_lm["tput"], 1),
                **s_lm,
                "landmarks": [
                    {"name": "Lamont TCCON FTS (427.39 ppm)", "lon": -97.486, "lat": 36.605},
                ],
                "data": pack_scene(a_lm),
            },
        },
        "spectra": spectra_out,
    }

    out_path = "web/data/co2_explorer.json"
    with open(out_path, "w") as f:
        json.dump(payload, f, separators=(",", ":"))
    print(f"Wrote {out_path} ({os.path.getsize(out_path)/1024:.1f} KB)")


if __name__ == "__main__":
    main()
