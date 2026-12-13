#!/usr/bin/env python3
"""
export_web_data.py — Export compact JSON data (< 400 KB) for the zero-dependency
interactive co2-gpu Los Angeles CO2 Plume & 3-Band Spectrometer Explorer (web/index.html).
"""
import glob
import json
import os
import struct
import numpy as np
from validate_co2 import load_co2out, compute_lamont_3band_fit, h5_read


def pack_scene(arr, max_pts=None):
    if max_pts and len(arr) > max_pts:
        idx = np.linspace(0, len(arr) - 1, max_pts, dtype=int)
        arr = arr[idx]
    med_g = float(np.median(arr["xco2_raw"]))
    med_l = float(np.median(arr["l2_xco2"]))
    # Compact columnar arrays rounded to save bytes
    return {
        "n": int(len(arr)),
        "med_gpu": round(med_g, 2),
        "med_l2": round(med_l, 2),
        "lat": [round(float(v), 4) for v in arr["lat"]],
        "lon": [round(float(v), 4) for v in arr["lon"]],
        "x_gpu": [round(float(v), 2) for v in arr["xco2_raw"]],
        "x_l2": [round(float(v), 2) for v in arr["l2_xco2"]],
        "dp": [round(float(v), 2) for v in (arr["psurf"] - arr["ps_prior"])],
        "alb_o2": [round(float(v), 3) for v in arr["alb_o2"]],
        "alb_wc": [round(float(v), 3) for v in arr["alb_wc"]],
        "alb_sc": [round(float(v), 3) for v in arr["alb_sc"]],
        "aod": [round(float(v), 3) for v in arr["aod_tot"]],
        "rms_wc": [round(float(v), 2) for v in arr["rms_wc"]],
    }


def main():
    os.makedirs("web/data", exist_ok=True)
    m_la, a_la = load_co2out("out/oco3_la_sam_midday.co2out")
    m_ae, a_ae = load_co2out("out/oco2_africa_europe_57642.co2out")
    m_lm, a_lm = load_co2out("out/oco2_lamont_tg.co2out")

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
            "engine": "co2-gpu (RTX 2070, 3-Band Polarized HITRAN2020/2024 + ACOS LSI + FP64 LM-OE)",
            "tccon_lamont_na": {"mean": 428.51, "sd": 1.40, "gpu": 429.28, "l2": 427.94},
            "tccon_lamont_tg": {"mean": 427.39, "sd": 0.39, "gpu": 430.27, "l2": 426.51},
            "tccon_parkfalls": {"mean": 429.30, "sd": 0.68, "gpu": 430.80, "l2": 426.44},
        },
        "scenes": {
            "la_sam": {
                "title": "OCO-3 ISS Midday Los Angeles Basin SAM (2024-07-31)",
                "subtitle": "865 QF=0 soundings • 0.86 s GPU (1,009 soundings/s) • Transect r = 0.805 • WCO₂ Albedo r = 0.9988",
                "gpu_s": round(m_la["gpu_s"], 2), "tput": round(m_la["tput"], 1),
                "r": round(float(np.corrcoef(a_la["xco2_raw"], a_la["l2_xco2"])[0, 1]), 4),
                "bias": round(float((a_la["xco2_raw"] - a_la["l2_xco2"]).mean()), 2),
                "sd": round(float((a_la["xco2_raw"] - a_la["l2_xco2"]).std()), 2),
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
                "subtitle": "3,268 QF=0 soundings • 3.48 s GPU (939 soundings/s) • r = 0.7269 • Bias = -0.41 ppm • Albedo r = 0.9997",
                "gpu_s": round(m_ae["gpu_s"], 2), "tput": round(m_ae["tput"], 1),
                "r": round(float(np.corrcoef(a_ae["xco2_raw"], a_ae["l2_xco2"])[0, 1]), 4),
                "bias": round(float((a_ae["xco2_raw"] - a_ae["l2_xco2"]).mean()), 2),
                "sd": round(float((a_ae["xco2_raw"] - a_ae["l2_xco2"]).std()), 2),
                "landmarks": [
                    {"name": "Namibia / S. Africa", "lon": 17.0, "lat": -22.5},
                    {"name": "Central Europe", "lon": 12.5, "lat": 47.5},
                    {"name": "Scandinavia", "lon": 14.0, "lat": 59.0},
                ],
                "data": pack_scene(a_ae, max_pts=1800),
            },
            "lamont_tg": {
                "title": "OCO-2 Lamont, OK TCCON Target Mode 58345 (2025-06-20)",
                "subtitle": "1,430 QF=0 soundings • 1.37 s GPU (1,043 soundings/s) • SD = 1.56 ppm • ΔPsurf = +0.07 hPa",
                "gpu_s": round(m_lm["gpu_s"], 2), "tput": round(m_lm["tput"], 1),
                "r": round(float(np.corrcoef(a_lm["xco2_raw"], a_lm["l2_xco2"])[0, 1]), 4),
                "bias": round(float((a_lm["xco2_raw"] - a_lm["l2_xco2"]).mean()), 2),
                "sd": round(float((a_lm["xco2_raw"] - a_lm["l2_xco2"]).std()), 2),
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
