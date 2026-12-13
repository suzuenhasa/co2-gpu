#!/usr/bin/env python3
"""
fetch_oco.py — Download real NASA OCO-2 (v11.2r) & OCO-3 (v11r) L1BSc, L2Met,
L2Std, and L2Lite granules from NASA GES DISC using ~/.earthdata_token.
"""
import ctypes
import json
import os
import sys
import urllib.parse
import urllib.request
import numpy as np

TOKEN = open(os.path.expanduser("~/.earthdata_token")).read().strip()


class AuthRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new_req = super().redirect_request(req, fp, code, msg, headers, newurl)
        if any(h in newurl for h in ["nasa.gov", "earthdata", "gesdisc"]):
            new_req.add_header("Authorization", f"Bearer {TOKEN}")
        else:
            new_req.headers.pop("Authorization", None)
        return new_req


OPENER = urllib.request.build_opener(AuthRedirect())


def cmr_granules(short_name, ver, temporal=None, bbox=None, pattern=None, page_size=25):
    q = {"short_name": short_name, "version": ver, "page_size": page_size}
    if temporal:
        q["temporal"] = temporal
    if bbox:
        q["bounding_box"] = bbox
    if pattern:
        q["producer_granule_id"] = pattern
        q["options[producer_granule_id][pattern]"] = "true"
    url = "https://cmr.earthdata.nasa.gov/search/granules.json?" + urllib.parse.urlencode(q)
    with urllib.request.urlopen(url, timeout=20) as r:
        entries = json.loads(r.read().decode())["feed"]["entry"]
    out = []
    for e in entries:
        href = next(
            (l["href"] for l in e.get("links", [])
             if l.get("rel", "").endswith("/data#") and (l["href"].endswith(".h5") or l["href"].endswith(".nc4"))),
            "",
        )
        if href:
            out.append({
                "title": e.get("title", ""),
                "name": os.path.basename(href),
                "size_mb": float(e.get("granule_size", 0)),
                "time": e.get("time_start", ""),
                "url": href,
            })
    return out


def download(url, dst):
    if os.path.exists(dst) and os.path.getsize(dst) > 10000:
        print(f"  [SKIP] {dst} ({os.path.getsize(dst)/1e6:.1f} MB)")
        return dst
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp = dst + ".part"
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {TOKEN}"})
    with OPENER.open(req, timeout=180) as r, open(tmp, "wb") as f:
        tot = int(r.headers.get("Content-Length", 0))
        got = 0
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            f.write(b)
            got += len(b)
            if tot > 0 and got % (32 << 20) < (1 << 20):
                print(f"\r  [DL] {os.path.basename(dst)}: {got/1e6:.1f} / {tot/1e6:.1f} MB ({100*got/tot:.0f}%)", end="", flush=True)
    os.replace(tmp, dst)
    print(f"\r  [OK] {dst} ({os.path.getsize(dst)/1e6:.1f} MB)                ")
    return dst


def fetch_oco2_orbit(tag, orbit_code, date_yymmdd, mode_code):
    """Fetch paired OCO-2 v11.2r L1BSc, L2Met, L2Std, and daily L2Lite."""
    print(f"\n=== Fetching OCO-2 {tag} (orbit {orbit_code}, {date_yymmdd}, {mode_code}) ===")
    out_dir = f"data/oco2_{tag}"
    specs = [
        ("OCO2_L1B_Science", "11.2r", f"oco2_L1bSc{mode_code}_{orbit_code}_{date_yymmdd}_*"),
        ("OCO2_L2_Met",      "11.2r", f"oco2_L2Met{mode_code}_{orbit_code}_{date_yymmdd}_*"),
        ("OCO2_L2_Standard", "11.2r", f"oco2_L2Std{mode_code}_{orbit_code}_{date_yymmdd}_*"),
        ("OCO2_L2_Lite_FP",  "11.2r", f"oco2_LtCO2_{date_yymmdd}_*"),
    ]
    for col, ver, pat in specs:
        res = cmr_granules(col, ver, pattern=pat)
        if not res:
            print(f"  [WARN] No granule found for {col} {pat}")
            continue
        g = res[0]
        download(g["url"], os.path.join(out_dir, g["name"]))


def find_and_fetch_best_la_sam():
    """Scan OCO-3 v11r Lite files in Jul-Aug 2024 for the clearest 2D Los Angeles Basin SAM."""
    print("\n=== Scanning OCO-3 v11r Lite files for cleanest 2D Los Angeles Basin SAM ===")
    lites = cmr_granules(
        "OCO3_L2_Lite_FP", "11r",
        temporal="2024-07-16T00:00:00Z,2024-08-25T23:59:59Z",
        bbox="-118.8,33.5,-117.0,34.5",
        page_size=20,
    )
    lib = ctypes.CDLL("/home/suzunik/anaconda3/lib/libhdf5.so")
    lib.H5open()
    lib.H5Fopen.restype = ctypes.c_int64; lib.H5Fopen.argtypes = [ctypes.c_char_p, ctypes.c_uint, ctypes.c_int64]
    lib.H5Dopen2.restype = ctypes.c_int64; lib.H5Dopen2.argtypes = [ctypes.c_int64, ctypes.c_char_p, ctypes.c_int64]
    lib.H5Dget_space.restype = ctypes.c_int64; lib.H5Dget_space.argtypes = [ctypes.c_int64]
    lib.H5Sget_simple_extent_dims.restype = ctypes.c_int; lib.H5Sget_simple_extent_dims.argtypes = [ctypes.c_int64, ctypes.POINTER(ctypes.c_uint64), ctypes.c_void_p]
    lib.H5Dread.restype = ctypes.c_int; lib.H5Dread.argtypes = [ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    lib.H5Sclose.argtypes = [ctypes.c_int64]; lib.H5Dclose.argtypes = [ctypes.c_int64]; lib.H5Fclose.argtypes = [ctypes.c_int64]
    H5T_F32 = ctypes.c_int64.in_dll(lib, "H5T_NATIVE_FLOAT_g").value
    H5T_I32 = ctypes.c_int64.in_dll(lib, "H5T_NATIVE_INT_g").value

    def rd(fid, name, h5t, dt):
        did = lib.H5Dopen2(fid, name.encode(), 0)
        sid = lib.H5Dget_space(did); dims = (ctypes.c_uint64 * 1)()
        lib.H5Sget_simple_extent_dims(sid, dims, None)
        a = np.empty(dims[0], dtype=dt)
        lib.H5Dread(did, h5t, 0, 0, 0, a.ctypes.data_as(ctypes.c_void_p))
        lib.H5Sclose(sid); lib.H5Dclose(did)
        return a

    best = None
    for g in lites[:8]:
        fn = download(g["url"], os.path.join("data/lite_scan", g["name"]))
        fid = lib.H5Fopen(fn.encode(), 0, 0)
        lat = rd(fid, "latitude", H5T_F32, np.float32)
        lon = rd(fid, "longitude", H5T_F32, np.float32)
        xco2 = rd(fid, "xco2", H5T_F32, np.float32)
        qf = rd(fid, "xco2_quality_flag", H5T_I32, np.int32)
        mode = rd(fid, "Sounding/operation_mode", H5T_I32, np.int32)
        orb = rd(fid, "Sounding/orbit", H5T_I32, np.int32)
        lib.H5Fclose(fid)
        m = (lat > 33.4) & (lat < 34.5) & (lon > -118.8) & (lon < -116.8) & (mode == 4)
        m0 = m & (qf == 0)
        n0 = int(np.sum(m0))
        if n0 > 100:
            orbs, cnts = np.unique(orb[m0], return_counts=True)
            best_orb = int(orbs[np.argmax(cnts)])
            p10, p50, p90 = np.percentile(xco2[m0], [10, 50, 90])
            print(f"  [SAM HIT] {g['name']}: N_QF0={n0} orbit={best_orb} XCO2 p10/50/90={p10:.1f}/{p50:.1f}/{p90:.1f} ppm (span {p90-p10:.1f} ppm!)")
            if best is None or n0 > best["n0"]:
                best = {"n0": n0, "orbit": best_orb, "lite_fn": fn, "yymmdd": g["name"].split("_")[2]}
        else:
            print(f"  [..] {g['name']}: LA SAM QF0={n0}")

    if best:
        orb = best["orbit"]
        yymmdd = best["yymmdd"]
        print(f"\n=== Fetching Best OCO-3 LA SAM: orbit {orb} ({yymmdd}, N_QF0={best['n0']}) ===")
        out_dir = "data/oco3_la_sam"
        os.makedirs(out_dir, exist_ok=True)
        # Copy lite file
        dst_lite = os.path.join(out_dir, os.path.basename(best["lite_fn"]))
        if not os.path.exists(dst_lite):
            os.link(best["lite_fn"], dst_lite)
        for col, pat in [
            ("OCO3_L1B_Science", f"oco3_L1bScSC_{orb}a_*"),
            ("OCO3_L2_Met",      f"oco3_L2MetSC_{orb}a_*"),
            ("OCO3_L2_Standard", f"oco3_L2StdSC_{orb}a_*"),
        ]:
            res = cmr_granules(col, "11r", pattern=pat)
            if res:
                download(res[0]["url"], os.path.join(out_dir, res[0]["name"]))
            else:
                print(f"  [WARN] No granule for {col} {pat}")


if __name__ == "__main__":
    # 1. OCO-2 Target Mode Lamont OK (2025-06-20, live TCCON 427.23 ppm)
    fetch_oco2_orbit("lamont_tg", "58345a", "250620", "TG")
    # 2. OCO-2 Target Mode Park Falls WI (2025-05-13, live TCCON 429.16 ppm)
    fetch_oco2_orbit("parkfalls_tg", "57791a", "250513", "TG")
    # 3. OCO-2 Full Global Nadir Orbit over Lamont (2025-05-03, live TCCON 428.58 ppm)
    fetch_oco2_orbit("global_nd", "57646a", "250503", "ND")
    # 4. OCO-3 Best Los Angeles Basin 2D Snapshot Area Map (SAM)
    find_and_fetch_best_la_sam()
