#!/usr/bin/env python3
"""
fetch_spectroscopy.py — Download exact HITRAN2020 line lists (O2, CO2, H2O, CH4),
HITRAN O2-Air CIA, and LASP TSIS-1 HSRS (0.001 nm native) solar reference spectra
for NASA OCO-2 / OCO-3's three bands:
  Band 0 (O2-A):  0.757 - 0.773 um  (12935 - 13210 cm^-1)
  Band 1 (WCO2):  1.589 - 1.624 um  ( 6155 -  6295 cm^-1)
  Band 2 (SCO2):  2.039 - 2.087 um  ( 4790 -  4905 cm^-1)
"""
import os
import urllib.request
import numpy as np

os.makedirs("data/hitran", exist_ok=True)
os.makedirs("data/solar", exist_ok=True)


def dl(url, dst, label):
    if os.path.exists(dst) and os.path.getsize(dst) > 500:
        print(f"  [SKIP] {label}: {dst} ({os.path.getsize(dst)/1e3:.1f} KB)")
        return
    req = urllib.request.Request(url, headers={"User-Agent": "co2-gpu/1.0"})
    with urllib.request.urlopen(req, timeout=120) as r, open(dst + ".part", "wb") as f:
        while True:
            b = r.read(1 << 18)
            if not b:
                break
            f.write(b)
    os.replace(dst + ".part", dst)
    print(f"  [OK]   {label}: {dst} ({os.path.getsize(dst)/1e3:.1f} KB)")


def main():
    print("=== 1. Fetching HITRAN2020 Line Lists ===")
    # HITRAN global isotopologue IDs:
    #   H2O (mol 1): 1,2,3,4
    #   CO2 (mol 2): 7,8,9,10,11,12
    #   CH4 (mol 6): 32,33,34
    #   O2  (mol 7): 36,37,38
    hitran_jobs = [
        ("O2-A  O2",   "data/hitran/o2_o2a.par",    12925, 13220, "36,37,38"),
        ("O2-A  H2O",  "data/hitran/h2o_o2a.par",   12925, 13220, "1,2,3,4"),
        ("WCO2  CO2",  "data/hitran/co2_wco2.par",   6150,  6300, "7,8,9,10,11,12"),
        ("WCO2  H2O",  "data/hitran/h2o_wco2.par",   6150,  6300, "1,2,3,4"),
        ("WCO2  CH4",  "data/hitran/ch4_wco2.par",   6150,  6300, "32,33,34"),
        ("SCO2  CO2",  "data/hitran/co2_sco2.par",   4785,  4910, "7,8,9,10,11,12"),
        ("SCO2  H2O",  "data/hitran/h2o_sco2.par",   4785,  4910, "1,2,3,4"),
    ]
    for label, dst, nu0, nu1, isos in hitran_jobs:
        url = f"https://hitran.org/lbl/api?numin={nu0}&numax={nu1}&iso_ids_list={isos}"
        dl(url, dst, label)

    print("\n=== 2. Fetching HITRAN O2-Air / O2-O2 CIA (O2-A band) ===")
    for name, url in [
        ("O2-Air CIA", "https://hitran.org/data/CIA/main/O2-Air_2018.cia"),
        ("O2-O2  CIA", "https://hitran.org/data/CIA/main/O2-O2_2018.cia"),
        ("CO2-CO2 CIA", "https://hitran.org/data/CIA/main/CO2-CO2_2018.cia"),
    ]:
        try:
            dl(url, os.path.join("data/hitran", os.path.basename(url)), name)
        except Exception as e:
            print(f"  [WARN] {name}: {e}")

    print("\n=== 3. Fetching LASP TSIS-1 HSRS (0.001 nm native) Solar Reference ===")
    # Download in small clean chunks per band and save compact float64 .npz
    solar_bands = [
        ("o2a",  756.5,  773.8),
        ("wco2", 1589.5, 1623.0),
        ("sco2", 2041.5, 2085.0),
    ]
    for bname, w0, w1 in solar_bands:
        dst = f"data/solar/tsis1_hsrs_{bname}.csv"
        url = f"https://lasp.colorado.edu/lisird/latis/dap/tsis1_hsrs.csv?wavelength>={w0}&wavelength<={w1}"
        dl(url, dst, f"TSIS-1 HSRS {bname.upper()} ({w0}-{w1} nm)")

    print("\n=== Summary ===")
    for fn in sorted(os.listdir("data/hitran")):
        p = os.path.join("data/hitran", fn)
        nlines = sum(1 for _ in open(p, errors="ignore"))
        print(f"  hitran/{fn:20s}: {nlines:6d} lines ({os.path.getsize(p)/1e3:7.1f} KB)")
    for fn in sorted(os.listdir("data/solar")):
        p = os.path.join("data/solar", fn)
        nlines = sum(1 for _ in open(p, errors="ignore"))
        print(f"  solar/{fn:22s}: {nlines:6d} rows  ({os.path.getsize(p)/1e3:7.1f} KB)")


if __name__ == "__main__":
    main()
