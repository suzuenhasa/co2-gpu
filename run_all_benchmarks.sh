#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

echo "=================================================================="
echo "[CO2-GPU v2] 1-Command Reproducible OCO-2 / OCO-3 + TCCON Benchmark"
echo "  Physics: NASA ABSCO v5.2 + 6-Stream AD + 3-Stokes TMS + Cox-Munk"
echo "           Ocean Glint BRDF + 757 nm Fraunhofer SIF + FP64_OPS = 0"
echo "=================================================================="

BIN=./bin/co2-swath-gpu
BUN=cache/co2_physics_bundle_absco52.bin
EOF_OCO2=cache/co2_eof_absco52.bin
EOF_OCO3=cache/co2_eof_oco3.bin

echo "[1/7] OCO-2 Africa -> Europe Nadir 57642a (QF=0, OOS)..."
$BIN --bundle $BUN --eof $EOF_OCO2 \
  --l1b data/oco2_africa_europe_nd/oco2_L1bScND_*.h5 \
  --met data/oco2_africa_europe_nd/oco2_L2MetND_*.h5 \
  --lite data/oco2_global_nd/oco2_LtCO2_250503*.nc4 \
  --stride 1 --max-iter 12 --out out/oco2_africa_europe_57642.co2out

echo "[2/7] OCO-2 N. America Nadir 57646a (QF=0)..."
$BIN --bundle $BUN --eof $EOF_OCO2 \
  --l1b data/oco2_global_nd/oco2_L1bScND_*.h5 \
  --met data/oco2_global_nd/oco2_L2MetND_*.h5 \
  --lite data/oco2_global_nd/oco2_LtCO2_250503*.nc4 \
  --stride 1 --max-iter 12 --out out/oco2_global_nd_57646.co2out

echo "[3/7] OCO-2 Lamont Target Mode 58345a (QF=0, OOS, TCCON)..."
$BIN --bundle $BUN --eof $EOF_OCO2 \
  --l1b data/oco2_lamont_tg/oco2_L1bScTG_*.h5 \
  --met data/oco2_lamont_tg/oco2_L2MetTG_*.h5 \
  --lite data/oco2_lamont_tg/oco2_LtCO2_*.nc4 \
  --stride 1 --max-iter 12 --out out/oco2_lamont_tg.co2out

echo "[4/7] OCO-2 Park Falls Target Mode 57791a (all-QF hazy, OOS, TCCON)..."
$BIN --bundle $BUN --eof $EOF_OCO2 \
  --l1b data/oco2_parkfalls_tg/oco2_L1bScTG_*.h5 \
  --met data/oco2_parkfalls_tg/oco2_L2MetTG_*.h5 \
  --lite data/oco2_parkfalls_tg/oco2_LtCO2_*.nc4 \
  --all-qf --stride 1 --max-iter 12 --out out/oco2_parkfalls_tg.co2out

echo "[5/7] OCO-3 ISS Midday LA Basin SAM 29674a (QF=0, OOS)..."
$BIN --bundle $BUN --eof $EOF_OCO2 \
  --l1b data/oco3_la_sam_midday/oco3_L1bScSC_*.h5 \
  --met data/oco3_la_sam_midday/oco3_L2MetSC_*.h5 \
  --lite data/oco3_la_sam_midday/oco3_LtCO2_*.nc4 \
  --bbox 33.4,34.4,-118.8,-116.8 \
  --stride 1 --max-iter 12 --out out/oco3_la_sam_midday.co2out

echo "[6/7] OCO-3 Full Granule 29674a — 4,079 Pacific Ocean Glint + SAM (OOS OCO-3 EOFs)..."
$BIN --bundle $BUN --eof $EOF_OCO3 \
  --l1b data/oco3_la_sam_midday/oco3_L1bScSC_*.h5 \
  --met data/oco3_la_sam_midday/oco3_L2MetSC_*.h5 \
  --lite data/oco3_la_sam_midday/oco3_LtCO2_*.nc4 \
  --stride 1 --max-iter 12 --out out/oco3_29674_all.co2out

echo "[7/7] OCO-2 N. America Standalone L1B 57646a (zero L2 input)..."
$BIN --bundle $BUN --eof $EOF_OCO2 \
  --l1b data/oco2_global_nd/oco2_L1bScND_*.h5 \
  --met data/oco2_global_nd/oco2_L2MetND_*.h5 \
  --standalone-l1b --stride 1 --max-iter 12 --out out/oco2_global_nd_57646_standalone.co2out

echo "=================================================================="
echo "[CO2-GPU v2] Running End-to-End Validation & TCCON GGG2020 Figures"
echo "=================================================================="
python3 validate_co2.py

python3 - <<'PY'
import numpy as np
from validate_co2 import load_co2out
m, a = load_co2out("out/oco3_29674_all.co2out")
v = (a["l2_op"] == 1) & np.isfinite(a["l2_xco2"]) & (a["rms_wc"] < 2.5)
dx = a["xco2_raw"][v] - a["l2_xco2"][v]
dp = a["psurf"][v] - a["l2_ps"][v]
print(f"\nOCO-3 Pacific Ocean Glint (Cox-Munk BRDF + OOS OCO-3 EOFs): N={v.sum()} | "
      f"XCO2={a['xco2_raw'][v].mean():.2f} (L2={a['l2_xco2'][v].mean():.2f}) | "
      f"bias={dx.mean():+.2f} SD={dx.std():.2f} ppm | dP={dp.mean():+.2f}±{dp.std():.2f} hPa | "
      f"RMS=[{a['rms_o2'][v].mean():.2f}%, {a['rms_wc'][v].mean():.2f}%, {a['rms_sc'][v].mean():.2f}%]")
PY
