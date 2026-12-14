> [!WARNING]
> **Experimental GPU Acceleration Demo — Not a Source of Truth**
>
> This repository is a **research prototype and proof-of-concept demonstrating GPU/CUDA speedup potential**. It has **not** been formally validated for clinical, diagnostic, operational, or production scientific use — please **do not** use it as a sole source of truth or for medical, clinical, or mission-critical decisions.
>
> I'd love to explore **independent validation, edge-case testing, and comparisons against reference CPU pipelines** — if you're a domain expert or researcher interested in verifying or extending these results, please open an issue or PR!

# co2-gpu

Standalone C++/CUDA 3-band full-physics GPU retrieval engine for **NASA OCO-2 (v11.2r)** and **NASA OCO-3 (v11r)** Level-1B calibrated radiances (`O₂-A` 0.76 μm, `WCO₂` 1.61 μm, and `SCO₂` 2.06 μm — 3,048 spectral channels per sounding).

- **Live interactive explorer (LA Basin OCO-3 SAM, Africa → Europe pole-to-pole OCO-2 orbit, Lamont TCCON, and 3-band spectrometer closure):**
  **https://suzuenhasa.github.io/co2-gpu/web/**

## Architecture & Physics

- **Single C++/CUDA binary (`bin/co2-swath-gpu`)** with direct C++ contiguous HDF5 I/O (no Python in the retrieval loop) and zero `compute-sanitizer --tool memcheck` errors.
- **Official NASA ABSCO v5.2 spectroscopy (with open HITRAN2020/2024 fallback):** Supports official NASA GES DISC `OCO2_L2_ABSCO.5.2` Speed-Dependent Voigt + line-mixing + embedded `O₂-air` CIA tables (`o2_v52.hdf`, `co2_v52.hdf`, `h2o_v52.hdf`, `C_O2 = 1.000`, Payne et al. 2020 `0.995` WCO₂ scale, plus HITRAN2020 `CH₄` in WCO₂), LASP TSIS-1 HSRS 0.001 nm solar spectrum, exact satellite/solar Doppler shifts (`v_obs`, `v_sun`), spherical-shell Chapman slant-path correction, and exact per-footprint 81-point non-uniform measured OCO-2/OCO-3 ILS quadrature (>99.6% wing area).
- **6-Stream Delta-M Adding–Doubling + 3-Stokes Polarized TMS + ACOS LSI:** 12-layer inhomogeneous atmosphere combining exact 3-Stokes (`I, Q, U`) polarized Rayleigh (`ρₙ = 0.0279`) and 3-mode Bohren–Huffman Mie (dust, fine sulfate, cirrus ice) Nakajima–Tanaka single scattering projected onto the OCO-2/OCO-3 linear polarizer Stokes vector `[m0, m1, m2]`, coupled with **6-stream (`N_gl = 4` Gauss–Legendre + Sun + View, azimuthal Fourier modes `m = 0, 1, 2`) Delta-M Adding–Doubling** multiple scattering (`cuda/co2_rt_vector.cuh`) across 10 log-linear LSI optical-depth anchors per band.
- **Joint 28-state Optimal Estimation with 3-Band Wavelength-Mapped EOFs:** One CUDA block (128 threads) per sounding solving for `XCO₂`, vertical `CO₂` gradient, `ΔP_surf`, `ΔT`, `H₂O`, 3 aerosol/cirrus modes + dust height, `SIF`, quadratic surface albedos, and `K_EOF = 3` empirical orthogonal function (EOF) spectral residual amplitudes per band (trained strictly on North America orbit `57646a` and applied out-of-sample across continents and satellites) using FP32 forward radiances with zero-atomic FP64 normal equations and FP64 Cholesky Levenberg–Marquardt.

## Validation Results (NVIDIA RTX 2070, NASA ABSCO v5.2 + 6-Stream AD + EOFs)

All numbers below are direct uncalibrated physics retrievals (`xco2_raw`, zero post-hoc empirical bias correction) benchmarked on a single consumer RTX 2070 GPU against NASA `L2_Lite_FP` and independent ground-truth **TCCON GGG2020** (`xco2_x2019`, ±3 h). Where shown, hydrostatic `ΔP` SD reports zero-parameter dry-air pressure scaling `xco2_raw · (P_surf / P_prior)`.

| Dataset (NASA L1BSc + L2Met) | Soundings | GPU Time | Throughput | Direct `XCO₂` (L2 Ref) | Bias vs L2 | SD vs L2 *(Hyd SD)* | `r` vs L2 | `ΔP_surf` | 3-Band RMS `[O₂A, WCO₂, SCO₂]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OCO-2 Africa → Europe Nadir `57642a` (`2025-05-03`, QF=0, *OOS*) | 3,268 | 7.05 s | 464 s/s | 420.47 (423.89) ppm | −3.42 ppm | 2.56 *(1.83)* ppm | **0.842** | **+0.40 hPa** | **`[0.21%, 0.22%, 0.21%]`** |
| OCO-2 N. America Nadir `57646a` (`2025-05-03`, QF=0) | 8,667 | 19.08 s | 454 s/s | 426.75 (428.53) ppm | −1.78 ppm | 2.85 ppm | 0.227 | −3.78 hPa | **`[0.20%, 0.21%, 0.20%]`** |
| OCO-2 N. America Standalone L1B `57646a` (no L2 input) | 34,210 | 104.40 s | 328 s/s | 427.20 (428.42) ppm | −1.23 ppm | 2.99 ppm | 0.249 | −3.54 hPa | **`[0.20%, 0.21%, 0.21%]`** |
| OCO-2 Lamont Target Mode `58345a` (`2025-06-20`, QF=0, *OOS*) | 1,430 | 3.08 s | 464 s/s | 427.15 (426.51) ppm | **+0.64 ppm** | **1.66 ppm** | 0.234 | −3.05 hPa | **`[0.18%, 0.22%, 0.30%]`** |
| OCO-3 ISS Midday LA Basin SAM `29674a` (`2024-07-31`, QF=0, *OOS*) | 865 | **1.78 s** | **485 s/s** | 425.24 (424.51) ppm | **+0.73 ppm** | 2.88 *(**1.59**)* ppm | 0.442 *(**0.546** hyd)* | −4.62 hPa | **`[0.21%, 0.26%, 0.39%]`** |
| OCO-2 Park Falls Target `57791a` (`2025-05-13`, all-QF hazy, *OOS*) | 534 | 1.95 s | 274 s/s | 428.06 (426.44) ppm | +1.62 ppm | 5.28 ppm | **0.687** | −7.57 hPa | `[0.29%, 0.38%, 0.58%]` |

- **3-band joint surface albedo parity vs NASA L2:** `r = 0.9990–0.9999` on global nadir orbits and OCO-3 LA SAM (`O₂-A 0.9934`, `WCO₂ 0.9992`, `SCO₂ 0.9999`).
- **Pure-L1B continuum cloud screen recall vs NASA L2 QF=0:** `100.0%` across clear-sky orbits (`FN = 0`).
- **Independent TCCON GGG2020 (`xco2_x2019`, ±3 h):**
  - **Lamont, OK Target Mode (`2025-06-20`, N=1,430, *OOS*):** `co2-gpu = 427.15 ± 1.70 ppm` vs **TCCON `427.39 ± 0.39 ppm`** (**`−0.24 ppm`**; NASA L2 `426.51 ppm`, `−0.88 ppm`).
  - **Lamont, OK Nadir Overpass (`2025-05-03`, `< 2.0°`, N=1,095):** `co2-gpu = 427.15 ± 1.77 ppm` vs **TCCON `428.51 ± 1.40 ppm`** (`−1.36 ppm`; NASA L2 `427.94 ppm`, `−0.57 ppm`).
  - **Park Falls, WI Target Mode (`2025-05-13`, QF=1 hazy, N=534, *OOS*):** `co2-gpu = 428.06 ± 7.25 ppm` vs **TCCON `429.30 ± 0.68 ppm`** (**`−1.25 ppm`**; NASA L2 `426.44 ppm`, `−2.86 ppm`).

![Global OCO-2 Orbit and TCCON Validation](assets/co2_global_and_tccon_validation.png)

![OCO-3 ISS Los Angeles Basin Urban CO2 Plume](assets/co2_oco3_la_sam_plume.png)

## Quick Start

### 1. Prerequisites
- NVIDIA GPU + CUDA Toolkit (`nvcc`), `libhdf5-dev`, and Python 3 (`numpy`, `scipy`, `h5py`, `matplotlib`).
- Free NASA Earthdata Login token (`~/.earthdata_token`, with NASA GES DISC Data Archive authorized in Earthdata Profile -> Applications) to fetch OCO-2/OCO-3 granules and `OCO2_L2_ABSCO.5.2`.

### 2. Fetch Spectroscopy & Build Physics Bundle + 3-Band EOFs (one-time)
```bash
# Option A (Recommended): Official NASA ABSCO v5.2 bundle (SDV + line mixing + O2-air CIA)
# Place o2_v52.hdf, co2_v52.hdf, h2o_v52.hdf from GES DISC OCO2_L2_ABSCO.5.2 into data/absco/
python3 fetch_spectroscopy.py
python3 build_absco_bundle.py

# Option B (Open HITRAN fallback, no ABSCO download required):
# python3 build_co2_bundle.py
```

### 3. Download Real NASA OCO-2 / OCO-3 Granules, Compile & Train EOF Basis
```bash
python3 fetch_oco.py
make

# Train 3-band wavelength-mapped EOF basis strictly on N. America 57646a (stride 2)
./bin/co2-swath-gpu \
  --bundle cache/co2_physics_bundle_absco52.bin \
  --l1b data/oco2_global_nd/oco2_L1bScND_*.h5 \
  --met data/oco2_global_nd/oco2_L2MetND_*.h5 \
  --lite data/oco2_global_nd/oco2_LtCO2_*.nc4 \
  --stride 2 --max-iter 12 --dump-residuals out/res_train_57646.bin \
  --out out/train_57646.co2out
python3 build_eof_basis.py
```

### 4. Run Full-Physics GPU Retrievals
```bash
# Pole-to-pole OCO-2 Africa -> Europe orbit (3,268 QF=0 soundings, ~7.1 s GPU, out-of-sample)
./bin/co2-swath-gpu \
  --bundle cache/co2_physics_bundle_absco52.bin --eof cache/co2_eof_absco52.bin \
  --l1b data/oco2_africa_europe_nd/oco2_L1bScND_*.h5 \
  --met data/oco2_africa_europe_nd/oco2_L2MetND_*.h5 \
  --lite data/oco2_global_nd/oco2_LtCO2_250503*.nc4 \
  --stride 1 --max-iter 12 --out out/oco2_africa_europe_57642.co2out

# OCO-3 ISS Los Angeles Basin 2D Snapshot Area Map (865 QF=0 soundings, ~1.8 s GPU, out-of-sample)
./bin/co2-swath-gpu \
  --bundle cache/co2_physics_bundle_absco52.bin --eof cache/co2_eof_absco52.bin \
  --l1b data/oco3_la_sam_midday/oco3_L1bScSC_*.h5 \
  --met data/oco3_la_sam_midday/oco3_L2MetSC_*.h5 \
  --lite data/oco3_la_sam_midday/oco3_LtCO2_*.nc4 \
  --bbox 33.4,34.4,-118.8,-116.8 \
  --stride 1 --max-iter 12 --out out/oco3_la_sam_midday.co2out

# Standalone full-orbit L1B mode (no L2 input; 34,210 soundings in ~104 s GPU)
./bin/co2-swath-gpu \
  --bundle cache/co2_physics_bundle_absco52.bin --eof cache/co2_eof_absco52.bin \
  --l1b data/oco2_global_nd/oco2_L1bScND_*.h5 \
  --met data/oco2_global_nd/oco2_L2MetND_*.h5 \
  --standalone-l1b --stride 1 --max-iter 12 --out out/oco2_global_nd_57646_standalone.co2out

# Reproduce validation tables, figures, and interactive web explorer JSON
python3 validate_co2.py
python3 export_web_data.py
```

## Known Limitations & Scope

- **Direct physics vs. operational ACOS parametric bias correction:** Reported `XCO₂` values are direct optimal-estimation outputs without operational ACOS v11 multi-parameter empirical bias correction (which adjusts for `ΔP_surf`, `CO₂` vertical gradient, aerosol `dws`, and per-footprint offsets). On scenes with residual `O₂-A` surface-pressure drift (e.g., bright Southern Hemisphere land in Africa → Europe `57642a`, `−3.42 ppm` direct offset, or topographic/urban gradients in LA Basin SAM), applying zero-parameter hydrostatic scaling `xco2_raw · (P_surf / P_prior)` reduces scatter significantly (`2.56 → 1.83 ppm` on Africa → Europe; `2.88 → 1.59 ppm` on LA SAM).
- **Single-orbit EOF basis vs. operational seasonal/footprint EOFs:** The 3-band EOFs (`K_EOF = 3`) are trained on a single North American OCO-2 orbit (`57646a`) rather than separate per-footprint/per-instrument OCO-2 and OCO-3 seasonal EOF catalogs, so cross-instrument OCO-3 SCO₂ RMS (`0.39%`) remains slightly higher than OCO-2 (`0.20–0.30%`).
- **Scalar multiple scattering + 3-Stokes TMS:** Single scattering uses exact 3-Stokes `[I, Q, U]` polarization projected onto the OCO linear polarizer, while the 6-stream (`m = 0, 1, 2`) Delta-M Adding–Doubling multiple-scattering term is scalar (`I` only; full vector 6-stream MS is a minor second-order correction over clear land).
- **Land-only Nadir/Target/SAM scope & joint SIF:** Ocean glint retrievals (requiring a directional Cox–Munk rough-sea specular BRDF kernel) and separate 757 nm IMAP-DOAS SIF pre-retrievals are outside the current scope (SIF is tightly regularized in the joint state to avoid `O₂-A` cirrus/pressure degeneracy).

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
