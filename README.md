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

- **Single C++/CUDA binary (`bin/co2-swath-gpu`)** with direct C++ contiguous HDF5 I/O (supporting both local files and zero-disk `s3://` / `https://` HTTP-Range VFD streaming via `cuda/s5p_s3_vfd.hpp`), **`FP64_OPS = 0`** on consumer Turing GPUs via Dekker–Knuth `df64` (`cuda/df64.cuh`), and zero `compute-sanitizer --tool memcheck` errors.
- **Official NASA ABSCO v5.2 spectroscopy (with open HITRAN2020/2024 fallback):** Supports official NASA GES DISC `OCO2_L2_ABSCO.5.2` Speed-Dependent Voigt + line-mixing + embedded `O₂-air` CIA tables (`o2_v52.hdf`, `co2_v52.hdf`, `h2o_v52.hdf`, `C_O2 = 1.000`, Payne et al. 2020 `0.995` WCO₂ scale, plus HITRAN2020 `CH₄` in WCO₂), LASP TSIS-1 HSRS 0.001 nm solar spectrum, exact satellite/solar Doppler shifts (`v_obs`, `v_sun`), spherical-shell Chapman slant-path correction, and exact per-footprint 81-point non-uniform measured OCO-2/OCO-3 ILS quadrature (>99.6% wing area).
- **6-Stream Delta-M Adding–Doubling + 3-Stokes Polarized TMS + Polarized Cox–Munk Ocean Glint BRDF:** 12-layer inhomogeneous atmosphere combining exact 3-Stokes (`I, Q, U`) polarized Rayleigh (`ρₙ = 0.0279`) and 3-mode Bohren–Huffman Mie (dust, fine sulfate, cirrus ice) Nakajima–Tanaka single scattering projected onto the OCO-2/OCO-3 linear polarizer Stokes vector `[m0, m1, m2]`, coupled with **6-stream (`N_gl = 4` Gauss–Legendre + Sun + View, azimuthal Fourier modes `m = 0, 1, 2`) Delta-M Adding–Doubling** multiple scattering (`cuda/co2_rt_vector.cuh`). Over open ocean (`land_frac < 5%`), switches automatically to an exact **polarized Cox–Munk rough-sea specular glint BRDF** driven by L2Met 10 m wind speed (`windspeed_u_met`, `windspeed_v_met`) and Fresnel `[R11, R12]` Stokes projection.
- **757 nm Fraunhofer In-Filling SIF Pre-Retrieval + Joint 28-State Optimal Estimation (`FP64_OPS = 0`):** Pre-retrieves Solar-Induced Chlorophyll Fluorescence directly from the O₂-free `757.0–759.25 nm` Fe I Fraunhofer micro-window before full-physics inversion to break O₂-A cirrus/surface-pressure ↔ SIF degeneracy, then solves 28 coupled state parameters (including per-instrument wavelength-mapped OCO-2 and OCO-3 EOFs) using 3.5× active-column Neumaier–Kahan `df64` normal equations and parallel block-cooperative `df64` Cholesky Levenberg–Marquardt.

## Validation Results (NVIDIA RTX 2070, v2 — `FP64_OPS = 0`)

Reproducible end-to-end via `bash run_all_benchmarks.sh`. All numbers below are direct uncalibrated physics retrievals (`xco2_raw`, zero post-hoc empirical bias correction) benchmarked on a single consumer RTX 2070 GPU against NASA `L2_Lite_FP` and independent ground-truth **TCCON GGG2020** (`xco2_x2019`, ±3 h):

| Dataset (NASA L1BSc + L2Met) | Soundings | GPU Time | Throughput | Direct `XCO₂` (L2 Ref) | Bias vs L2 | SD vs L2 | `r` vs L2 | `ΔP_surf` | 3-Band RMS `[O₂A, WCO₂, SCO₂]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OCO-2 Africa → Europe Nadir `57642a` (`2025-05-03`, QF=0, *OOS*) | 3,268 | 7.74 s | 422 s/s | 420.78 (423.89) ppm | −3.11 ppm | **2.38 ppm** | **0.826** | **−0.06 hPa** | **`[0.21%, 0.22%, 0.21%]`** |
| OCO-2 N. America Nadir `57646a` (`2025-05-03`, QF=0) | 8,667 | 18.20 s | **476 s/s** | 426.61 (428.53) ppm | −1.91 ppm | 2.86 ppm | 0.206 | −3.52 hPa | **`[0.20%, 0.21%, 0.20%]`** |
| OCO-2 N. America Standalone L1B `57646a` (land+glint, no L2) | 39,524 | 123.24 s | 321 s/s | — | — | — | — | — | `100.0%` recall vs QF=0 |
| OCO-2 Lamont Target Mode `58345a` (`2025-06-20`, QF=0, *OOS*) | 1,430 | 3.23 s | 443 s/s | 427.21 (426.51) ppm | **+0.70 ppm** | **1.77 ppm** | 0.209 | −3.12 hPa | **`[0.18%, 0.22%, 0.30%]`** |
| OCO-3 ISS Midday LA Basin SAM `29674a` (`2024-07-31`, QF=0, *OOS*) | 865 | **1.85 s** | **467 s/s** | 424.65 (424.51) ppm | **+0.14 ppm** | **2.61 ppm** | **0.465** | −3.57 hPa | **`[0.21%, 0.26%, 0.39%]`** |
| OCO-3 Pacific Ocean Glint `29674a` (`2024-07-31`, Cox–Munk, *OOS*) | 4,079 | 15.40 s* | **478 s/s** | 420.90 (422.70) ppm | −1.80 ppm | **1.81 ppm** | — | −3.63 hPa | **`[0.22%, 0.23%, 0.40%]`** |
| OCO-2 Park Falls Target `57791a` (`2025-05-13`, all-QF hazy, *OOS*) | 534 | 1.70 s | 315 s/s | 427.92 (426.44) ppm | +1.48 ppm | 5.24 ppm | **0.691** | −8.33 hPa | `[0.29%, 0.38%, 0.58%]` |

*\*15.40 s covers all 7,359 QF=0 soundings (4,079 Ocean Glint + 2,470 SAM + 810 Nadir) in OCO-3 granule `29674a` using strictly out-of-sample OCO-3 EOFs (`cache/co2_eof_oco3.bin`, trained on `29445a`).*

- **3-band joint surface albedo parity vs NASA L2:** `r = 0.9990–0.9999` on global nadir orbits and OCO-3 LA SAM.
- **Pure-L1B continuum cloud screen recall vs NASA L2 QF=0:** `100.0%` across both land and ocean glint orbits (`FN = 0`).
- **Independent TCCON GGG2020 (`xco2_x2019`, ±3 h):**
  - **Lamont, OK Target Mode (`2025-06-20`, N=1,430, *OOS*):** `co2-gpu = 427.21 ± 1.79 ppm` vs **TCCON `427.39 ± 0.39 ppm`** (**`−0.18 ppm`**; NASA L2 `426.51 ppm`, `−0.88 ppm`).
  - **Lamont, OK Nadir Overpass (`2025-05-03`, `< 2.0°`, N=1,095):** `co2-gpu = 427.13 ± 1.78 ppm` vs **TCCON `428.51 ± 1.40 ppm`** (`−1.38 ppm`; NASA L2 `427.94 ppm`, `−0.57 ppm`).
  - **Park Falls, WI Target Mode (`2025-05-13`, QF=1 hazy, N=534, *OOS*):** `co2-gpu = 427.92 ± 7.24 ppm` vs **TCCON `429.30 ± 0.68 ppm`** (**`−1.38 ppm`**; NASA L2 `426.44 ppm`, `−2.86 ppm`).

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

- **Direct physics vs. operational ACOS parametric bias correction:** Reported `XCO₂` values are direct optimal-estimation outputs without operational ACOS v11 multi-parameter empirical bias correction.
- **Per-instrument EOF catalog scope:** Separate wavelength-mapped OCO-2 (`57646a`) and OCO-3 (`29445a`) EOFs are provided; training seasonal multi-orbit OCO-3 EOFs across midday & glint regimes (rather than a single sunset orbit `29445a`) remains future work.
- **Scalar multiple scattering + 3-Stokes TMS:** Single scattering and Cox–Munk rough-sea ocean glint use exact 3-Stokes `[I, Q, U]` polarization projected onto the OCO linear polarizer, while the 6-stream (`m = 0, 1, 2`) Delta-M Adding–Doubling multiple-scattering term is scalar (`I` only).

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
