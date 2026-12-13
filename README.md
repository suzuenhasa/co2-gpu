# co2-gpu

Standalone C++/CUDA 3-band full-physics GPU retrieval engine for **NASA OCO-2 (v11.2r)** and **NASA OCO-3 (v11r)** Level-1B calibrated radiances (`O₂-A` 0.76 μm, `WCO₂` 1.61 μm, and `SCO₂` 2.06 μm — 3,048 spectral channels per sounding).

- **Live interactive explorer (LA Basin OCO-3 SAM, Africa → Europe pole-to-pole OCO-2 orbit, Lamont TCCON, and 3-band spectrometer closure):**
  **https://suzuenhasa.github.io/co2-gpu/web/**

## Architecture & Physics

- **Single C++/CUDA binary (`bin/co2-swath-gpu`)** with direct C++ HDF5 I/O (no Python in the retrieval loop) and zero `compute-sanitizer --tool memcheck` errors.
- **Line-by-line 3-band spectroscopy:** Exact HITRAN2020 Voigt cross-section LUTs (`16 P × 5 T × 27,516` monochromatic wavenumbers, `±50 cm⁻¹` O₂-A wings, `±25 cm⁻¹` CO₂ wings), HITRAN2024 `O₂-air` collision-induced absorption (CIA), LASP TSIS-1 HSRS 0.001 nm solar spectrum, exact satellite/solar Doppler shifts (`v_obs`, `v_sun`), spherical-shell Chapman slant-path correction, and exact per-footprint 81-point non-uniform measured OCO-2/OCO-3 ILS quadrature (>99.6% wing area).
- **Polarized layered radiative transfer & ACOS LSI:** 12-layer inhomogeneous atmosphere with 3-Stokes (`I, Q, U`) polarized Rayleigh (`ρₙ = 0.0279`) and 3-mode Bohren–Huffman Mie (dust, fine sulfate, cirrus ice) single scattering projected directly onto the OCO-2/OCO-3 linear polarizer Stokes vector `[m0, m1, m2]`, coupled with 12-layer Delta-Eddington Adding (exact analytical `ω → 0` first-order flux subtraction for pure multiple scattering) and 10-node log-linear Low-Streams Interpolation (LSI) per band.
- **Joint 19-state Optimal Estimation:** One CUDA block (128 threads) per sounding solving for `XCO₂`, vertical `CO₂` gradient, `ΔP_surf`, `ΔT`, `H₂O`, 3 aerosol/cirrus modes + dust height, `SIF`, and quadratic surface albedos across all 3 bands using FP32 forward radiances with zero-atomic FP64 normal equations and FP64 Cholesky Levenberg–Marquardt.

## Validation Results (NVIDIA RTX 2070, Direct Physics `xco2_raw`)

All numbers below are direct uncalibrated physics retrievals (`xco2_raw`, no post-hoc empirical bias correction) benchmarked on a single consumer RTX 2070 GPU against NASA `L2_Lite_FP` and independent ground-truth **TCCON GGG2020** (`xco2_x2019`, ±3 h).

| Dataset (NASA L1BSc + L2Met) | Soundings | GPU Time | Throughput | Direct `XCO₂` (L2 Ref) | Bias vs L2 | SD vs L2 | `r` vs L2 | `ΔP_surf` | 3-Band RMS `[O₂A, WCO₂, SCO₂]` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| OCO-2 Africa → Europe Nadir `57642a` (`2025-05-03`, QF=0) | 3,268 | 3.48 s | 939 s/s | 423.48 (423.89) ppm | −0.41 ppm | 2.53 ppm | **0.727** | +6.52 hPa | `[0.55%, 0.29%, 0.50%]` |
| OCO-2 N. America Nadir `57646a` (`2025-05-03`, QF=0) | 8,667 | 8.15 s | **1,063 s/s** | 429.74 (428.53) ppm | +1.21 ppm | 2.29 ppm | 0.299 | +0.57 hPa | `[0.56%, 0.28%, 0.52%]` |
| OCO-2 N. America Standalone L1B `57646a` (no L2 input) | 34,210 | 43.42 s | 788 s/s | 430.18 (428.42) ppm | +1.76 ppm | 2.58 ppm | 0.265 | +0.81 hPa | `[0.57%, 0.28%, 0.53%]` |
| OCO-2 Lamont Target Mode `58345a` (`2025-06-20`, QF=0) | 1,430 | 1.37 s | 1,043 s/s | 430.27 (426.51) ppm | +3.76 ppm | **1.56 ppm** | 0.239 | **+0.07 hPa** | `[0.54%, 0.29%, 0.58%]` |
| OCO-3 ISS Midday LA Basin SAM `29674a` (`2024-07-31`, QF=0) | 865 | **0.86 s** | 1,009 s/s | 428.55 (424.51) ppm | +4.04 ppm | 3.12 ppm | **0.465** *(0.805 transect)* | −1.81 hPa | `[0.56%, 0.28%, 0.58%]` |
| OCO-2 Park Falls Target `57791a` (`2025-05-13`, all-QF hazy) | 534 | 0.89 s | 602 s/s | 430.80 (426.44) ppm | +4.36 ppm | 6.05 ppm | 0.578 | +0.32 hPa | `[0.73%, 0.42%, 1.02%]` |

- **3-band joint surface albedo parity vs NASA L2:** `r = 0.9990–0.9998` on global nadir orbits (`0.9954–0.9996` on OCO-3 LA SAM).
- **Pure-L1B continuum cloud screen recall vs NASA L2 QF=0:** `100.0%` across all clear-sky orbits (`FN = 0`).
- **Independent TCCON GGG2020 (`xco2_x2019`, ±3 h):**
  - **Lamont, OK Nadir Overpass (`2025-05-03`, `< 2.0°`, N=1,095):** `co2-gpu = 429.28 ± 1.44 ppm` vs **TCCON `428.51 ± 1.40 ppm`** (**`+0.77 ppm`**; NASA L2 `427.94 ppm`).
  - **Lamont, OK Target Mode (`2025-06-20`, N=1,430):** `co2-gpu = 430.27 ± 1.59 ppm` vs **TCCON `427.39 ± 0.39 ppm`** (`+2.88 ppm`; NASA L2 `426.51 ppm`).
  - **Park Falls, WI Target Mode (`2025-05-13`, QF=1 hazy, N=534):** `co2-gpu = 430.80 ± 7.31 ppm` vs **TCCON `429.30 ± 0.68 ppm`** (`+1.50 ppm`; NASA L2 `426.44 ppm`).

![Global OCO-2 Orbit and TCCON Validation](assets/co2_global_and_tccon_validation.png)

![OCO-3 ISS Los Angeles Basin Urban CO2 Plume](assets/co2_oco3_la_sam_plume.png)

## Quick Start

### 1. Prerequisites
- NVIDIA GPU + CUDA Toolkit (`nvcc`), `libhdf5-dev`, and Python 3 (`numpy`, `scipy`, `matplotlib` for bundle build & validation plots).
- Free NASA Earthdata Login token (`~/.earthdata_token`, with NASA GES DISC Data Archive authorized in Earthdata Profile -> Applications) to fetch OCO-2/OCO-3 granules.

### 2. Fetch Spectroscopy & Build Static Physics Bundle (~45 s, one-time)
```bash
python3 fetch_spectroscopy.py
python3 build_co2_bundle.py
```

### 3. Download Real NASA OCO-2 / OCO-3 Granules & Compile
```bash
python3 fetch_oco.py
make
```

### 4. Run Full-Physics GPU Retrievals
```bash
# Pole-to-pole OCO-2 Africa -> Europe orbit (3,268 QF=0 soundings, ~3.5 s GPU)
./bin/co2-swath-gpu \
  --l1b data/oco2_africa_europe_nd/oco2_L1bScND_*.h5 \
  --met data/oco2_africa_europe_nd/oco2_L2MetND_*.h5 \
  --lite data/oco2_global_nd/oco2_LtCO2_250503*.nc4 \
  --stride 1 --max-iter 12 --out out/oco2_africa_europe_57642.co2out

# OCO-3 ISS Los Angeles Basin 2D Snapshot Area Map (865 QF=0 soundings, ~0.86 s GPU)
./bin/co2-swath-gpu \
  --l1b data/oco3_la_sam_midday/oco3_L1bScSC_*.h5 \
  --met data/oco3_la_sam_midday/oco3_L2MetSC_*.h5 \
  --lite data/oco3_la_sam_midday/oco3_LtCO2_*.nc4 \
  --bbox 33.4,34.4,-118.8,-116.8 \
  --stride 1 --max-iter 12 --out out/oco3_la_sam_midday.co2out

# Standalone full-orbit L1B mode (no L2 input; 34,210 soundings in ~43 s GPU)
./bin/co2-swath-gpu \
  --l1b data/oco2_global_nd/oco2_L1bScND_*.h5 \
  --met data/oco2_global_nd/oco2_L2MetND_*.h5 \
  --standalone-l1b --stride 1 --max-iter 12 --out out/oco2_global_nd_standalone.co2out

# Reproduce validation tables and figures
python3 validate_co2.py
```

## Known Limitations & Scope

- **Open HITRAN2020 Voigt vs. proprietary JPL ABSCO v5.1:** Operational NASA ACOS v11 uses laboratory-tuned Speed-Dependent Voigt + line-mixing ABSCO v5.1 cross-section tables (plus an empirical O₂-A cross-section scale factor; Payne et al., 2020) and empirical EOF spectral residuals. Because `co2-gpu` builds its tables strictly from open HITRAN2020 line lists and HITRAN2024 `O₂-air` CIA, it applies a single global O₂-A effective scale constant (`1.030`) to zero global `ΔP_surf` against GEOS-5. Unmodeled 2.06 μm `CO₂` line mixing and 0.76 μm `O₂-A` line mixing leave small residual biases across regimes (`−0.4` to `+4.0 ppm` direct physics, `SD = 1.56–3.12 ppm`).
- **Multiple scattering & high-SZA regimes:** The 10-anchor LSI RT uses exact 3-Stokes polarized single scattering paired with 12-layer Delta-Eddington Adding for multiple scattering. On clear-sky land at moderate solar zenith angles (`SZA < 55°`), this matches full-physics radiances to `0.28–0.58%` RMS, whereas extreme grazing sunset passes (`SZA > 70°`, e.g., late-afternoon ISS orbits) or optically thick clouds/haze (`QF=1`) benefit from higher-stream vector Adding–Doubling.
- **No post-hoc bias correction or empirical footprint offsets:** Reported `XCO₂` values are raw direct-physics outputs without operational ACOS parametric bias correction, footprint-by-footprint zeroing, or separate 757 nm IMAP-DOAS SIF pre-retrieval (SIF is tightly regularized in the joint state to avoid `O₂-A` cirrus/pressure degeneracy).
- **Land-only Nadir/Target/SAM scope:** Ocean glint retrievals (requiring a directional Cox–Munk rough-sea BRDF specular kernel) are outside the current scope.

## License

MIT License — see [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
