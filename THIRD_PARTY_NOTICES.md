# Third-Party Data & Scientific Acknowledgments

This repository contains only original C++/CUDA source code, Python build/validation scripts,
compact validation plots, and a lightweight browser explorer. Satellite radiances, meteorology,
spectroscopic line lists, and ground-truth FTS observations are **not redistributed** in this
repository and are downloaded directly from their respective public archives.

## 1. NASA OCO-2 (v11.2r) & OCO-3 (v11r) Data
- **Products used:** `OCO2_L1B_Science` (v11.2r), `OCO2_L2_Met` (v11.2r), `OCO2_L2_Lite_FP` (v11.2r),
  `OCO3_L1B_Science` (v11r), `OCO3_L2_Met` (v11r), `OCO3_L2_Lite_FP` (v11r).
- **Source:** NASA Goddard Earth Sciences Data and Information Services Center (GES DISC),
  accessible via free NASA Earthdata Login (`https://disc.gsfc.nasa.gov/`).
- **Citation:** OCO-2/OCO-3 Science Team, Gunson, M., & Eldering, A. (2020–2025). NASA GES DISC.
  ACOS full-physics retrieval reference: O'Dell et al. (2018), *Atmos. Meas. Tech.*, 11, 6539–6576.

## 2. TCCON GGG2020 Ground-Truth FTS Data
- **Stations used:** Lamont, OK (`oc`, `lamont_oc20110416_20260331.public.qc.nc`) and
  Park Falls, WI (`pa`, `parkfalls_pa20040602_20260330.public.qc.nc`), variable `xco2_x2019` (WMO X2019 scale).
- **Source:** Total Carbon Column Observing Network (TCCON) / CaltechDATA (`https://tccondata.org/`).
- **Citations:**
  - Wennberg, P. O., et al. (2022). TCCON data from Lamont (US), Release GGG2020.R0. CaltechDATA.
  - Wennberg, P. O., et al. (2022). TCCON data from Park Falls (US), Release GGG2020.R1. CaltechDATA.

## 3. NASA OCO-2 ABSCO v5.2 Absorption Coefficient Tables
- **Product used:** `OCO2_L2_ABSCO` v5.2 (`o2_v52.hdf`, `co2_v52.hdf`, `h2o_v52.hdf`),
  containing Speed-Dependent Voigt + line-mixing cross-sections and `O2-air` collision-induced absorption.
- **Source:** NASA GES DISC (`https://disc.gsfc.nasa.gov/datasets/OCO2_L2_ABSCO_5.2/summary`).
- **Citations:**
  - Payne, V. H., et al. (2020). Absorption coefficient (ABSCO) tables for the Orbiting Carbon Observatory:
    version 5.1, *J. Quant. Spectrosc. Radiat. Transf.*, 255, 107217.
  - Drouin, B. J., et al. (2017). Multispectrum analysis of the oxygen A-band,
    *J. Quant. Spectrosc. Radiat. Transf.*, 186, 118–138.

## 4. HITRAN2020 Line Lists & HITRAN2024 Collision-Induced Absorption (CIA)
- **Data used:** Molecular line parameters (`CH4` in WCO₂ for ABSCO v5.2 runs, and full `O2`/`CO2`/`H2O`/`CH4`
  fallback tables) from HITRAN2020 (Gordon et al., 2022, *J. Quant. Spectrosc. Radiat. Transf.*, 277, 107949)
  and `O2-air_2024.cia` from HITRAN2024 (`https://hitran.org/`).

## 5. TSIS-1 Hybrid Solar Reference Spectrum (HSRS)
- **Data used:** LASP TSIS-1 HSRS native 0.001 nm solar irradiance spectrum
  (Coddington et al., 2021, *Geophys. Res. Lett.*, 48, e2020GL091709).
- **Source:** Laboratory for Atmospheric and Space Physics (LASP), University of Colorado Boulder.
