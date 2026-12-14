# DCI-QA Studio v2.0 Pro

[![CI](https://github.com/thanhtaiphys/dci-qa-studio/actions/workflows/ci.yml/badge.svg)](https://github.com/thanhtaiphys/dci-qa-studio/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Zero-PHI Offline-First](https://img.shields.io/badge/Governance-Zero--PHI%20Offline--First-15803d.svg)](#non-clinical-research--governance-notice)

**Offline-first, vendor-neutral Radiotherapy Patient-Specific QA (PSQA) workstation** for computing **2D/3D Signed Continuous Gamma Index** (AAPM TG-218; Wendling *et al.* 2007), **Linear-Time Dose Congruency Index (DCI)** (Kuperman & Altundal, *Med. Phys.* 2025), and **Anatomy-Aware Per-Structure `RTSTRUCT` DVH & QA Analytics** across **DICOM RT, IBA Dosimetry, PTW-Freiburg, Sun Nuclear Corporation, and ScandiDos Delta4**.

> ### 🌐 Try Live Now (100% Browser-Local · Zero Upload · Instant Load)
> **Open directly in your browser:** **[https://thanhtaiduong.com/dci-qa-studio/](https://thanhtaiduong.com/dci-qa-studio/)**
>
> All DICOM RT (`RTDOSE`/`RTPLAN`/`RTSTRUCT`/`RTIMAGE`), IBA, PTW, Sun Nuclear, and ScandiDos Delta4 parsing and Signed 2D/3D Gamma + Linear DCI calculations run **100% locally inside your browser RAM** — zero files ever leave your computer, zero server sleep, zero login required.
>
> *(Need multi-core LLVM Numba JIT, compressed DICOM, or large CLI batch cohorts? Install the local Python package below or run via [`Dockerfile`](Dockerfile).)*

---

## Visual Overview

| Spatial & Signed Gamma Cockpit (Light Mode) | Split-Curtain Dose Fusion & Signed Gamma (Dark Mode) |
|---|---|
| ![Spatial & Signed Gamma Cockpit](docs/screenshots/v2_spatial_quad_light.png) | ![Split-Curtain Fusion Dark Mode](docs/screenshots/v2_fusion_curtain_dark.png) |

| Gamma Distribution Histogram, Multi-ROI DVH & Multi-DCI | Anatomy-Aware RTSTRUCT ROIs, Multi-Criteria & RTPLAN |
|---|---|
| ![Analytics & DVH](docs/screenshots/v2_analytics_dvh_hist.png) | ![RTSTRUCT ROIs & Tables](docs/screenshots/v2_tables_rtstruct_rois.png) |

---

## Supported Clinical & Multi-Vendor Formats

| Vendor / Ecosystem | Supported Formats & Capabilities | Extensions |
|---|---|---|
| **DICOM RT** | `RTDOSE` (2D & 3D multi-frame, automatic multi-beam physical summation, preamble-less TPS fallback, `GY`/`CGY`/`MGY`), `RTPLAN` (IMRT/VMAT/3DCRT detection, beams, arcs, MU, MLC leaf pairs, primary isocenter for 3D→2D slicing), `RTSTRUCT` (PHI-free axial polygon rasterizer for per-ROI Gamma/DCI/DVH), `RTIMAGE` (EPID Portal Dosimetry scaled SID→SAD) | `.dcm`, `.ima`, `.zip` |
| **IBA Dosimetry** | `myQA Patients` 2D `.csv` (MatriXX Resolution `6.50 mm`, Evolution/FFF `7.62 mm`, 1.0 mm TPS planes; automatic unit conversion; strips PHI header), `OmniPro-I'mRT` `.opg` ASCII matrix, `.asc`/`.txt` | `.csv`, `.opg`, `.asc`, `.txt` |
| **PTW-Freiburg** | `VeriSoft` / `OCTAVIUS 2D/4D` / `2D-ARRAY` `.mcc` (multi-scan `BEGIN_SCAN_DATA` → 2D grid), native `Mephysto`/`OCTAVIUS` `.xcc` XML (decodes base64 `float32` 1,405-chamber / 729-chamber arrays with explicit 4D rotational safeguard), VeriSoft `.csv`/`.txt` | `.mcc`, `.xcc`, `.csv`, `.txt` |
| **Sun Nuclear (SNC)** | `MapCHECK` / `MapCHECK 2` / `MapCHECK 3` / `SRS MapCHECK` SNC Patient `.txt`/`.snc` (`Dose Interpolated`, `Dose Measured`, `Dose Counts`; auto `cm→mm` & `cGy→Gy`), `ArcCHECK` / `3DVH` `.acm`/`.txt` | `.txt`, `.snc`, `.acm`, `.csv` |
| **ScandiDos AB** | `Delta4` / `Delta4+` planar wing diode `.txt`/`.csv` dose exports (auto `cGy→Gy` and `cm→mm`) | `.txt`, `.csv` |
| **Open / Research** | Generic 2D axis-header `.csv`/`.tsv`/`.txt`, 2D/3D NumPy `.npz`/`.npy`, multi-file `.zip` bundles | `.csv`, `.tsv`, `.txt`, `.npz`, `.npy`, `.zip` |

---

## Independent Accuracy & Performance Benchmark

Validated against commercial **IBA myQA Patients** clinical reports across **$N = 58$ de-identified clinical IMRT/VMAT plans** (5% low-dose threshold, Global normalization) and against endpoint-aligned volumetric upsampling (`scipy.ndimage.zoom`):

| Criterion / Benchmark | Agreement vs. Reference | Median Runtime (Warm Numba JIT) |
|---|---|---|
| **2D `3% / 3 mm`** ($N = 58$ clinical plans vs. commercial IBA myQA) | Pearson $r = 0.99901$, **MAE = 0.081%**, bias = −0.062% | **3.4 ms** (`0.10 mm` Signed + Unsigned) |
| **2D `2% / 2 mm`** ($N = 58$ clinical plans vs. commercial IBA myQA) | Pearson $r = 0.99854$, **MAE = 0.357%**, bias = −0.309% | **3.4 ms** (`0.10 mm` Signed + Unsigned) |
| **2D `1% / 1 mm`** ($N = 58$ clinical plans vs. commercial IBA myQA) | Pearson $r = 0.99832$, **MAE = 0.567%**, bias = −0.381% | **3.4 ms** (`0.10 mm` Signed + Unsigned) |
| **3D `65³` (`k = 5` OTF Trilinear)** vs. explicit upsampling | Exact to **$\le 10^{-13}$** (0 RAM upsampling blowup) | **4.3–13.1 ms** (Signed + Unsigned) |
| **Linear-Time `O(N + K)` DCI** vs. exact sorted DCI | Exact to **$\le 10^{-12}$** | **0.4 ms** (2D) / **6.2 ms** (3D) |

---

## Key Capabilities

1. **Clinical Cockpit UI (100% Zero-CDN Offline HTML/JS/Canvas):**
   - 1-click **Clinical Protocol Ribbon** (`TG-218 3%/2mm`, `SBRT/SRS 2%/1mm`, `Strict 2%/2mm`, `Legacy 3%/3mm`), traffic-light verdict pill (`PASS` / `BORDERLINE` / `ACTION`), Light & Radiology Dark Mode, and collapsible input drawer.
   - **Signed Gamma (`±γ: +Hot / −Cold`)** & `% Hot / % Cold Fail` decomposition, Marching-Squares **Isodose Contours (`30/50/80/95%`)**, interactive **Split-Curtain Dose Fusion**, and **Click-and-Drag Arbitrary Oblique Line Profiles**.
   - **1-Click Orientation (`Flip X`, `Flip Y`, `Rot 90°`, fine `θ°`)** and 2D/3D sub-millimeter **Auto-Align Setup Shift** with mandatory **AAPM TG-218 Before-vs-After Transparency Audit**.
   - **Stratified Tail Analytics (`γ95`, `γ99.9`, `γmax`)**, 30-bin Gamma Distribution Histogram, Multi-Tolerance DCI (`1.0–3.0%`), `RTSTRUCT` per-ROI DVH & QA Table, and **Batch QA Cohort Queue**.
   - One-click **PDF Report**, multi-sheet **Excel (`.xlsx`)**, **CSV**, and **JSON** export.
2. **Zero-PHI Synthetic Sample Files Included:** Ready-to-upload files for all 5 vendor ecosystems live in [`sample_test_files/`](sample_test_files/).

---

## Quick Start

### Option 1 — Local Python Install (Recommended for Clinical / Offline Workstations)
```bash
git clone https://github.com/thanhtaiphys/dci-qa-studio.git
cd dci-qa-studio
pip install -e .
dci-qa-studio serve --port 8785
```
On Windows, you can also double-click **`Launch_DCI_QA_Studio.bat`**.

### Option 2 — Docker (Local or Cloud Server)
```bash
docker build -t dci-qa-studio .
docker run -p 7860:7860 dci-qa-studio
# Open http://localhost:7860
```

### Option 3 — Command-Line Single-Case & Batch Automation
```bash
# Inspect any DICOM, IBA, PTW, Sun Nuclear, or ScandiDos Delta4 file
dci-qa-studio inspect sample_test_files/sample_ptw_octavius.mcc

# Single-case 3D DICOM analysis with RTPLAN + RTSTRUCT and PDF/Excel export
dci-qa-studio analyze \
  --rtdose sample_test_files/sample_3d_vmat_tps_rtdose.dcm \
  --measurement sample_test_files/sample_3d_vmat_meas_rtdose.dcm \
  --rtplan sample_test_files/sample_3d_vmat_rtplan.dcm \
  --rtstruct sample_test_files/sample_3d_vmat_rtstruct.dcm \
  --dd 3.0 --dta 2.0 --dci-delta 2.0 --dci-high 98 \
  --out-dir qa_output/

# Batch process many plans from a CSV manifest (columns: case_id,rtdose,measurement,rtplan,rtstruct)
dci-qa-studio batch --manifest cohort.csv --out-dir batch_out/ --pdf
```

### Run Automated Verification Tests
```bash
pip install -e ".[dev]" pypdf
pytest -v tests/test_dci_qa_studio.py
```

---

## Non-Clinical Research & Governance Notice

All local executions remain strictly on `127.0.0.1` with zero external CDN/telemetry requests, strict PHI-free DICOM tag allowlists, and ephemeral in-memory/tempdir handling. **When testing on a shared cloud demo instance, upload ONLY synthetic or fully de-identified (zero-PHI) files.** DCI-QA Studio is open-source academic research and secondary-verification software and is **not** FDA/CE cleared to replace commissioned clinical QA systems.

---

## Citation & References

If you use **DCI-QA Studio** in your research, please cite this repository (`CITATION.cff`) together with the foundational methodology:
- Low DA, Harms WB, Mutic S, Purdy JA. A technique for the quantitative evaluation of dose distributions. *Med. Phys.* 1998;25(5):656–661.
- Wendling M, Zijp LJ, McDermott LN, *et al.* A fast algorithm for gamma evaluation in 3D. *Med. Phys.* 2007;34(5):1647–1654.
- Miften M, Olch A, Mihailidis D, *et al.* Tolerance limits and methodologies for IMRT measurement-based verification QA: Recommendations of AAPM Task Group No. 218. *Med. Phys.* 2018;45(4):e53–e83.
- Kuperman VY, Altundal Y. New index for quantitative comparison of dose distributions in radiotherapy. *Med. Phys.* 2025;52(7):4804–4814. DOI: `10.1002/mp.17702`.

**Authors:** Thanh Tai Duong (`dttai@ntt.edu.vn`, Nguyen Tat Thanh University, Ho Chi Minh City, Viet Nam) & James C. L. Chow (`James.Chow@uhn.ca`, University of Toronto / Princess Margaret Cancer Centre, Toronto, Canada).
