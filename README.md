<div align="center">

# Urban Flood Susceptibility & Risk Mapping (GeoAI Framework)

**A modular, reproducible GeoAI & Remote Sensing framework for leakage-free urban flood susceptibility modeling—combining Google Earth Engine (Sentinel-1 SAR), VIF multicollinearity screening, and 2 km Spatial Block Cross-Validation.**

<p align="center">
  <a href="https://github.com/Apurv-Bharadiya/urban-flood-susceptibility-geoai/actions/workflows/ci.yml"><img src="https://github.com/Apurv-Bharadiya/urban-flood-susceptibility-geoai/actions/workflows/ci.yml/badge.svg" alt="GeoAI Pipeline CI" /></a>
  <a href="https://github.com/Apurv-Bharadiya/urban-flood-susceptibility-geoai/blob/main/LICENSE"><img src="https://img.shields.io/static/v1?label=License&message=MIT&color=blue" alt="MIT License" /></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/static/v1?label=Python&message=3.11%2B&color=3776AB&logo=python&logoColor=white" alt="Python 3.11+" /></a>
  <a href="https://earthengine.google.com/"><img src="https://img.shields.io/static/v1?label=GEE&message=Sentinel-1%20SAR&color=4285F4&logo=googleearthengine&logoColor=white" alt="Google Earth Engine" /></a>
  <a href="https://github.com/Apurv-Bharadiya/urban-flood-susceptibility-geoai/blob/main/CITATION.cff"><img src="https://img.shields.io/static/v1?label=Citation&message=CITATION.cff&color=A6CE39" alt="Citation Ready" /></a>
  <a href="https://doi.org/10.5281/zenodo.24974336"><img src="https://zenodo.org/badge/github/1488408489.svg" alt="DOI"></a>
  <a href="https://colab.research.google.com/github/Apurv-Bharadiya/urban-flood-susceptibility-geoai/blob/main/notebooks/demo_geoai_pipeline.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab" /></a>
  <a href="https://doi.org/10.5281/zenodo.25004670"><img src="https://zenodo.org/badge/DOI/10.5281/zenodo.25004670.svg" alt="Technical Note DOI" /></a>
</p>

[Overview](#overview) •
[Architecture](#methodology-pipeline) •
[Feature Schema](#conditioning-factor-schema) •
[Spatial Validation](#why-spatial-block-cross-validation) •
[Quick Start](#quick-start) •
[GEE Workflow](#google-earth-engine-sar-workflow) •
[Roadmap](#roadmap) •
[Citation](#citation)

</div>

## Overview

Urban pluvial and fluvial flooding is driven by complex interactions between micro-topography, impervious surface expansion, drainage geometry, and extreme rainfall. While machine learning models such as **XGBoost** and **Random Forest** are widely used for flood susceptibility mapping, many workflows suffer from **spatial data leakage** (random train/test splitting across autocorrelated pixels) and **feature multicollinearity**.

This repository provides a clean, city-agnostic **GeoAI engineering framework** designed for hydrologists, geospatial data scientists, and water resources researchers to:
1. Extract open-land flood extents from **Copernicus Sentinel-1 IW GRD (10 m)** radar imagery in **Google Earth Engine**.
2. Screen hydro-topographic conditioning factors for multicollinearity using **Variance Inflation Factor (`VIF < 10`)**.
3. Benchmark **XGBoost** and **Random Forest** under **5-fold 2 km Spatial Block Cross-Validation** and contrast them against naive random splitting to quantify spatial leakage.
4. Run end-to-end out of the box using a physically grounded **synthetic urban watershed generator**—ready to swap in real city datasets (e.g., Ahmedabad or any global urban basin) without changing the pipeline code.

> **Open-Data & Reproducibility Notice:** To keep this framework 100% reproducible without distributing restricted municipal files or unpublished academic datasets, the repository ships with `src/generate_demo_data.py`, which synthesizes a realistic 20 km × 20 km urban basin (`1,500` spatially correlated samples). Replace `data/demo_urban_flood_samples.csv` with your own study-area CSV using the same schema to run on real observations.

## Methodology Pipeline

```mermaid
flowchart LR
    A["Sentinel-1 IW GRD (GEE)<br/>Pre vs. Event VV Backscatter"] --> C["Conditioning Stack<br/>(DEM, Slope, TWI, HAND,<br/>Impervious %, Rainfall, CN)"]
    B["Hydro-Climatic &<br/>Urban GIS Layers"] --> C
    C --> D["VIF Screening<br/>(Retain VIF < 10)"]
    D --> E["5-Fold 2 km<br/>Spatial Block CV"]
    E --> F["Model Benchmarking<br/>(XGBoost vs. Random Forest)"]
    F --> G["Metrics & Outputs<br/>(ROC-AUC, F1, Accuracy)"]
```

## Key Features

- **Leakage-Free Spatial Block CV:** Partitions coordinates into discrete 2 km × 2 km spatial blocks via `GroupKFold` so geographically adjacent samples never leak across training and test folds.
- **Automated VIF Screening:** Computes exact Variance Inflation Factors for every predictor and automatically drops redundant collinear layers exceeding `VIF >= 10`.
- **Side-by-Side Leakage Diagnostic:** Benchmarks every model under both **Spatial Block CV** and **Random Stratified CV** so researchers can directly measure optimism bias.
- **Public Copernicus SAR Template:** Ready-to-run Google Earth Engine script (`gee_scripts/sentinel1_sar_flood_template.js`) with 50 m focal-median speckle filtering, backscatter change detection, and **JRC Global Surface Water** permanent-water masking.
- **Continuous Integration (CI):** GitHub Actions automatically executes the synthetic generator and full CV benchmark on every push to `main`.

## Conditioning Factor Schema

The pipeline expects projected spatial coordinates (`x_m`, `y_m`), binary flood labels (`flood_label`: `1` = flooded, `0` = non-flooded), and the following hydro-geomorphological conditioning factors:

| Feature | Units | Domain Category | Physical Role in Urban Flooding |
| :--- | :---: | :--- | :--- |
| `elevation_m` | m | Topography | Lower-lying terrain accumulates surface runoff |
| `slope_deg` | degrees | Topography | Flat urban gradients retard overland drainage |
| `twi` | index | Hydrology | Topographic Wetness Index quantifying flow accumulation potential |
| `hand_m` | m | Hydrology | Height Above Nearest Drainage; low values indicate floodplain exposure |
| `dist_to_drainage_m` | m | Hydrology | Proximity to primary stormwater channels and river corridors |
| `impervious_pct` | % | Urban Land Cover | Paved surfaces reduce infiltration and accelerate peak runoff |
| `ndvi` | index | Land Cover | Vegetated pervious cover moderates surface runoff |
| `rainfall_max1d_mm` | mm | Hydro-Climatic | Peak 1-day extreme storm depth driving pluvial surcharge |
| `soil_cn` | CN (0–100) | Soil / Runoff | NRCS Curve Number governing rainfall-to-runoff partitioning |
| `drainage_density` | km/km² | Drainage Network | Channel density controlling local conveyance efficiency |
| `curvature` | 1/m | Morphometry | Concave depressions trap ponded stormwater |

## Why Spatial Block Cross-Validation?

In geospatial machine learning, nearby observations share nearly identical terrain, rainfall, and land-use properties. Standard random splitting (`StratifiedKFold`) places adjacent pixels into both training and test sets, artificially inflating ROC-AUC.

This framework enforces two quantitative safeguards:

1. **Multicollinearity Screening (VIF):** For each predictor $j$, we fit an auxiliary regression against all remaining predictors and retain only features satisfying:

$$\text{VIF}_j = \frac{1}{1 - R_j^2} < 10$$

2. **Spatial Block Assignment:** Each sample at projected coordinates $(x, y)$ is assigned to a non-overlapping block of size $L = 2000\text{ m}$:

$$b_x = \left\lfloor \frac{x}{L} \right\rfloor, \qquad b_y = \left\lfloor \frac{y}{L} \right\rfloor$$

All samples sharing `(b_x, b_y)` are grouped together during 5-fold `GroupKFold`, forcing models to generalize to **unseen geographic neighborhoods**.

## Repository Structure

```text
urban-flood-susceptibility-geoai/
├── .github/
│   └── workflows/
│       └── ci.yml                             # Automated CI pipeline verification
├── gee_scripts/
│   └── sentinel1_sar_flood_template.js        # Public Sentinel-1 SAR flood extraction (GEE)
├── src/
│   ├── generate_demo_data.py                  # Synthetic 20 km x 20 km urban basin generator
│   └── spatial_block_cv.py                    # VIF screening + Spatial Block CV benchmark
├── CITATION.cff                               # Native GitHub academic citation file
├── LICENSE                                    # MIT License
├── README.md                                  # Project documentation
└── requirements.txt                           # Python dependencies
```

## Quick Start

### Interactive Colab Demo & Technical Note (v1.1)
- **One-Click Google Colab Notebook:** [Launch `demo_geoai_pipeline.ipynb` in Google Colab](https://colab.research.google.com/github/Apurv-Bharadiya/urban-flood-susceptibility-geoai/blob/main/notebooks/demo_geoai_pipeline.ipynb) — runs iterative VIF screening, 5-fold 2 km Spatial Block CV, ROC/PR curves, confusion matrix, TreeSHAP explainability, and 5-class susceptibility mapping on the 100% synthetic benchmark.
- **Technical Note (PDF):** [`docs/Urban_Flood_Susceptibility_GeoAI_Technical_Note.pdf`](docs/Urban_Flood_Susceptibility_GeoAI_Technical_Note.pdf)

### 1. Clone and install dependencies
```bash
git clone [https://github.com/Apurv-Bharadiya/urban-flood-susceptibility-geoai.git](https://github.com/Apurv-Bharadiya/urban-flood-susceptibility-geoai.git)
cd urban-flood-susceptibility-geoai

python -m venv .venv
# Windows (PowerShell):
.\.venv\Scripts\Activate.ps1
# macOS / Linux:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Run the end-to-end synthetic demo
```bash
# Step 1: Generate 1,500 synthetic urban watershed samples
python src/generate_demo_data.py

# Step 2: Run VIF screening and 5-fold 2 km Spatial Block CV benchmark
python src/spatial_block_cv.py
```

### 3. Inspect generated outputs
Running the pipeline writes two clean CSV reports into `outputs/`:
- `outputs/vif_screening.csv` — VIF score and pass/fail status (`VIF < 10`) for every factor.
- `outputs/benchmark_metrics.csv` — ROC-AUC, Accuracy, and F1-score comparing **Random Forest** and **XGBoost** across **5-Fold 2 km Spatial Block CV** vs. **5-Fold Random Stratified CV**.

### 4. Adapting to your own city
Prepare a CSV with `x_m`, `y_m`, `flood_label`, and your conditioning factor columns (in a projected CRS such as UTM), save it as `data/demo_urban_flood_samples.csv` (or update `DATA_PATH` in `src/spatial_block_cv.py`), and re-run `python src/spatial_block_cv.py`.

## Google Earth Engine SAR Workflow

To extract open-land flood extents for your own study area:
1. Open the [Google Earth Engine Code Editor](https://code.earthengine.google.com/).
2. Copy the contents of `gee_scripts/sentinel1_sar_flood_template.js`.
3. Update `aoi` (bounding box or custom shapefile asset) and the `preStart` / `preEnd` and `evtStart` / `evtEnd` date windows.
4. Click **Run** to visualize pre-event VV backscatter, flood-event VV backscatter, and the JRC-masked flood extent layer.

## Roadmap

- [x] Synthetic 20 km × 20 km urban watershed dataset generator
- [x] Automated VIF multicollinearity screening (`VIF < 10`)
- [x] 5-fold 2 km Spatial Block Cross-Validation (`XGBoost` & `Random Forest`)
- [x] Public Copernicus Sentinel-1 SAR flood extraction template (GEE)
- [x] Automated GitHub Actions CI verification
- [ ] Interactive Google Colab notebook with ROC curves and SHAP explainability plots
- [ ] Extended ensemble benchmark (`LightGBM`, `CatBoost`, `MLP`)
- [ ] Full GeoTIFF susceptibility raster inference (`.tif`) and QGIS styling template (`.qml`)
- [ ] Urban InSAR coherence / double-bounce detection module for dense built-up cores

## Contributing

Contributions, issues, and feature requests are welcome. Feel free to open an issue to suggest new hydrological conditioning factors, spatial validation schemes, or remote-sensing modules.

## Citation

If you use this framework in academic research or engineering reports, click **"Cite this repository"** in the GitHub sidebar or use the BibTeX entry below:

```bibtex
@software{bharadiya_2026_urban_flood_geoai,
  author       = {Bharadiya, Apurv},
  title        = {Urban Flood Susceptibility GeoAI Framework},
  year         = 2026,
  version      = {1.0.0},
  publisher    = {GitHub},
  url          = {[https://github.com/Apurv-Bharadiya/urban-flood-susceptibility-geoai](https://github.com/Apurv-Bharadiya/urban-flood-susceptibility-geoai)}
}
```

## Author & Contact

**Apurv Bharadiya** — M.E. Scholar in Water Resources Engineering, L.D. College of Engineering (LDCE), Ahmedabad.  
**[ORCID](https://orcid.org/0009-0009-1556-0899)** · **[Google Scholar](https://scholar.google.com/citations?hl=en&user=_5eaeHAAAAAJ)** · **[ResearchGate](https://www.researchgate.net/profile/Apurv-Bharadiya?ev=hdr_xprf)** · **[LinkedIn](https://www.linkedin.com/in/apurv-bharadiya)**

## License

This project is distributed under the MIT License. See the `LICENSE` file for details.
