# Metrology-Aware Machine Learning of Experimental Hull, Propeller and Rudder Loads (KCS)

Reproducible analysis pipeline, verified R1 result tables, and 600-DPI figure-generation scripts accompanying the manuscript:

> **Metrology-Aware Machine Learning of Experimental Hull, Propeller and Rudder Loads for a Container Ship in Regular Waves** (Manuscript ID: JoE-4575, Revision R1)

## Source Experimental Data
The raw towing-tank records (49 runs across IMU, Lasso, and National Instruments DAQs) are **not** bundled in this repository. Download them directly from the official open-access archive under CC BY licence:
- Hosseinzadeh, S., Turnock, S., Lee, H., & Olvera, R. (2024). *Experimental dataset of a model-scale ship in calm water and waves* [Dataset]. University of Southampton ePrints. https://doi.org/10.5258/SOTON/D3076

## Repository Contents
| Path | Description |
| :--- | :--- |
| `01_extract_and_audit.py` | Multi-DAQ cumulative-distance alignment, 171-plateau extraction (hull, propeller, rudder), Type A + Type B metrology uncertainty budget, and encounter-phase jitter propagation. |
| `02_run_r1_models.py` | Repeated $3 \times 5$ grouped CV (`SEED = 20260809`) across 7 model families (Physics-Parametric, Ridge, expanded PIELM, MO-ExtraTrees, expanded ARD LR-MTGP, kNN, Training-Mean), 5,000-replicate paired group bootstrap, rudder-load CV, $J$-grounded thrust–torque screen sweep ($2.0\times$–$4.0\times$), like-for-like 34-group audit, and regularized Mahalanobis support distance. |
| `03_make_figures_r1.py` | Reproduces updated publication figures (`Figure_01`, `Figure_05`, `Figure_06`) in editable `.svg` and 600-DPI `.png` formats. |
| `04_build_manuscript_r1.py` | Compiles the R1 Word manuscript with native OMML equations (requires `pandoc`). |
| `results/` | Verified CSV/JSON outputs generated from the raw towing-tank archive. |
| `figs/` | Editable `.svg` masters and 600-DPI `.png` figures. |

## Quick Start (Reproducing All Results)
```bash
# 1. Install Python dependencies (Python 3.10+)
pip install -r requirements.txt

# 2. Place the downloaded Southampton folders (Raw Data_IMU/, Raw Data_Lasso/, Raw Data_NI/) inside ./RAWDATA/
export KCS_RAW_DIR=./RAWDATA
export KCS_OUT_DIR=./results
export KCS_FIG_DIR=./figs

# 3. Run the full pipeline in order
python 01_extract_and_audit.py
python 02_run_r1_models.py
python 03_make_figures_r1.py
```
*(On Windows PowerShell, replace `export VAR=val` with `$env:VAR="val"`.)*
