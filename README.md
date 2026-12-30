# Miti360 tree-height estimation — DSAIL application
Erick Ngumo | December 2026

This archive contains the analysis scripts and original terrestrial metadata CSVs used for the report. No imagery or weather data is required. All results are exploratory, using five plot-grouped folds rather than a separate external test set.

## Reproduce
Python 3.11+ (tested with the package versions in requirements.txt). From this directory:
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python miti360_phase1.py
python miti360_phase2.py
python miti360_phase3.py --predictions phase3_predictions.csv
python miti360_phase1.py --predictions phase3_predictions.csv
```
Phase 1 prints descriptive statistics and saves figures/eda.png; with predictions it also creates figures/predicted.png.
Phase 2 prints baseline and linear cross-validation results, plus sensitivity analyses.
Phase 3 fits allometric, random forest and Gaussian process models and prints model scores, coverage and group-level results. It saves the held-out predictions if requested. Gaussian process fitting may take several minutes; small numerical differences may occur across platforms.

TH, CD and BD use the documented units (cm). Plot labels are parsed from filenames and held out together across phases. Species grouping and scaling are learned on each training fold. The GPS screen is an exploratory sensitivity rule, not an official dataset quality rule. The two survey phases are not matched at individual-tree level for this analysis.

## Data attribution
Unmodified CSV files from Miti360, © 2025 Centre for Data Science and Artificial Intelligence (DSAIL), Dedan Kimathi University of Technology. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
Source: https://huggingface.co/datasets/DeKUT-DSAIL/miti360 (DOI 10.57967/hf/10483), terrestrial/terrestrial.zip, Terrestrial/Phase_1/metadata/tree_attributes_phase_1.csv and Terrestrial/Phase_2/metadata/tree_attributes_phase_2.csv.
Documentation: https://github.com/DeKUT-DSAIL/miti360
Paper: Kiplimo et al. (2026), A Comprehensive Dataset for Improved Reforestation Monitoring, Scientific Data, https://doi.org/10.1038/s41597-026-08972-9

CSV SHA-256:
6f9bb45d0681ed3845b74684e23ddd7482bafb6aebb1f27733395092ca630182  tree_attributes_phase_1.csv
cf14542f2418f8131a153abc569a9a41438b0f0cc51cb8c544936732db0489fd  tree_attributes_phase_2.csv
