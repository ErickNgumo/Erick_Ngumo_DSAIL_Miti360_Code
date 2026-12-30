# Miti360: DSAIL research application notebooks
Erick Ngumo | December 2026

Open the notebooks in JupyterLab, VS Code or another Jupyter-compatible environment. Each notebook is standalone (only the two CSVs are required) and can be executed from top to bottom. The saved notebook outputs show the experiment results.

## Local setup
```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt jupyterlab
jupyter lab
```

1. 01_miti360_exploratory_analysis.ipynb — data checks, distributions, species frequencies, correlations, spatial flags and report figures.
2. 02_miti360_linear_regression.ipynb — identical five plot-grouped folds, baseline and linear models, metrics, sensitivity tests.
3. 03_miti360_nonlinear_models.ipynb — allometry, random forest, Gaussian process, interval coverage and comparison. This notebook exports held-out predictions and may take several minutes to run.

All analysis is exploratory; no independent external test site was used. Numerical model fitting may differ slightly across platforms.

## Data attribution
Original, unmodified Miti360 terrestrial metadata files, © 2025 Centre for Data Science and Artificial Intelligence (DSAIL), Dedan Kimathi University of Technology. CC BY 4.0: https://creativecommons.org/licenses/by/4.0/
Data: https://huggingface.co/datasets/DeKUT-DSAIL/miti360 (DOI 10.57967/hf/10483).
Documentation: https://github.com/DeKUT-DSAIL/miti360
Paper: Kiplimo et al. (2026), A Comprehensive Dataset for Improved Reforestation Monitoring, Scientific Data, https://doi.org/10.1038/s41597-026-08972-9
6f9bb45d0681ed3845b74684e23ddd7482bafb6aebb1f27733395092ca630182  tree_attributes_phase_1.csv
cf14542f2418f8131a153abc569a9a41438b0f0cc51cb8c544936732db0489fd  tree_attributes_phase_2.csv
