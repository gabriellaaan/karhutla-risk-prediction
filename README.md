# Wildfire Risk Prediction in the Eastern Region of Kalimantan Island

Comparing tree-based ensembles (Random Forest, XGBoost) with an attention-based deep learning model (TabNet) for predicting forest and land fire risk on a 1 km grid, with TabNet's attention masks used for local explanations.

[![Open 01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gabriellaaan/karhutla-risk-prediction/blob/main/notebooks/01_modeling_pipeline.ipynb)
[![Open 02 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gabriellaaan/karhutla-risk-prediction/blob/main/notebooks/02_validation_and_consensus.ipynb)
[![Open 03 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/gabriellaaan/karhutla-risk-prediction/blob/main/notebooks/03_hyperparameter_tuning_optuna.ipynb)

> Undergraduate thesis project, Data Science (Universitas Logistik dan Bisnis Internasional).

## Overview

| | |
|---|---|
| Study area | East Kalimantan and North Kalimantan |
| Unit of analysis | 1 km x 1 km grid cell per year, 2021-2025 |
| Observations | 994,153 grid-year rows (after removing rows with missing values; 2,187,875 raw rows) |
| Predictors | 10: temperature, soil moisture, precipitation, NDVI, elevation, slope, distance to road, distance to settlement, land cover, regency |
| Target | 1 if a satellite fire hotspot was detected in the cell-year, else 0 (fire = 2.95 % of the test split) |
| Models | Random Forest, XGBoost, TabNet |
| Tools | Python, Google Earth Engine, rasterio, scikit-learn, XGBoost, PyTorch TabNet, Optuna |

Predictors were exported from Google Earth Engine as one multi-band GeoTIFF per year; the notebooks start from those files.

## Results

Stratified 80:20 random split by year and target; test set = 198,831 rows (5,874 fire cells). Threshold 0.5.

| Model | AUC-ROC | Balanced acc. | Precision (fire) | Recall (fire) | F1 (fire) |
|---|---|---|---|---|---|
| Random Forest | **0.9077** | 0.8338 | 0.1107 | 0.8837 | 0.1968 |
| XGBoost | 0.9072 | 0.8295 | 0.1038 | 0.8939 | 0.1861 |
| TabNet | 0.8850* | 0.8090 | 0.0932 | 0.8781 | 0.1685 |

\* In this original run TabNet's early stopping monitored the test split (see *Known limitations*). Set `TABNET_VALIDATION = "internal"` in notebook 01 for a validation split taken from the training data.

**Full-consensus zones** (all three models predict fire, p >= 0.5): 38,258 grid-years, precision 0.1265, recall 0.8241, F1 0.2194 against 5,874 actual fire cells in the test split.

**Temporal check** (train 2021-2024, test 2025; fire rate 2.29 %):

| Model | AUC-ROC | Recall (fire) |
|---|---|---|
| Random Forest | 0.8144 | 0.3259 |
| XGBoost | 0.8086 | 0.4906 |
| TabNet | 0.7740 | 0.5215 |

## Hyperparameter tuning (Optuna)

`notebooks/03_hyperparameter_tuning_optuna.ipynb` tunes Random Forest, XGBoost and TabNet with Optuna (TPE sampler) and compares the tuned models with the manual settings of notebook 01 on the same test split.

* **No test leakage.** Trials are scored on a validation split taken from the training rows; the test split is used once, after tuning. TabNet early stopping also uses the validation split.
* **Objective:** validation AUC-ROC (independent of the 0.5 threshold). Average precision is logged for every trial.
* **Searched:** tree count/depth/leaf size/feature sampling (RF); learning rate, depth, child weight, row and column subsampling, `gamma`, L1/L2 regularisation, with the number of trees set by early stopping (XGBoost); width, number of steps, `gamma`, GLU layers, sparsity loss, momentum, mask type, learning rate and batch sizes (TabNet).
* **Not searched:** class-imbalance handling stays as in notebook 01, so precision and recall at p >= 0.5 remain comparable with the tables above.
* **Speed and resuming:** trials fit on a stratified subsample (`TUNE_SAMPLE`); TabNet trials are pruned; studies are stored in SQLite so an interrupted Colab session resumes.
* **Validation scheme:** `TUNE_VALIDATION = "random"` (default, same protocol as the main experiment) or `"temporal"` (validate on the latest training year). A gain under `"random"` inherits the optimism described below and does not show better generalisation to new years.

The notebook prints a manual-vs-Optuna comparison table and writes the selected settings to `outputs/best_params.json`.

### Result: the gain does not carry over to a new year

Scores below are AUC-ROC and average precision (AP), which do not depend on the 0.5 threshold. A random ranking would score an AP equal to the share of fire cells (2.95 % in the random test split, 2.29 % in 2025).

**Random split** (same test split as the main experiment, 198,831 rows). The manual column is notebook 01's settings retrained in notebook 03.

| Model | AUC manual | AUC Optuna | AP manual | AP Optuna |
|---|---|---|---|---|
| Random Forest | 0.9086 | 0.9635 | 0.2585 | 0.4801 |
| XGBoost | 0.9075 | 0.9758 | 0.2496 | 0.5804 |
| TabNet | 0.8809 | 0.8955 | 0.1794 | 0.2147 |

**Temporal check** (train 2021-2024, test 2025, 198,825 rows). Same protocol as the main experiment (class weights, no undersampling), so these numbers are not comparable with the temporal table above, which comes from notebook 02. TabNet was not re-run for this check.

| Model | AUC manual | AUC Optuna | AP manual | AP Optuna |
|---|---|---|---|---|
| Random Forest | 0.8139 | 0.8180 | 0.0850 | 0.0910 |
| XGBoost | 0.8201 | 0.8130 | 0.0861 | 0.0845 |

**Reading.** Tuning raised the random-split AUC of the tree models by 0.055 (RF) and 0.068 (XGBoost), but left the 2025 AUC essentially unchanged (+0.004 RF, -0.007 XGBoost). With one seed, one test year and no confidence intervals, differences of this size are noise. The selected models are deeper than the manual ones (RF `max_depth` 24; XGBoost `max_depth` 10 with 1,000 trees, all at the edge of the search range). Because 99.9 % of the test cells also appear in training in other years, deeper models profit from recognising cells they have already seen, which a new year does not reward.

Consequences:

* The headline tables above keep the **manual** settings.
* The random split is not suitable for choosing hyperparameters in this project. The tuned settings were selected on it and are reported for transparency, not as a recommendation.
* Possible next steps: repeat the search with `TUNE_VALIDATION = "temporal"` and wider ranges (XGBoost reached the 1,000-tree cap; TabNet stopped at epoch 29 of 30 in both settings).

## Known limitations

These are documented so the numbers can be read in context.

* **Low precision at p >= 0.5.** Fire cells are about 3 % of the data, so even with class weights each model produces many false alarms (precision around 0.10) for high recall. The outputs are best read as relative risk rankings, not as binary alerts.
* **Random split is optimistic.** 99.9 % of the test cells also appear in the training data in other years, and neighbouring cells are spatially correlated. The temporal check is the stricter test, and its scores are lower.
* **The temporal check is not like-for-like with the main experiment.** It uses random undersampling, library-default hyperparameters for RF and XGBoost, and a different TabNet configuration (see notebook 02). Treat it as a robustness check, not as a controlled comparison.
* **TabNet early stopping in the original run used the test split** to select the best epoch, which can bias TabNet's test metrics slightly upward. Random Forest and XGBoost are not affected.
* **The headline results use manually set hyperparameters** (notebook 01). An Optuna search (notebook 03) raised the random-split scores but not the 2025 scores, so the tables above keep the manual settings (see *Hyperparameter tuning*).

## Repository structure

```
notebooks/
  01_modeling_pipeline.ipynb          raster -> table, cleaning, training, evaluation, consensus zones
  02_validation_and_consensus.ipynb   grid overlap, temporal split, calibration, regency tables
  03_hyperparameter_tuning_optuna.ipynb  Optuna search for RF / XGBoost / TabNet, tuned vs manual comparison
requirements.txt
```

## Reproducing the results

The data are not included (size, and derived from third-party products), so the notebooks are meant to be read, or re-run once you have the rasters.

1. Open a notebook in Colab with the badge above (or clone the repository).
2. Provide the yearly GeoTIFFs `Raster_Skripsi_Final_V2_<year>.tif` (bands in the order listed in notebook 01) in `BASE_DIR`.
3. Authenticate Google Earth Engine and set your project: `export GEE_PROJECT=<your-project-id>` (in Colab, change the `GEE_PROJECT` default in the configuration cell).
4. Run notebook 01, then notebook 02.
5. Optional: run notebook 03 (needs the files saved by notebook 01; the search can take hours on CPU, so a GPU runtime helps for TabNet).

The Earth Engine export script that produces the GeoTIFFs is not part of this repository yet.

## Author

Gabriella Mustika Anugraheni - [GitHub](https://github.com/gabriellaaan) - [Tableau Public](https://public.tableau.com/app/profile/alle/vizzes)
