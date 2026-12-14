# Wavelet-based short-term wind speed forecasting

Code for the paper *On the Effectiveness of Wavelet-Based Signal Reconstruction and Feature Augmentation for Short-Term Wind Speed Forecasting*.

This repository implements 12 multi-step wind speed forecasting models using an hourly historical window of `w = 48` observations and a forecasting horizon of `H = 12` steps. Each script builds sliding windows from a univariate wind speed column, applies Stationary Wavelet Transform (SWT, `db4`, level 3) independently per window to avoid look-ahead leakage, tunes hyperparameters with Optuna (TPE and Hyperband) over 5-fold expanding time-series cross-validation, and evaluates the selected configuration on a chronological 80/20 train/test split.

## Models

| # | Script | Model | Preprocessing | Notes |
| :---: | :--- | :--- | :--- | :--- |
| 01 | `01_sarima_base.py` | SARIMA | Base | Rolling-origin evaluation, seasonal period `s = 24`. |
| 02 | `02_xgb_base.py` | XGBoost | Base | Native MIMO (`multi_output_tree`), CUDA or CPU. |
| 03 | `03_xgb_filtered.py` | XGBoost | Filtered | Partial SWT reconstruction (`A3 + D3`). |
| 04 | `04_xgb_augmented.py` | XGBoost | Augmented | Flattened `[X, A3, D3, D2, D1]` (`5w` features). |
| 05 | `05_svr_base.py` | SVR | Base | Direct multi-output (12 regressors), cuML GPU or scikit-learn. |
| 06 | `06_svr_filtered.py` | SVR | Filtered | Partial SWT reconstruction (`A3 + D3`). |
| 07 | `07_svr_augmented.py` | SVR | Augmented | Flattened `[X, A3, D3, D2, D1]` (`5w` features). |
| 08 | `08_cnnlstm_base.py` | CNN-LSTM | Base | 1-channel input `(w, 1)`, Conv1D-Conv1D-LSTM-Dropout-Dense(`H`). |
| 09 | `09_cnnlstm_filtered.py` | CNN-LSTM | Filtered | 1-channel filtered input `(w, 1)`. |
| 10 | `10_cnnlstm_augmented.py` | CNN-LSTM | Augmented | 5-channel input `(w, 5)`. |
| 11 | `11_stacked_svr.py` | Stacked SVR | Ensemble | Level-0 OOF predictions combined by an SVR meta-learner. |
| 12 | `12_stacked_xgb.py` | Stacked XGB | Ensemble | Level-0 OOF predictions combined by an XGBoost meta-learner. |

## Setup

```bash
pip install -r requirements.txt
```

For GPU-accelerated SVR (optional, Linux/Colab with CUDA 12):

```bash
pip install cudf-cu12 cuml-cu12 --extra-index-url=https://pypi.nvidia.com
```

If `cuml` is not installed, SVR scripts fall back to `scikit-learn`.

## Usage

Run all 12 models sequentially:

```bash
python run_all.py --dataset path/to/dataset.csv --target_col "High Wind Speed m/s"
```

Run a single model or a model family:

```bash
python run_all.py --model 4 --dataset path/to/dataset.csv --target_col "High Wind Speed m/s"
python run_all.py --model xgb --dataset path/to/dataset.csv --target_col "High Wind Speed m/s"
```

Or run an individual script directly:

```bash
python 04_xgb_augmented.py --dataset path/to/dataset.csv --target_col "High Wind Speed m/s" --window_size 48 --horizon 12 --trials 30
```

Aggregate test metrics across all generated prediction files:

```bash
python compute_metrics.py --outputs_dir outputs
```

Run the Moving Block Bootstrap and Compact Letter Display (CLD) statistical comparison:

```bash
python statistical_analysis.py --outputs_dir outputs
```

For Google Colab, open `run_colab.ipynb` with a GPU runtime enabled.

## Outputs

Each run writes three CSV files into `outputs/` (or the path passed via `--output_dir`):

- `predictions_Test_final_<model>_<approach>_H<H>_<timestamp>.csv`: actual (`y_true_h1..h12`) and predicted (`y_pred_h1..h12`) values on the 20% test split.
- `hyperparameters_<model>_<approach>_H<H>_<timestamp>.csv`: best parameters found during CV tuning.
- `metrics_by_horizon_<model>_<approach>_H<H>_<timestamp>.csv`: MAE, RMSE, R2, and SMAPE per horizon step across `CV_train`, `CV_test`, and `Test_final`.
