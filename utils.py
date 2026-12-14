import argparse
import csv
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import warnings

import numpy as np
import pandas as pd
import pywt
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

warnings.filterwarnings("ignore")

SEED = 42


def set_seeds(seed: int = SEED) -> None:
    np.random.seed(seed)
    try:
        import tensorflow as tf
        tf.random.set_seed(seed)
    except ImportError:
        pass


def parse_model_args(
    description: str = "Wind speed forecasting model",
    default_window_size: int = 48,
    default_horizon: int = 12,
    default_trials: int = 30,
) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--dataset", type=str, default=os.environ.get("DATASET_PATH", None),
        help="Path to the input CSV file (or DATASET_PATH env var)",
    )
    parser.add_argument(
        "--target_col", type=str, default=os.environ.get("TARGET_COLUMN", None),
        help="Target column name (or TARGET_COLUMN env var)",
    )
    parser.add_argument(
        "--window_size", type=int,
        default=int(os.environ.get("WINDOW_SIZE", default_window_size)),
        help="Historical window size (default: 48)",
    )
    parser.add_argument(
        "--horizon", type=int,
        default=int(os.environ.get("HORIZON", default_horizon)),
        help="Forecasting horizon H (default: 12)",
    )
    parser.add_argument(
        "--trials", type=int,
        default=int(os.environ.get("N_TRIALS", default_trials)),
        help="Number of Optuna trials (default: 30)",
    )
    parser.add_argument(
        "--output_dir", type=str,
        default=os.environ.get("OUTPUT_DIR", "outputs"),
        help="Output directory for CSV files (default: outputs)",
    )
    args, _ = parser.parse_known_args()
    return args


def load_series(
    dataset_path: Optional[str] = None,
    target_column: Optional[str] = None,
) -> Tuple[np.ndarray, str]:
    if dataset_path is None:
        dataset_path = os.environ.get("DATASET_PATH", None)

    candidates = [
        dataset_path,
        "data/dataset.csv",
        "dataset.csv",
        "dataset_1.csv",
        "../dataset.csv",
        "/content/dataset.csv",
    ]

    found_path = next((p for p in candidates if p and os.path.exists(p)), None)

    if found_path is None:
        # Synthetic fallback for quick testing when no CSV is provided
        print("[WARN] Dataset not found; generating synthetic series.")
        t = np.linspace(0, 100, 3000)
        dummy = 8.0 + 3.0 * np.sin(t) + 1.5 * np.cos(2.5 * t) + np.random.normal(0, 0.5, len(t))
        return np.maximum(0.1, dummy).astype(np.float32), "wind_speed_synthetic"

    df = pd.read_csv(found_path)
    print(f"Loaded dataset: {found_path} {df.shape}")

    col = target_column or os.environ.get("TARGET_COLUMN", None)
    if col is None or col not in df.columns:
        defaults = [
            "wind_speed",
            "High Wind Speed m/s",
            "speed",
            "Turbine1_Speed",
        ]
        col = next((c for c in defaults if c in df.columns), None)
        if col is None:
            num_cols = df.select_dtypes(include=[np.number]).columns
            if len(num_cols) == 0:
                raise ValueError(f"No numeric columns found in {found_path}.")
            col = num_cols[0]

    print(f"Target column: '{col}'")
    series = df[col].dropna().values.astype(np.float32)
    return series, col


def split_series_chronological(
    series: np.ndarray,
    train_ratio: float = 0.80,
    split_idx: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, int]:
    if split_idx is None:
        split_idx = int(len(series) * train_ratio)
    return series[:split_idx], series[split_idx:], split_idx


def reconstruct_filtered_window(
    window: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
    detail_levels: Tuple[int, ...] = (3,),
) -> np.ndarray:
    window = np.asarray(window, dtype=np.float64)
    coeffs = pywt.swt(window, wavelet, level=level, start_level=0, trim_approx=False)
    kept = set(detail_levels)
    partial = []
    for pos, (c_approx, c_detail) in enumerate(coeffs):
        detail_lvl = level - pos
        sel_detail = c_detail.copy() if detail_lvl in kept else np.zeros_like(c_detail)
        partial.append((c_approx.copy(), sel_detail))

    reconstructed = pywt.iswt(partial, wavelet)
    return np.asarray(reconstructed[: len(window)], dtype=np.float32)


def extract_swt_features(
    window: np.ndarray,
    wavelet: str = "db4",
    level: int = 3,
) -> np.ndarray:
    if len(window) % (2 ** level) != 0:
        raise ValueError(f"Window length ({len(window)}) must be divisible by 2^{level}.")
    # trim_approx=True returns [A_level, D_level, ..., D_1]
    coeffs = pywt.swt(window, wavelet, level=level, start_level=0, trim_approx=True)
    coeffs_f32 = [np.asarray(c, dtype=np.float32) for c in coeffs]
    return np.column_stack([np.asarray(window, dtype=np.float32)] + coeffs_f32)


def build_supervised_samples(
    series: np.ndarray,
    window_size: int,
    horizon: int,
    approach: str = "BASE",
    wavelet: str = "db4",
    level: int = 3,
    detail_levels: Tuple[int, ...] = (3,),
) -> Tuple[np.ndarray, np.ndarray]:
    n_samples = len(series) - window_size - horizon + 1
    if n_samples <= 0:
        raise ValueError(
            f"Series too short ({len(series)}) for window_size={window_size}, horizon={horizon}."
        )

    y = np.empty((n_samples, horizon), dtype=np.float32)
    key = approach.strip().lower()

    if key == "base":
        X = np.empty((n_samples, window_size), dtype=np.float32)
        for i in range(n_samples):
            X[i] = series[i : i + window_size]
            y[i] = series[i + window_size : i + window_size + horizon]
        return X, y

    if key in ("filtered", "filtering"):
        X = np.empty((n_samples, window_size), dtype=np.float32)
        for i in range(n_samples):
            win = series[i : i + window_size]
            X[i] = reconstruct_filtered_window(win, wavelet, level, detail_levels)
            y[i] = series[i + window_size : i + window_size + horizon]
        return X, y

    if key in ("augmented", "swt"):
        X = np.empty((n_samples, window_size, level + 2), dtype=np.float32)
        for i in range(n_samples):
            win = series[i : i + window_size]
            X[i] = extract_swt_features(win, wavelet, level)
            y[i] = series[i + window_size : i + window_size + horizon]
        return X, y

    raise ValueError(f"Unknown approach '{approach}'. Expected 'BASE', 'Filtered', or 'Augmented'.")


def smape_metric(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    denom = (np.abs(yt) + np.abs(yp)) / 2.0
    diff = np.abs(yt - yp)
    return float(np.mean(np.where(denom == 0, 0, diff / denom)) * 100.0)


def compute_step_metrics(y_true: np.ndarray, y_pred: np.ndarray, h_idx: int) -> Dict[str, float]:
    yt = np.asarray(y_true)[:, h_idx]
    yp = np.asarray(y_pred)[:, h_idx]
    return {
        "MAE": float(mean_absolute_error(yt, yp)),
        "RMSE": float(np.sqrt(mean_squared_error(yt, yp))),
        "R2": float(r2_score(yt, yp)),
        "SMAPE": float(smape_metric(yt, yp)),
    }


def compute_all_horizon_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, horizon: int
) -> List[Dict[str, Any]]:
    rows = []
    for h in range(horizon):
        m = compute_step_metrics(y_true, y_pred, h)
        m["horizon"] = h + 1
        rows.append(m)
    return rows


def save_test_predictions(
    output_dir: str,
    model_name: str,
    approach: str,
    horizon: int,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    timestamp: str,
) -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    filename = os.path.join(
        output_dir,
        f"predictions_Test_final_{model_name}_{approach}_H{horizon}_{timestamp}.csv",
    )

    header = ["Model", "Approach", "Partition", "Test_Sample"]
    for h in range(1, horizon + 1):
        header.extend([f"y_true_h{h}", f"y_pred_h{h}"])

    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        for i in range(len(y_true)):
            row = [model_name, approach, "Test_final", i]
            for h in range(horizon):
                row.append(f"{y_true[i, h]:.6f}")
                row.append(f"{y_pred[i, h]:.6f}")
            writer.writerow(row)

    print(f"Saved predictions: {filename}")
    return filename


def save_hyperparameters(
    output_dir: str,
    model_name: str,
    approach: str,
    horizon: int,
    best_params: Dict[str, Any],
    timestamp: str,
    extra_metrics: Optional[Dict[str, Any]] = None,
) -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    filename = os.path.join(
        output_dir,
        f"hyperparameters_{model_name}_{approach}_H{horizon}_{timestamp}.csv",
    )

    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Model", "Approach", "Horizon", "Parameter", "Value"])
        for k, v in best_params.items():
            writer.writerow([model_name, approach, horizon, k, v])
        if extra_metrics:
            for k, v in extra_metrics.items():
                writer.writerow([model_name, approach, horizon, k, v])

    print(f"Saved hyperparameters: {filename}")
    return filename


def save_horizon_metrics(
    output_dir: str,
    model_name: str,
    approach: str,
    horizon: int,
    cv_train_rows: List[Dict[str, Any]],
    cv_test_rows: List[Dict[str, Any]],
    test_final_rows: List[Dict[str, Any]],
    timestamp: str,
) -> str:
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    filename = os.path.join(
        output_dir,
        f"metrics_by_horizon_{model_name}_{approach}_H{horizon}_{timestamp}.csv",
    )

    with open(filename, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "Model", "Approach", "Horizon_Config", "Horizon_Step",
            "Partition", "MAE", "RMSE", "R2", "SMAPE",
        ])
        for h in range(horizon):
            for partition, rows in [
                ("CV_train", cv_train_rows),
                ("CV_test", cv_test_rows),
                ("Test_final", test_final_rows),
            ]:
                m = rows[h]
                writer.writerow([
                    model_name,
                    approach,
                    horizon,
                    h + 1,
                    partition,
                    f"{m['MAE']:.4f}",
                    f"{m['RMSE']:.4f}",
                    f"{m['R2']:.4f}",
                    f"{m['SMAPE']:.2f}",
                ])

    print(f"Saved horizon metrics: {filename}")
    return filename


def print_metrics_summary(
    model_name: str,
    approach: str,
    horizon: int,
    test_rows: List[Dict[str, Any]],
) -> None:
    print(f"\nResults: {model_name} | {approach} | H={horizon}")
    print(f"  {'Step (h)':>8} {'MAE (m/s)':>12} {'RMSE (m/s)':>12} {'R2':>10} {'SMAPE (%)':>12}")
    print(f"  {'-' * 58}")
    for m in test_rows:
        print(
            f"  {m['horizon']:>8} {m['MAE']:>12.4f} {m['RMSE']:>12.4f} "
            f"{m['R2']:>10.4f} {m['SMAPE']:>12.2f}"
        )
    mae_avg = np.mean([m["MAE"] for m in test_rows])
    rmse_avg = np.mean([m["RMSE"] for m in test_rows])
    r2_avg = np.mean([m["R2"] for m in test_rows])
    smape_avg = np.mean([m["SMAPE"] for m in test_rows])
    print(f"  {'-' * 58}")
    print(
        f"  {'AVERAGE':>8} {mae_avg:>12.4f} {rmse_avg:>12.4f} "
        f"{r2_avg:>10.4f} {smape_avg:>12.2f}\n"
    )
