import time
import warnings

import numpy as np
import optuna
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.statespace.sarimax import SARIMAX

from utils import (
    SEED,
    compute_all_horizon_metrics,
    load_series,
    parse_model_args,
    print_metrics_summary,
    save_horizon_metrics,
    save_hyperparameters,
    save_test_predictions,
    set_seeds,
    split_series_chronological,
)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL = "SARIMA"
APPROACH = "BASE"
HORIZON = 12
SEASONAL_PERIOD = 24
CV_FOLDS = 5


def forecast_sarima_block(history, steps, order, seasonal_order):
    try:
        mod = SARIMAX(
            history,
            order=order,
            seasonal_order=seasonal_order,
            enforce_stationarity=True,
            enforce_invertibility=True,
        )
        res = mod.fit(disp=False, maxiter=150)
        fc = res.forecast(steps=steps)
        if np.any(np.isnan(fc)) or np.any(np.isinf(fc)):
            return None
        return np.asarray(fc, dtype=np.float32)
    except Exception:
        return None


def rolling_origin_eval(series_eval, horizon, order, seasonal_order, max_windows=200):
    n = len(series_eval)
    min_history = max(5 * SEASONAL_PERIOD, 50)
    if n <= min_history + horizon:
        return None, None

    y_trues, y_preds = [], []
    # Non-overlapping windows to keep SARIMA runtime manageable
    indices = list(range(min_history, n - horizon + 1, horizon))
    if len(indices) > max_windows:
        stride = len(indices) // max_windows
        indices = indices[::stride]

    for idx in indices:
        hist = series_eval[:idx]
        tgt = series_eval[idx : idx + horizon]
        pred = forecast_sarima_block(hist, horizon, order, seasonal_order)
        if pred is None:
            # Persistence fallback when SARIMA fails to converge
            pred = np.full(horizon, hist[-1], dtype=np.float32)
        y_trues.append(tgt)
        y_preds.append(pred)

    return np.array(y_trues, dtype=np.float32), np.array(y_preds, dtype=np.float32)


def main():
    args = parse_model_args(
        description=f"{MODEL} ({APPROACH})",
        default_window_size=48,
        default_horizon=HORIZON,
        default_trials=30,
    )
    horizon = args.horizon
    n_trials = args.trials
    output_dir = args.output_dir

    set_seeds(SEED)
    start_time = time.perf_counter()
    print(f"Starting {MODEL} ({APPROACH}) | H={horizon}")

    series, _ = load_series(dataset_path=args.dataset, target_column=args.target_col)
    train_ser, test_ser, _ = split_series_chronological(series, train_ratio=0.80)
    print(f"Series length: {len(series)} | Train: {len(train_ser)} | Test: {len(test_ser)}")

    def objective(trial):
        p = trial.suggest_categorical("p", [0, 1, 2])
        d = trial.suggest_categorical("d", [0, 1])
        q = trial.suggest_categorical("q", [0, 1, 2])
        P = trial.suggest_categorical("P", [0, 1])
        D = trial.suggest_categorical("D", [0, 1])
        Q = trial.suggest_categorical("Q", [0, 1])

        if (p + q + P + Q) > 4 or (p + d + q + P + D + Q) == 0:
            raise optuna.TrialPruned()

        order = (p, d, q)
        seasonal_order = (P, D, Q, SEASONAL_PERIOD)

        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        fold_rmses = []

        for tr_idx, va_idx in tscv.split(train_ser):
            tr_sub = train_ser[tr_idx]
            va_sub = train_ser[va_idx]
            if len(va_sub) < horizon:
                continue

            val_size = min(len(va_sub), horizon * 10)
            hist = tr_sub[-max(3 * SEASONAL_PERIOD, 100):]
            tgt = va_sub[:val_size]

            y_t, y_p = rolling_origin_eval(
                np.concatenate([hist, tgt]), horizon, order, seasonal_order, max_windows=5
            )
            if y_t is None or len(y_t) == 0:
                raise optuna.TrialPruned()

            fold_rmses.append(np.sqrt(np.mean((y_t - y_p) ** 2)))

        if not fold_rmses:
            raise optuna.TrialPruned()
        return float(np.mean(fold_rmses))

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study.optimize(objective, n_trials=n_trials, timeout=600)

    best_params = study.best_params
    best_order = (best_params["p"], best_params["d"], best_params["q"])
    best_seasonal = (best_params["P"], best_params["D"], best_params["Q"], SEASONAL_PERIOD)
    print(f"Best order: {best_order}, seasonal: {best_seasonal} | CV RMSE: {study.best_value:.4f}")

    tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
    cv_tr_acc = [{k: [] for k in ("MAE", "RMSE", "R2", "SMAPE")} for _ in range(horizon)]
    cv_te_acc = [{k: [] for k in ("MAE", "RMSE", "R2", "SMAPE")} for _ in range(horizon)]

    for tr_idx, va_idx in tscv.split(train_ser):
        tr_fold = train_ser[tr_idx]
        va_fold = train_ser[va_idx]

        tail_len = int(len(tr_fold) * 0.20)
        tr_eval = tr_fold[-tail_len:] if tail_len > horizon * 2 else tr_fold
        y_tr_t, y_tr_p = rolling_origin_eval(tr_eval, horizon, best_order, best_seasonal, max_windows=20)
        if y_tr_t is not None and len(y_tr_t) > 0:
            m_tr = compute_all_horizon_metrics(y_tr_t, y_tr_p, horizon)
            for h in range(horizon):
                for k in ("MAE", "RMSE", "R2", "SMAPE"):
                    cv_tr_acc[h][k].append(m_tr[h][k])

        concat_va = np.concatenate([tr_fold[-100:], va_fold])
        y_va_t, y_va_p = rolling_origin_eval(concat_va, horizon, best_order, best_seasonal, max_windows=20)
        if y_va_t is not None and len(y_va_t) > 0:
            m_va = compute_all_horizon_metrics(y_va_t, y_va_p, horizon)
            for h in range(horizon):
                for k in ("MAE", "RMSE", "R2", "SMAPE"):
                    cv_te_acc[h][k].append(m_va[h][k])

    cv_train_rows, cv_test_rows = [], []
    for h in range(horizon):
        tr_m = {k: float(np.mean(cv_tr_acc[h][k])) if cv_tr_acc[h][k] else 0.0 for k in ("MAE", "RMSE", "R2", "SMAPE")}
        te_m = {k: float(np.mean(cv_te_acc[h][k])) if cv_te_acc[h][k] else 0.0 for k in ("MAE", "RMSE", "R2", "SMAPE")}
        tr_m["horizon"] = h + 1
        te_m["horizon"] = h + 1
        cv_train_rows.append(tr_m)
        cv_test_rows.append(te_m)

    test_eval_series = np.concatenate([train_ser[-200:], test_ser])
    y_test_true, y_test_pred = rolling_origin_eval(
        test_eval_series, horizon, best_order, best_seasonal, max_windows=500
    )

    test_final_rows = compute_all_horizon_metrics(y_test_true, y_test_pred, horizon)
    print_metrics_summary(MODEL, APPROACH, horizon, test_final_rows)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_test_predictions(output_dir, MODEL, APPROACH, horizon, y_test_true, y_test_pred, timestamp)
    save_hyperparameters(
        output_dir, MODEL, APPROACH, horizon, best_params, timestamp,
        extra_metrics={"best_cv_rmse": f"{study.best_value:.4f}", "seasonal_period": SEASONAL_PERIOD},
    )
    save_horizon_metrics(
        output_dir, MODEL, APPROACH, horizon, cv_train_rows, cv_test_rows, test_final_rows, timestamp
    )

    print(f"Finished {MODEL} ({APPROACH}) in {time.perf_counter() - start_time:.1f}s")


if __name__ == "__main__":
    main()
