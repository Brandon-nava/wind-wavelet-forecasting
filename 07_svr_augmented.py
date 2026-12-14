import gc
import time
import warnings

import numpy as np
import optuna
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

from utils import (
    SEED,
    build_supervised_samples,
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

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL = "SVR"
APPROACH = "Augmented"
WINDOW_SIZE = 48
HORIZON = 12
CV_FOLDS = 5
RESOURCE_FRACTIONS = (0.25, 0.50, 1.00)

try:
    import cupy as cp
    from cuml.svm import SVR as CuMLSVR
    USE_CUML = True
except Exception:
    USE_CUML = False
    from sklearn.svm import SVR as SklearnSVR


def build_svr(params):
    kernel = params["kernel"]
    C = params["C"]
    epsilon = params["epsilon"]
    gamma = params.get("gamma", "scale")
    degree = params.get("degree", 3)
    coef0 = params.get("coef0", 0.0)

    if USE_CUML:
        return CuMLSVR(
            kernel=kernel, C=C, epsilon=epsilon, gamma=gamma,
            degree=degree, coef0=coef0, max_iter=100000,
        )
    return SklearnSVR(
        kernel=kernel, C=C, epsilon=epsilon, gamma=gamma,
        degree=degree, coef0=coef0, max_iter=20000, cache_size=200,
    )


def fit_predict_direct_svr(params, X_train, y_train, X_eval, horizon):
    preds = np.empty((len(X_eval), horizon), dtype=np.float32)
    for h in range(horizon):
        reg = build_svr(params)
        reg.fit(X_train, y_train[:, h])
        preds[:, h] = np.asarray(reg.predict(X_eval), dtype=np.float32).ravel()
        del reg

    if USE_CUML:
        try:
            cp.get_default_memory_pool().free_all_blocks()
        except Exception:
            pass
    return preds


def main():
    args = parse_model_args(
        description=f"{MODEL} ({APPROACH})",
        default_window_size=WINDOW_SIZE,
        default_horizon=HORIZON,
        default_trials=30,
    )
    window_size = args.window_size
    horizon = args.horizon
    n_trials = args.trials
    output_dir = args.output_dir

    set_seeds(SEED)
    start_time = time.perf_counter()
    backend = "RAPIDS cuML (GPU)" if USE_CUML else "scikit-learn (CPU)"
    print(f"Starting {MODEL} ({APPROACH}) | w={window_size}, H={horizon}, backend={backend}")

    series, _ = load_series(dataset_path=args.dataset, target_column=args.target_col)
    train_ser, test_ser, _ = split_series_chronological(series, train_ratio=0.80)

    X_tr_3d, y_tr_final = build_supervised_samples(
        train_ser, window_size, horizon, approach=APPROACH, wavelet="db4", level=3
    )
    X_te_3d, y_te_final = build_supervised_samples(
        test_ser, window_size, horizon, approach=APPROACH, wavelet="db4", level=3
    )
    # Flatten [X, A3, D3, D2, D1] to (N, window_size * 5) for SVR
    X_tr_raw = X_tr_3d.reshape(len(X_tr_3d), -1)
    X_te_raw = X_te_3d.reshape(len(X_te_3d), -1)
    print(f"X_train (augmented): {X_tr_raw.shape} | X_test: {X_te_raw.shape}")

    def objective(trial):
        kernel = trial.suggest_categorical("kernel", ["rbf", "linear", "poly"])
        C = trial.suggest_categorical("C", [0.1, 1.0, 10.0, 100.0])
        epsilon = trial.suggest_categorical("epsilon", [0.01, 0.05, 0.1, 0.5])
        params = {"kernel": kernel, "C": C, "epsilon": epsilon}

        if kernel in ("rbf", "poly"):
            params["gamma"] = trial.suggest_categorical("gamma", ["scale", "auto", 0.001, 0.01, 0.1])
        if kernel == "poly":
            params["degree"] = trial.suggest_categorical("degree", [2, 3])
            params["coef0"] = trial.suggest_categorical("coef0", [0.0, 0.1, 0.5])

        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        folds = []
        for tr_idx, va_idx in tscv.split(X_tr_raw):
            sc_X = StandardScaler()
            X_tr_fold = sc_X.fit_transform(X_tr_raw[tr_idx])
            X_va_fold = sc_X.transform(X_tr_raw[va_idx])

            sc_y = StandardScaler()
            y_tr_fold = sc_y.fit_transform(y_tr_final[tr_idx].reshape(-1, horizon))
            folds.append((X_tr_fold, X_va_fold, y_tr_fold, sc_y, va_idx))

        for step_idx, fraction in enumerate(RESOURCE_FRACTIONS):
            fold_rmses = []
            for X_f_tr, X_f_va, y_f_tr, sc_y, va_idx in folds:
                n_sub = int(len(X_f_tr) * fraction)
                preds_sc = fit_predict_direct_svr(params, X_f_tr[:n_sub], y_f_tr[:n_sub], X_f_va, horizon)
                preds_real = sc_y.inverse_transform(preds_sc)
                fold_rmses.append(np.sqrt(mean_squared_error(y_tr_final[va_idx].ravel(), preds_real.ravel())))

            trial.report(float(np.mean(fold_rmses)), step=step_idx)
            if trial.should_prune():
                del folds
                gc.collect()
                raise optuna.TrialPruned()

        del folds
        gc.collect()
        return float(np.mean(fold_rmses))

    pruner = optuna.pruners.HyperbandPruner(
        min_resource=1, max_resource=len(RESOURCE_FRACTIONS), reduction_factor=3
    )
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED), pruner=pruner
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    best_params = study.best_params
    print(f"Best params: {best_params} | CV RMSE: {study.best_value:.4f}")

    tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
    cv_tr_acc = [{k: [] for k in ("MAE", "RMSE", "R2", "SMAPE")} for _ in range(horizon)]
    cv_te_acc = [{k: [] for k in ("MAE", "RMSE", "R2", "SMAPE")} for _ in range(horizon)]

    for tr_idx, va_idx in tscv.split(X_tr_raw):
        sc_X = StandardScaler()
        X_fold_tr = sc_X.fit_transform(X_tr_raw[tr_idx])
        X_fold_va = sc_X.transform(X_tr_raw[va_idx])

        sc_y = StandardScaler()
        y_fold_tr_sc = sc_y.fit_transform(y_tr_final[tr_idx].reshape(-1, horizon))

        p_tr = sc_y.inverse_transform(fit_predict_direct_svr(best_params, X_fold_tr, y_fold_tr_sc, X_fold_tr, horizon))
        p_va = sc_y.inverse_transform(fit_predict_direct_svr(best_params, X_fold_tr, y_fold_tr_sc, X_fold_va, horizon))

        m_tr = compute_all_horizon_metrics(y_tr_final[tr_idx], p_tr, horizon)
        m_va = compute_all_horizon_metrics(y_tr_final[va_idx], p_va, horizon)

        for h in range(horizon):
            for k in ("MAE", "RMSE", "R2", "SMAPE"):
                cv_tr_acc[h][k].append(m_tr[h][k])
                cv_te_acc[h][k].append(m_va[h][k])

    cv_train_rows, cv_test_rows = [], []
    for h in range(horizon):
        tr_m = {k: float(np.mean(cv_tr_acc[h][k])) for k in ("MAE", "RMSE", "R2", "SMAPE")}
        te_m = {k: float(np.mean(cv_te_acc[h][k])) for k in ("MAE", "RMSE", "R2", "SMAPE")}
        tr_m["horizon"] = h + 1
        te_m["horizon"] = h + 1
        cv_train_rows.append(tr_m)
        cv_test_rows.append(te_m)

    sc_X_final = StandardScaler()
    X_tr_scaled = sc_X_final.fit_transform(X_tr_raw)
    X_te_scaled = sc_X_final.transform(X_te_raw)

    sc_y_final = StandardScaler()
    y_tr_scaled = sc_y_final.fit_transform(y_tr_final.reshape(-1, horizon))

    preds_test = sc_y_final.inverse_transform(
        fit_predict_direct_svr(best_params, X_tr_scaled, y_tr_scaled, X_te_scaled, horizon)
    )
    test_final_rows = compute_all_horizon_metrics(y_te_final, preds_test, horizon)
    print_metrics_summary(MODEL, APPROACH, horizon, test_final_rows)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_test_predictions(output_dir, MODEL, APPROACH, horizon, y_te_final, preds_test, timestamp)
    save_hyperparameters(
        output_dir, MODEL, APPROACH, horizon, best_params, timestamp,
        extra_metrics={"best_cv_rmse": f"{study.best_value:.4f}", "backend": backend, "window_size": window_size},
    )
    save_horizon_metrics(
        output_dir, MODEL, APPROACH, horizon, cv_train_rows, cv_test_rows, test_final_rows, timestamp
    )

    print(f"Finished {MODEL} ({APPROACH}) in {time.perf_counter() - start_time:.1f}s")


if __name__ == "__main__":
    main()
