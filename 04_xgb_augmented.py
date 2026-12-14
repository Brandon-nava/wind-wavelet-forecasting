import gc
import time
import warnings

import numpy as np
import optuna
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler
from xgboost import XGBRegressor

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

MODEL = "XGBoost"
APPROACH = "Augmented"
WINDOW_SIZE = 48
HORIZON = 12
CV_FOLDS = 5
MIN_TREES = 50
MAX_TREES = 500
MULTI_STRATEGY = "multi_output_tree"


def detect_device():
    try:
        rng = np.random.default_rng(0)
        probe = XGBRegressor(
            n_estimators=2, tree_method="hist", multi_strategy=MULTI_STRATEGY, device="cuda"
        )
        probe.fit(rng.random((32, 4), dtype=np.float32), rng.random((32, 2), dtype=np.float32))
        probe.predict(rng.random((32, 4), dtype=np.float32))
        del probe
        return "cuda"
    except Exception:
        return "cpu"


DEVICE = detect_device()


def build_xgb(params, horizon, device=DEVICE):
    kwargs = dict(
        n_estimators=params["n_estimators"],
        max_depth=params["max_depth"],
        learning_rate=params["learning_rate"],
        subsample=params["subsample"],
        colsample_bytree=params["colsample_bytree"],
        reg_alpha=params["reg_alpha"],
        reg_lambda=params["reg_lambda"],
        min_child_weight=params["min_child_weight"],
        tree_method="hist",
        device=device,
        random_state=SEED,
        n_jobs=-1,
    )
    if horizon > 1:
        kwargs["multi_strategy"] = MULTI_STRATEGY
    return XGBRegressor(**kwargs)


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
    print(f"Starting {MODEL} ({APPROACH}) | w={window_size}, H={horizon}, device={DEVICE}")

    series, _ = load_series(dataset_path=args.dataset, target_column=args.target_col)
    train_ser, test_ser, _ = split_series_chronological(series, train_ratio=0.80)

    X_tr_3d, y_tr_final = build_supervised_samples(
        train_ser, window_size, horizon, approach=APPROACH, wavelet="db4", level=3
    )
    X_te_3d, y_te_final = build_supervised_samples(
        test_ser, window_size, horizon, approach=APPROACH, wavelet="db4", level=3
    )
    # Flatten [X, A3, D3, D2, D1] to (N, window_size * 5) for tree models
    X_tr_raw = X_tr_3d.reshape(len(X_tr_3d), -1)
    X_te_raw = X_te_3d.reshape(len(X_te_3d), -1)
    print(f"X_train (augmented): {X_tr_raw.shape} | X_test: {X_te_raw.shape}")

    def objective(trial):
        n_estimators = trial.suggest_int("n_estimators", MIN_TREES, MAX_TREES, step=50)
        params = {
            "n_estimators": n_estimators,
            "max_depth": trial.suggest_categorical("max_depth", [3, 4, 5, 6, 8]),
            "learning_rate": trial.suggest_categorical("learning_rate", [1e-3, 1e-2, 0.05, 0.1, 0.2]),
            "subsample": trial.suggest_categorical("subsample", [0.6, 0.7, 0.8, 1.0]),
            "colsample_bytree": trial.suggest_categorical("colsample_bytree", [0.6, 0.7, 0.8, 1.0]),
            "reg_alpha": trial.suggest_categorical("reg_alpha", [0.0, 0.01, 0.1, 1.0]),
            "reg_lambda": trial.suggest_categorical("reg_lambda", [0.5, 1.0, 2.0, 5.0]),
            "min_child_weight": trial.suggest_categorical("min_child_weight", [1, 3, 5, 10]),
        }

        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        folds = []
        for tr_idx, va_idx in tscv.split(X_tr_raw):
            sc_X = MinMaxScaler()
            X_fold_tr = sc_X.fit_transform(X_tr_raw[tr_idx])
            X_fold_va = sc_X.transform(X_tr_raw[va_idx])

            sc_y = MinMaxScaler()
            y_fold_tr = sc_y.fit_transform(y_tr_final[tr_idx].reshape(-1, horizon))
            folds.append((X_fold_tr, X_fold_va, y_fold_tr, sc_y, va_idx))

        rungs = list(range(MIN_TREES, n_estimators + 1, 50))
        if rungs[-1] != n_estimators:
            rungs.append(n_estimators)

        xgb_kwargs = dict(
            max_depth=params["max_depth"],
            learning_rate=params["learning_rate"],
            subsample=params["subsample"],
            colsample_bytree=params["colsample_bytree"],
            reg_alpha=params["reg_alpha"],
            reg_lambda=params["reg_lambda"],
            min_child_weight=params["min_child_weight"],
            tree_method="hist",
            device=DEVICE,
            random_state=SEED,
            n_jobs=-1,
        )
        if horizon > 1:
            xgb_kwargs["multi_strategy"] = MULTI_STRATEGY

        boosters = [None] * CV_FOLDS
        fold_rmses = [None] * CV_FOLDS
        rung_prev = 0

        for rung in rungs:
            n_extra = rung - rung_prev
            for k, (X_f_tr, X_f_va, y_f_tr, sc_y_cv, va_idx) in enumerate(folds):
                model_inc = XGBRegressor(n_estimators=n_extra, **xgb_kwargs)
                model_inc.fit(X_f_tr, y_f_tr, xgb_model=boosters[k])
                boosters[k] = model_inc.get_booster()

                preds_sc = model_inc.predict(X_f_va).reshape(-1, horizon)
                preds_real = sc_y_cv.inverse_transform(preds_sc)
                fold_rmses[k] = np.sqrt(mean_squared_error(y_tr_final[va_idx].ravel(), preds_real.ravel()))

            rung_prev = rung
            trial.report(float(np.mean(fold_rmses)), step=rung)
            if trial.should_prune():
                del boosters, folds
                gc.collect()
                raise optuna.TrialPruned()

        del boosters, folds
        gc.collect()
        return float(np.mean(fold_rmses))

    pruner = optuna.pruners.HyperbandPruner(
        min_resource=MIN_TREES, max_resource=MAX_TREES, reduction_factor=3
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
        sc_X = MinMaxScaler()
        X_fold_tr = sc_X.fit_transform(X_tr_raw[tr_idx])
        X_fold_va = sc_X.transform(X_tr_raw[va_idx])

        sc_y = MinMaxScaler()
        y_fold_tr_sc = sc_y.fit_transform(y_tr_final[tr_idx].reshape(-1, horizon))

        model_cv = build_xgb(best_params, horizon)
        model_cv.fit(X_fold_tr, y_fold_tr_sc)

        p_tr = sc_y.inverse_transform(model_cv.predict(X_fold_tr).reshape(-1, horizon))
        p_va = sc_y.inverse_transform(model_cv.predict(X_fold_va).reshape(-1, horizon))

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

    sc_X_final = MinMaxScaler()
    X_tr_scaled = sc_X_final.fit_transform(X_tr_raw)
    X_te_scaled = sc_X_final.transform(X_te_raw)

    sc_y_final = MinMaxScaler()
    y_tr_scaled = sc_y_final.fit_transform(y_tr_final.reshape(-1, horizon))

    model_final = build_xgb(best_params, horizon)
    model_final.fit(X_tr_scaled, y_tr_scaled)

    preds_test = sc_y_final.inverse_transform(model_final.predict(X_te_scaled).reshape(-1, horizon))
    test_final_rows = compute_all_horizon_metrics(y_te_final, preds_test, horizon)
    print_metrics_summary(MODEL, APPROACH, horizon, test_final_rows)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_test_predictions(output_dir, MODEL, APPROACH, horizon, y_te_final, preds_test, timestamp)
    save_hyperparameters(
        output_dir, MODEL, APPROACH, horizon, best_params, timestamp,
        extra_metrics={"best_cv_rmse": f"{study.best_value:.4f}", "device": DEVICE, "window_size": window_size},
    )
    save_horizon_metrics(
        output_dir, MODEL, APPROACH, horizon, cv_train_rows, cv_test_rows, test_final_rows, timestamp
    )

    print(f"Finished {MODEL} ({APPROACH}) in {time.perf_counter() - start_time:.1f}s")


if __name__ == "__main__":
    main()
