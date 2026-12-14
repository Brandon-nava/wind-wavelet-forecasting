import gc
import os
import time
import warnings

import numpy as np
import optuna
import pywt
import tensorflow as tf
from sklearn.metrics import mean_absolute_error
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
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
optuna.logging.set_verbosity(optuna.logging.WARNING)

MODEL = "Stacked_XGB"
APPROACH = "Ensemble"
WINDOW_SIZE = 48
HORIZON = 12
CV_FOLDS = 5
CV_META_FOLDS = 3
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


def extract_d1_windows(series, window_size, horizon, wavelet="db4", level=3):
    n_samples = len(series) - window_size - horizon + 1
    X = np.empty((n_samples, window_size * 2), dtype=np.float32)
    y = np.empty((n_samples, horizon), dtype=np.float32)
    for i in range(n_samples):
        win = series[i : i + window_size]
        coeffs = pywt.swt(win, wavelet, level=level, start_level=0, trim_approx=True)
        # coeffs order: [A3, D3, D2, D1]
        X[i] = np.column_stack([win, coeffs[3]]).ravel()
        y[i] = series[i + window_size : i + window_size + horizon]
    return X, y


def build_cnn_lstm(input_shape, horizon):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=input_shape),
        tf.keras.layers.Conv1D(filters=64, kernel_size=3, activation="relu"),
        tf.keras.layers.Conv1D(filters=32, kernel_size=3, activation="relu"),
        tf.keras.layers.LSTM(64, return_sequences=False),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(horizon),
    ])
    model.compile(loss="mse", optimizer=tf.keras.optimizers.RMSprop(learning_rate=0.001))
    return model


def main():
    args = parse_model_args(
        description=f"{MODEL} ({APPROACH})",
        default_window_size=WINDOW_SIZE,
        default_horizon=HORIZON,
        default_trials=30,
    )
    window_size = args.window_size
    horizon = args.horizon
    n_trials_meta = args.trials
    output_dir = args.output_dir

    set_seeds(SEED)
    start_time = time.perf_counter()
    print(f"Starting {MODEL} ({APPROACH}) | w={window_size}, H={horizon}, device={DEVICE}")

    series, _ = load_series(dataset_path=args.dataset, target_column=args.target_col)
    train_ser, test_ser, _ = split_series_chronological(series, train_ratio=0.80)

    # Level-0 inputs: raw window, [X, D1], and 5-channel SWT [X, A3, D3, D2, D1]
    X_tr_raw, y_tr_final = build_supervised_samples(train_ser, window_size, horizon, "BASE")
    X_te_raw, y_te_final = build_supervised_samples(test_ser, window_size, horizon, "BASE")

    X_tr_d1, _ = extract_d1_windows(train_ser, window_size, horizon)
    X_te_d1, _ = extract_d1_windows(test_ser, window_size, horizon)

    X_tr_cnn, _ = build_supervised_samples(train_ser, window_size, horizon, "Augmented")
    X_te_cnn, _ = build_supervised_samples(test_ser, window_size, horizon, "Augmented")

    n_tr = len(y_tr_final)
    print(f"Train samples: {n_tr} | Test samples: {len(y_te_final)}")

    os.makedirs(output_dir, exist_ok=True)
    cache_oof_file = os.path.join(output_dir, f"cache_oof_{MODEL}_w{window_size}_H{horizon}.npz")

    if os.path.exists(cache_oof_file):
        data_cache = np.load(cache_oof_file)
        X_meta_train = data_cache["X_meta_train"]
        y_meta_train = data_cache["y_meta_train"]
        print(f"Loaded cached OOF meta-features: {X_meta_train.shape}")
    else:
        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        oof_raw = np.full((n_tr, horizon), np.nan, dtype=np.float32)
        oof_d1 = np.full((n_tr, horizon), np.nan, dtype=np.float32)
        oof_cnn = np.full((n_tr, horizon), np.nan, dtype=np.float32)

        for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(X_tr_raw)):
            print(f"OOF fold {fold_idx + 1}/{CV_FOLDS} (train={len(tr_idx)}, val={len(va_idx)})")

            sc_raw, sc_d1, sc_cnn, sc_y = MinMaxScaler(), MinMaxScaler(), MinMaxScaler(), MinMaxScaler()
            X_tr_raw_sc = sc_raw.fit_transform(X_tr_raw[tr_idx])
            X_va_raw_sc = sc_raw.transform(X_tr_raw[va_idx])

            X_tr_d1_sc = sc_d1.fit_transform(X_tr_d1[tr_idx])
            X_va_d1_sc = sc_d1.transform(X_tr_d1[va_idx])

            X_tr_cnn_sc = sc_cnn.fit_transform(X_tr_cnn[tr_idx].reshape(-1, 5)).reshape(len(tr_idx), window_size, 5)
            X_va_cnn_sc = sc_cnn.transform(X_tr_cnn[va_idx].reshape(-1, 5)).reshape(len(va_idx), window_size, 5)

            y_tr_fold_sc = sc_y.fit_transform(y_tr_final[tr_idx].reshape(-1, horizon))

            m_raw = XGBRegressor(
                n_estimators=150, max_depth=6, learning_rate=0.05,
                multi_strategy=MULTI_STRATEGY, tree_method="hist", device=DEVICE, random_state=SEED, n_jobs=-1,
            )
            m_raw.fit(X_tr_raw_sc, y_tr_fold_sc)
            oof_raw[va_idx] = sc_y.inverse_transform(m_raw.predict(X_va_raw_sc).reshape(-1, horizon))

            m_d1 = XGBRegressor(
                n_estimators=150, max_depth=6, learning_rate=0.05,
                multi_strategy=MULTI_STRATEGY, tree_method="hist", device=DEVICE, random_state=SEED, n_jobs=-1,
            )
            m_d1.fit(X_tr_d1_sc, y_tr_fold_sc)
            oof_d1[va_idx] = sc_y.inverse_transform(m_d1.predict(X_va_d1_sc).reshape(-1, horizon))

            m_cnn = build_cnn_lstm((window_size, 5), horizon)
            m_cnn.fit(X_tr_cnn_sc, y_tr_fold_sc, epochs=25, batch_size=64, verbose=0)
            oof_cnn[va_idx] = sc_y.inverse_transform(m_cnn.predict(X_va_cnn_sc, verbose=0).reshape(-1, horizon))

            del m_raw, m_d1, m_cnn
            gc.collect()

        val_mask = ~np.isnan(oof_raw[:, 0])
        X_meta_train = np.hstack([oof_raw[val_mask], oof_d1[val_mask], oof_cnn[val_mask]])
        y_meta_train = y_tr_final[val_mask]
        np.savez_compressed(
            cache_oof_file,
            X_meta_train=X_meta_train,
            y_meta_train=y_meta_train,
            oof_preds_raw=oof_raw,
            oof_preds_d1=oof_d1,
            oof_preds_cnn=oof_cnn,
        )
        print(f"Saved OOF cache: {cache_oof_file} {X_meta_train.shape}")

    def objective_meta(trial):
        params = {
            "n_estimators": trial.suggest_categorical("n_estimators", [50, 100, 150, 200, 300]),
            "max_depth": trial.suggest_categorical("max_depth", [2, 3, 4, 5]),
            "learning_rate": trial.suggest_categorical("learning_rate", [0.01, 0.05, 0.1, 0.2]),
            "subsample": trial.suggest_categorical("subsample", [0.7, 0.8, 1.0]),
            "colsample_bytree": trial.suggest_categorical("colsample_bytree", [0.7, 0.8, 1.0]),
            "reg_alpha": trial.suggest_categorical("reg_alpha", [0.0, 0.1, 1.0]),
            "reg_lambda": trial.suggest_categorical("reg_lambda", [0.5, 1.0, 2.0]),
        }

        tscv_meta = TimeSeriesSplit(n_splits=CV_META_FOLDS)
        fold_maes = []

        for m_tr_idx, m_va_idx in tscv_meta.split(X_meta_train):
            meta_model = XGBRegressor(
                **params, multi_strategy=MULTI_STRATEGY, tree_method="hist",
                device=DEVICE, random_state=SEED, n_jobs=-1,
            )
            meta_model.fit(X_meta_train[m_tr_idx], y_meta_train[m_tr_idx])
            preds_val = meta_model.predict(X_meta_train[m_va_idx]).reshape(-1, horizon)
            fold_maes.append(mean_absolute_error(y_meta_train[m_va_idx], preds_val))

        return float(np.mean(fold_maes))

    study_meta = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    study_meta.optimize(objective_meta, n_trials=n_trials_meta, show_progress_bar=True)
    best_meta_params = study_meta.best_params
    print(f"Best meta params: {best_meta_params} | CV MAE: {study_meta.best_value:.4f}")

    tscv_meta = TimeSeriesSplit(n_splits=CV_META_FOLDS)
    cv_tr_acc = [{k: [] for k in ("MAE", "RMSE", "R2", "SMAPE")} for _ in range(horizon)]
    cv_te_acc = [{k: [] for k in ("MAE", "RMSE", "R2", "SMAPE")} for _ in range(horizon)]

    for m_tr_idx, m_va_idx in tscv_meta.split(X_meta_train):
        meta_fold = XGBRegressor(
            **best_meta_params, multi_strategy=MULTI_STRATEGY, tree_method="hist",
            device=DEVICE, random_state=SEED, n_jobs=-1,
        )
        meta_fold.fit(X_meta_train[m_tr_idx], y_meta_train[m_tr_idx])

        p_m_tr = meta_fold.predict(X_meta_train[m_tr_idx]).reshape(-1, horizon)
        p_m_va = meta_fold.predict(X_meta_train[m_va_idx]).reshape(-1, horizon)

        m_tr = compute_all_horizon_metrics(y_meta_train[m_tr_idx], p_m_tr, horizon)
        m_va = compute_all_horizon_metrics(y_meta_train[m_va_idx], p_m_va, horizon)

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

    # Retrain Level-0 models on the full training split
    sc_full_raw, sc_full_d1, sc_full_cnn, sc_full_y = MinMaxScaler(), MinMaxScaler(), MinMaxScaler(), MinMaxScaler()
    X_tr_raw_f = sc_full_raw.fit_transform(X_tr_raw)
    X_te_raw_f = sc_full_raw.transform(X_te_raw)

    X_tr_d1_f = sc_full_d1.fit_transform(X_tr_d1)
    X_te_d1_f = sc_full_d1.transform(X_te_d1)

    X_tr_cnn_f = sc_full_cnn.fit_transform(X_tr_cnn.reshape(-1, 5)).reshape(n_tr, window_size, 5)
    X_te_cnn_f = sc_full_cnn.transform(X_te_cnn.reshape(-1, 5)).reshape(len(X_te_cnn), window_size, 5)
    y_tr_full_sc = sc_full_y.fit_transform(y_tr_final.reshape(-1, horizon))

    m_raw_final = XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        multi_strategy=MULTI_STRATEGY, tree_method="hist", device=DEVICE, random_state=SEED, n_jobs=-1,
    )
    m_raw_final.fit(X_tr_raw_f, y_tr_full_sc)
    test_p_raw = sc_full_y.inverse_transform(m_raw_final.predict(X_te_raw_f).reshape(-1, horizon))

    m_d1_final = XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        multi_strategy=MULTI_STRATEGY, tree_method="hist", device=DEVICE, random_state=SEED, n_jobs=-1,
    )
    m_d1_final.fit(X_tr_d1_f, y_tr_full_sc)
    test_p_d1 = sc_full_y.inverse_transform(m_d1_final.predict(X_te_d1_f).reshape(-1, horizon))

    m_cnn_final = build_cnn_lstm((window_size, 5), horizon)
    m_cnn_final.fit(X_tr_cnn_f, y_tr_full_sc, epochs=40, batch_size=64, verbose=0)
    test_p_cnn = sc_full_y.inverse_transform(m_cnn_final.predict(X_te_cnn_f, verbose=0).reshape(-1, horizon))

    X_meta_test = np.hstack([test_p_raw, test_p_d1, test_p_cnn])

    meta_final = XGBRegressor(
        **best_meta_params, multi_strategy=MULTI_STRATEGY, tree_method="hist",
        device=DEVICE, random_state=SEED, n_jobs=-1,
    )
    meta_final.fit(X_meta_train, y_meta_train)
    preds_test = meta_final.predict(X_meta_test).reshape(-1, horizon)

    test_final_rows = compute_all_horizon_metrics(y_te_final, preds_test, horizon)
    print_metrics_summary(MODEL, APPROACH, horizon, test_final_rows)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_test_predictions(output_dir, MODEL, APPROACH, horizon, y_te_final, preds_test, timestamp)
    save_hyperparameters(
        output_dir, MODEL, APPROACH, horizon, best_meta_params, timestamp,
        extra_metrics={
            "best_cv_mae": f"{study_meta.best_value:.4f}",
            "meta_model": "XGBoost",
            "device": DEVICE,
            "window_size": window_size,
        },
    )
    save_horizon_metrics(
        output_dir, MODEL, APPROACH, horizon, cv_train_rows, cv_test_rows, test_final_rows, timestamp
    )

    print(f"Finished {MODEL} ({APPROACH}) in {time.perf_counter() - start_time:.1f}s")


if __name__ == "__main__":
    main()
