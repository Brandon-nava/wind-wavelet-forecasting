import gc
import os
import time
import warnings

import numpy as np
import optuna
import tensorflow as tf
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import MinMaxScaler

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

MODEL = "CNN_LSTM"
APPROACH = "Filtered"
WINDOW_SIZE = 48
HORIZON = 12
CV_FOLDS = 5
MAX_EPOCHS = 30

for gpu in tf.config.list_physical_devices("GPU"):
    try:
        tf.config.experimental.set_memory_growth(gpu, True)
    except RuntimeError:
        pass


def clear_tf():
    gc.collect()
    tf.keras.backend.clear_session()


def build_cnn_lstm(input_shape, params, horizon):
    model = tf.keras.Sequential([
        tf.keras.Input(shape=input_shape),
        tf.keras.layers.Conv1D(filters=params["filters1"], kernel_size=params["kernel_size1"], activation="relu"),
        tf.keras.layers.Conv1D(filters=params["filters2"], kernel_size=params["kernel_size2"], activation="relu"),
        tf.keras.layers.LSTM(params["lstm_units"], return_sequences=False),
        tf.keras.layers.Dropout(params["dropout_rate"]),
        tf.keras.layers.Dense(horizon),
    ])
    opt_name = params.get("optimizer", "RMSprop").lower()
    lr = params["learning_rate"]
    opt = tf.keras.optimizers.Adam(learning_rate=lr) if opt_name == "adam" else tf.keras.optimizers.RMSprop(learning_rate=lr)
    model.compile(loss="mse", optimizer=opt, metrics=["mae"])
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
    n_trials = args.trials
    output_dir = args.output_dir

    set_seeds(SEED)
    start_time = time.perf_counter()
    print(f"Starting {MODEL} ({APPROACH}) | w={window_size}, H={horizon}")

    series, _ = load_series(dataset_path=args.dataset, target_column=args.target_col)
    train_ser, test_ser, _ = split_series_chronological(series, train_ratio=0.80)

    # SWT db4 level-3 partial reconstruction (A3 + D3) applied per window
    X_tr_2d, y_tr_final = build_supervised_samples(
        train_ser, window_size, horizon, approach=APPROACH, wavelet="db4", level=3, detail_levels=(3,)
    )
    X_te_2d, y_te_final = build_supervised_samples(
        test_ser, window_size, horizon, approach=APPROACH, wavelet="db4", level=3, detail_levels=(3,)
    )
    X_tr_raw = X_tr_2d[:, :, np.newaxis]
    X_te_raw = X_te_2d[:, :, np.newaxis]
    input_shape = (window_size, 1)
    print(f"X_train (filtered): {X_tr_raw.shape} | X_test: {X_te_raw.shape}")

    def objective(trial):
        clear_tf()
        params = {
            "filters1": trial.suggest_categorical("filters1", [32, 64, 128]),
            "kernel_size1": trial.suggest_categorical("kernel_size1", [3, 5, 7]),
            "filters2": trial.suggest_categorical("filters2", [16, 32, 64]),
            "kernel_size2": trial.suggest_categorical("kernel_size2", [2, 3, 5]),
            "lstm_units": trial.suggest_categorical("lstm_units", [32, 64, 128]),
            "dropout_rate": trial.suggest_categorical("dropout_rate", [0.1, 0.2, 0.3, 0.4, 0.5]),
            "learning_rate": trial.suggest_categorical("learning_rate", [1e-4, 1e-3, 1e-2, 1e-1]),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64]),
            "optimizer": trial.suggest_categorical("optimizer", ["RMSprop"]),
        }

        tscv = TimeSeriesSplit(n_splits=CV_FOLDS)
        fold_rmses = []

        for fold_idx, (tr_idx, va_idx) in enumerate(tscv.split(X_tr_raw)):
            sc_X = MinMaxScaler()
            X_tr_f = sc_X.fit_transform(X_tr_raw[tr_idx].reshape(-1, 1)).reshape(len(tr_idx), window_size, 1)
            X_va_f = sc_X.transform(X_tr_raw[va_idx].reshape(-1, 1)).reshape(len(va_idx), window_size, 1)

            sc_y = MinMaxScaler()
            y_tr_f = sc_y.fit_transform(y_tr_final[tr_idx].reshape(-1, horizon))
            y_va_f = sc_y.transform(y_tr_final[va_idx].reshape(-1, horizon))

            model = build_cnn_lstm(input_shape, params, horizon)
            model.fit(
                X_tr_f, y_tr_f,
                validation_data=(X_va_f, y_va_f),
                epochs=MAX_EPOCHS,
                batch_size=params["batch_size"],
                verbose=0,
                callbacks=[
                    tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=6, restore_best_weights=True)
                ],
            )

            preds_real = sc_y.inverse_transform(model.predict(X_va_f, verbose=0).reshape(-1, horizon))
            fold_rmses.append(np.sqrt(mean_squared_error(y_tr_final[va_idx].ravel(), preds_real.ravel())))
            del model
            clear_tf()

            trial.report(float(np.mean(fold_rmses)), step=fold_idx)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return float(np.mean(fold_rmses))

    pruner = optuna.pruners.HyperbandPruner(min_resource=1, max_resource=CV_FOLDS, reduction_factor=3)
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
        X_tr_f = sc_X.fit_transform(X_tr_raw[tr_idx].reshape(-1, 1)).reshape(len(tr_idx), window_size, 1)
        X_va_f = sc_X.transform(X_tr_raw[va_idx].reshape(-1, 1)).reshape(len(va_idx), window_size, 1)

        sc_y = MinMaxScaler()
        y_tr_f = sc_y.fit_transform(y_tr_final[tr_idx].reshape(-1, horizon))
        y_va_f = sc_y.transform(y_tr_final[va_idx].reshape(-1, horizon))

        model_cv = build_cnn_lstm(input_shape, best_params, horizon)
        model_cv.fit(
            X_tr_f, y_tr_f,
            validation_data=(X_va_f, y_va_f),
            epochs=MAX_EPOCHS,
            batch_size=best_params["batch_size"],
            verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)],
        )

        p_tr = sc_y.inverse_transform(model_cv.predict(X_tr_f, verbose=0).reshape(-1, horizon))
        p_va = sc_y.inverse_transform(model_cv.predict(X_va_f, verbose=0).reshape(-1, horizon))

        m_tr = compute_all_horizon_metrics(y_tr_final[tr_idx], p_tr, horizon)
        m_va = compute_all_horizon_metrics(y_tr_final[va_idx], p_va, horizon)

        for h in range(horizon):
            for k in ("MAE", "RMSE", "R2", "SMAPE"):
                cv_tr_acc[h][k].append(m_tr[h][k])
                cv_te_acc[h][k].append(m_va[h][k])

        del model_cv
        clear_tf()

    cv_train_rows, cv_test_rows = [], []
    for h in range(horizon):
        tr_m = {k: float(np.mean(cv_tr_acc[h][k])) for k in ("MAE", "RMSE", "R2", "SMAPE")}
        te_m = {k: float(np.mean(cv_te_acc[h][k])) for k in ("MAE", "RMSE", "R2", "SMAPE")}
        tr_m["horizon"] = h + 1
        te_m["horizon"] = h + 1
        cv_train_rows.append(tr_m)
        cv_test_rows.append(te_m)

    sc_X_final = MinMaxScaler()
    X_tr_scaled = sc_X_final.fit_transform(X_tr_raw.reshape(-1, 1)).reshape(len(X_tr_raw), window_size, 1)
    X_te_scaled = sc_X_final.transform(X_te_raw.reshape(-1, 1)).reshape(len(X_te_raw), window_size, 1)

    sc_y_final = MinMaxScaler()
    y_tr_scaled = sc_y_final.fit_transform(y_tr_final.reshape(-1, horizon))

    val_size = int(len(X_tr_scaled) * 0.10)
    model_final = build_cnn_lstm(input_shape, best_params, horizon)
    model_final.fit(
        X_tr_scaled[:-val_size], y_tr_scaled[:-val_size],
        validation_data=(X_tr_scaled[-val_size:], y_tr_scaled[-val_size:]),
        epochs=100,
        batch_size=best_params["batch_size"],
        verbose=0,
        callbacks=[tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)],
    )

    preds_test = sc_y_final.inverse_transform(model_final.predict(X_te_scaled, verbose=0).reshape(-1, horizon))
    test_final_rows = compute_all_horizon_metrics(y_te_final, preds_test, horizon)
    print_metrics_summary(MODEL, APPROACH, horizon, test_final_rows)

    timestamp = time.strftime("%Y%m%d_%H%M%S")
    save_test_predictions(output_dir, MODEL, APPROACH, horizon, y_te_final, preds_test, timestamp)
    save_hyperparameters(
        output_dir, MODEL, APPROACH, horizon, best_params, timestamp,
        extra_metrics={
            "best_cv_rmse": f"{study.best_value:.4f}",
            "architecture": "Conv1D-Conv1D-LSTM-Dense",
            "window_size": window_size,
        },
    )
    save_horizon_metrics(
        output_dir, MODEL, APPROACH, horizon, cv_train_rows, cv_test_rows, test_final_rows, timestamp
    )

    del model_final
    clear_tf()
    print(f"Finished {MODEL} ({APPROACH}) in {time.perf_counter() - start_time:.1f}s")


if __name__ == "__main__":
    main()
