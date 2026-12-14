import argparse
import glob
import os

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

MODEL_ORDER = [
    "SARIMA_BASE",
    "XGBoost_BASE",
    "XGBoost_Filtered",
    "XGBoost_Augmented",
    "SVR_BASE",
    "SVR_Filtered",
    "SVR_Augmented",
    "CNN_LSTM_BASE",
    "CNN_LSTM_Filtered",
    "CNN_LSTM_Augmented",
    "Stacked_SVR_Ensemble",
    "Stacked_XGB_Ensemble",
]


def compute_horizon_metrics(y_true, y_pred):
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()

    valid = (~np.isnan(yt)) & (~np.isnan(yp))
    yt, yp = yt[valid], yp[valid]

    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(mean_squared_error(yt, yp)))
    r2 = float(r2_score(yt, yp))

    denom = np.abs(yt) + np.abs(yp) + 1e-8
    smape = float(np.mean(2.0 * np.abs(yt - yp) / denom) * 100.0)
    return {"MAE": mae, "RMSE": rmse, "SMAPE": smape, "R2": r2}


def process_prediction_file(csv_path: str) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    filename = os.path.basename(csv_path)

    model = str(df["Model"].iloc[0]) if "Model" in df.columns else "Model"
    approach = str(df["Approach"].iloc[0]) if "Approach" in df.columns else "Approach"
    full_name = f"{model}_{approach}"

    true_cols = sorted(
        (c for c in df.columns if c.startswith("y_true_h")),
        key=lambda x: int(x.replace("y_true_h", "")),
    )

    rows = []
    for h_idx in range(1, len(true_cols) + 1):
        c_true, c_pred = f"y_true_h{h_idx}", f"y_pred_h{h_idx}"
        if c_true in df.columns and c_pred in df.columns:
            m = compute_horizon_metrics(df[c_true], df[c_pred])
            rows.append({
                "Model_Full": full_name,
                "Model": model,
                "Approach": approach,
                "Horizon": h_idx,
                "MAE": round(m["MAE"], 6),
                "RMSE": round(m["RMSE"], 6),
                "SMAPE": round(m["SMAPE"], 6),
                "R2": round(m["R2"], 6),
                "Source_File": filename,
            })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="Aggregate MAE, RMSE, SMAPE, and R2 from Test_final prediction CSVs.")
    parser.add_argument("--outputs_dir", type=str, default="outputs", help="Directory containing prediction CSVs")
    args = parser.parse_args()

    pattern = os.path.join(args.outputs_dir, "predictions_Test_final_*.csv")
    files = sorted(glob.glob(pattern))
    if not files:
        print(f"No files matched '{pattern}'.")
        return

    frames = [process_prediction_file(f) for f in files]
    frames = [f for f in frames if not f.empty]
    df_all = pd.concat(frames, ignore_index=True)

    # Keep the latest run when multiple timestamps exist for the same model
    df_all = (
        df_all
        .sort_values(["Model_Full", "Source_File", "Horizon"])
        .groupby(["Model_Full", "Horizon"], as_index=False)
        .last()
    )

    df_all["Order"] = df_all["Model_Full"].apply(
        lambda x: MODEL_ORDER.index(x) if x in MODEL_ORDER else 999
    )
    df_all = df_all.sort_values(["Order", "Horizon"]).drop(columns=["Order"]).reset_index(drop=True)

    summary_rows = []
    for full_name, grp in df_all.groupby("Model_Full", sort=False):
        summary_rows.append({
            "Model_Full": full_name,
            "Model": grp["Model"].iloc[0],
            "Approach": grp["Approach"].iloc[0],
            "Horizons": f"1..{len(grp)}",
            "MAE_Avg": round(float(grp["MAE"].mean()), 6),
            "RMSE_Avg": round(float(grp["RMSE"].mean()), 6),
            "SMAPE_Avg": round(float(grp["SMAPE"].mean()), 6),
            "R2_Avg": round(float(grp["R2"].mean()), 6),
            "Source_File": grp["Source_File"].iloc[0],
        })

    df_avg = pd.DataFrame(summary_rows)

    horizon_csv = os.path.join(args.outputs_dir, "metrics_by_horizon_all_models.csv")
    avg_csv = os.path.join(args.outputs_dir, "metrics_average_by_model.csv")
    ranking_csv = os.path.join(args.outputs_dir, "global_model_ranking.csv")

    df_all.to_csv(horizon_csv, index=False, encoding="utf-8")
    df_avg.to_csv(avg_csv, index=False, encoding="utf-8")
    df_avg.sort_values("RMSE_Avg").to_csv(ranking_csv, index=False, encoding="utf-8")

    print(f"Saved: {horizon_csv} ({len(df_all)} rows)")
    print(f"Saved: {avg_csv} ({len(df_avg)} rows)\n")
    print(df_avg[["Model_Full", "MAE_Avg", "RMSE_Avg", "SMAPE_Avg", "R2_Avg"]].to_string(index=False))


if __name__ == "__main__":
    main()
