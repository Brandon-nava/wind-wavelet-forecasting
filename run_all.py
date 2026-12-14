import argparse
import os
import subprocess
import sys
from pathlib import Path

SCRIPTS = [
    "01_sarima_base.py",
    "02_xgb_base.py",
    "03_xgb_filtered.py",
    "04_xgb_augmented.py",
    "05_svr_base.py",
    "06_svr_filtered.py",
    "07_svr_augmented.py",
    "08_cnnlstm_base.py",
    "09_cnnlstm_filtered.py",
    "10_cnnlstm_augmented.py",
    "11_stacked_svr.py",
    "12_stacked_xgb.py",
]


def main():
    parser = argparse.ArgumentParser(description="Run all or selected forecasting models.")
    parser.add_argument("--dataset", type=str, default=None, help="Path to CSV dataset")
    parser.add_argument("--target_col", type=str, default=None, help="Target column name")
    parser.add_argument("--window_size", type=int, default=48, help="Historical window length (default: 48)")
    parser.add_argument("--horizon", type=int, default=12, help="Forecasting horizon H (default: 12)")
    parser.add_argument("--trials", type=int, default=30, help="Optuna trials per model (default: 30)")
    parser.add_argument("--output_dir", type=str, default="outputs", help="Output directory (default: outputs)")
    parser.add_argument(
        "--model", type=str, default=None,
        help="Filter by model index (1..12) or substring (e.g. xgb, svr, cnn, stacked, sarima)",
    )
    args = parser.parse_args()

    if args.model:
        if args.model.isdigit():
            idx = int(args.model) - 1
            if 0 <= idx < len(SCRIPTS):
                selected = [SCRIPTS[idx]]
            else:
                print(f"Invalid model index: {args.model}. Choose between 1 and {len(SCRIPTS)}.")
                return
        else:
            pattern = args.model.lower()
            selected = [s for s in SCRIPTS if pattern in s.lower()]
            if not selected:
                print(f"No script matched '{args.model}'.")
                return
    else:
        selected = SCRIPTS

    base_dir = Path(__file__).resolve().parent
    output_dir = args.output_dir if os.path.isabs(args.output_dir) else str(base_dir / args.output_dir)

    cmd_args = [
        "--window_size", str(args.window_size),
        "--horizon", str(args.horizon),
        "--trials", str(args.trials),
        "--output_dir", output_dir,
    ]
    if args.dataset:
        cmd_args.extend(["--dataset", args.dataset])
    if args.target_col:
        cmd_args.extend(["--target_col", args.target_col])

    print(f"Running {len(selected)} model(s) | w={args.window_size}, H={args.horizon}, trials={args.trials}")
    for i, script in enumerate(selected, start=1):
        print(f"\n[{i}/{len(selected)}] Starting {script}")
        ret = subprocess.run([sys.executable, str(base_dir / script)] + cmd_args, cwd=str(base_dir))
        if ret.returncode != 0:
            print(f"[ERROR] {script} exited with code {ret.returncode}")

    print(f"\nDone. Results written to '{output_dir}'.")


if __name__ == "__main__":
    main()
