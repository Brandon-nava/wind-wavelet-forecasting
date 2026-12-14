import argparse
import glob
import itertools
import os

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests


def moving_block_bootstrap(series, block_size, n_bootstraps):
    values = series.dropna().values
    n = len(values)
    blocks = [values[i : i + block_size] for i in range(n - block_size + 1)]
    n_draw = int(np.ceil(n / block_size))

    means = np.zeros(n_bootstraps)
    for b in range(n_bootstraps):
        idx = np.random.randint(0, len(blocks), n_draw)
        means[b] = np.concatenate([blocks[i] for i in idx])[:n].mean()
    return means


def paired_bootstrap_test(mod_a, mod_b, mae_df, block_size, n_bootstraps):
    diff = mae_df[mod_a] - mae_df[mod_b]
    dist = moving_block_bootstrap(diff, block_size, n_bootstraps)
    p_val = 2.0 * min((dist > 0).sum() / n_bootstraps, (dist < 0).sum() / n_bootstraps)
    return p_val, dist


def main():
    parser = argparse.ArgumentParser(description="Moving Block Bootstrap and CLD statistical comparison.")
    parser.add_argument("--outputs_dir", type=str, default="outputs", help="Directory with prediction CSVs")
    parser.add_argument("--horizons", type=int, default=12, help="Number of forecasting horizons (default: 12)")
    parser.add_argument("--bootstraps", type=int, default=20000, help="Bootstrap iterations (default: 20000)")
    parser.add_argument("--block_size", type=int, default=21, help="Block length for MBB (default: 21)")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance level (default: 0.05)")
    args = parser.parse_args()

    out_dir = os.path.join(args.outputs_dir, "statistical_comparison")
    os.makedirs(out_dir, exist_ok=True)

    csv_files = sorted(glob.glob(os.path.join(args.outputs_dir, "*predictions*.csv")))
    if not csv_files:
        raise ValueError(f"No prediction CSV files found in '{args.outputs_dir}'.")

    frames = []
    for path in csv_files:
        df_tmp = pd.read_csv(path)
        df_tmp = df_tmp[df_tmp["Partition"].astype(str).str.strip() == "Test_final"].copy()
        df_tmp["Model_Name"] = (
            df_tmp["Model"].astype(str).str.strip() + " " + df_tmp["Approach"].astype(str).str.strip()
        )
        frames.append(df_tmp)

    df_all = pd.concat(frames, ignore_index=True)
    models = df_all["Model_Name"].unique().tolist()
    samples = np.sort(df_all["Test_Sample"].unique())
    print(f"Found {len(models)} models over {len(samples)} test samples.")

    losses_by_horizon = {h: pd.DataFrame(index=samples) for h in range(1, args.horizons + 1)}
    for model in models:
        df_mod = (
            df_all[df_all["Model_Name"] == model]
            .drop_duplicates(subset=["Test_Sample"])
            .set_index("Test_Sample")
        )
        for h in range(1, args.horizons + 1):
            y_true = pd.to_numeric(df_mod[f"y_true_h{h}"], errors="coerce")
            y_pred = pd.to_numeric(df_mod[f"y_pred_h{h}"], errors="coerce")
            losses_by_horizon[h][model] = np.abs(y_pred - y_true)

    alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    export_rows = []
    colors = plt.cm.tab20(np.linspace(0, 1, max(len(models), 20)))

    for h in range(1, args.horizons + 1):
        print(f"Processing horizon {h}/{args.horizons}...")
        mae_df_h = losses_by_horizon[h]

        pairwise = []
        for mod_a, mod_b in itertools.combinations(models, 2):
            p_val, _ = paired_bootstrap_test(mod_a, mod_b, mae_df_h, args.block_size, args.bootstraps)
            pairwise.append({"model_a": mod_a, "model_b": mod_b, "p_raw": p_val})

        df_res = pd.DataFrame(pairwise)
        df_res["p_holm"] = multipletests(df_res["p_raw"], alpha=args.alpha, method="holm")[1]
        df_res["significant"] = df_res["p_holm"] <= args.alpha

        means_h = mae_df_h.mean().sort_values()
        ordered_models = means_h.index.tolist()

        # Undirected edges link statistically indistinguishable pairs (Holm p > alpha)
        G = nx.Graph()
        G.add_nodes_from(ordered_models)
        for _, row in df_res.iterrows():
            if not row["significant"]:
                G.add_edge(row["model_a"], row["model_b"])

        cliques = sorted(nx.find_cliques(G), key=lambda c: min(ordered_models.index(m) for m in c))
        letters_by_model = {m: [] for m in ordered_models}
        for i, clique in enumerate(cliques):
            for m in clique:
                letters_by_model[m].append(alphabet[i])

        for m in ordered_models:
            export_rows.append({
                "Horizon": h,
                "Model": m,
                "Mean_MAE": means_h[m],
                "Letters": "".join(sorted(letters_by_model[m])),
            })

        fig, ax = plt.subplots(figsize=(10, 6))
        for idx, m in enumerate(models):
            dist = moving_block_bootstrap(mae_df_h[m], args.block_size, args.bootstraps)
            pd.Series(dist).plot.density(ax=ax, color=colors[idx % 20], lw=2, label=m)
        ax.set_title(f"Bootstrap MAE Distribution (Horizon {h})")
        ax.set_xlabel("MAE (m/s)")
        ax.legend(loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize="small")
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, f"density_H{h}.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    df_groups = pd.DataFrame(export_rows)
    df_pivot = df_groups.pivot(index="Model", columns="Horizon", values="Letters")
    global_order = df_groups.groupby("Model")["Mean_MAE"].mean().sort_values().index
    df_pivot = df_pivot.reindex(global_order)

    df_pivot.to_csv(os.path.join(out_dir, "cld_grouping_map.csv"), encoding="utf-8-sig")

    tex_path = os.path.join(out_dir, "cld_table.tex")
    col_spec = "l " + " ".join(["c"] * args.horizons)
    with open(tex_path, "w", encoding="utf-8") as f:
        f.write("\\begin{table}[htbp]\n    \\centering\n")
        f.write("    \\caption{Compact Letter Display (CLD) map by forecasting horizon. Cells denote groups of statistical equivalence.}\n")
        f.write(f"    \\begin{{tabular}}{{{col_spec}}}\n        \\toprule\n")
        f.write("        \\textbf{Model} & " + " & ".join(f"\\textbf{{H{h}}}" for h in range(1, args.horizons + 1)) + " \\\\\n        \\midrule\n")

        for m in df_pivot.index:
            clean_name = str(m).replace("_", "\\_").replace("&", "\\&")
            row_letters = [str(df_pivot.loc[m, h]).replace(" ", "") for h in range(1, args.horizons + 1)]
            f.write(f"        {clean_name} & " + " & ".join(row_letters) + " \\\\\n")

        f.write("        \\bottomrule\n")
        f.write(f"        \\multicolumn{{{args.horizons + 1}}}{{l}}{{\\small \\textit{{Note:}} Models sharing at least one letter in the same column do not differ}} \\\\\n")
        f.write(f"        \\multicolumn{{{args.horizons + 1}}}{{l}}{{\\small significantly under the Moving Block Bootstrap test with Holm correction ($p > {args.alpha}$).}}\n")
        f.write("    \\end{tabular}\n\\end{table}\n")

    print(f"Done. Results saved to '{out_dir}'.")


if __name__ == "__main__":
    main()
