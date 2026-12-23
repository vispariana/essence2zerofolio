"""Plot ZeroFolio gap against embedding dimension, one panel per problem.

Reads runs.csv (from collect_runs.py), keeps the newest run of each config and
only problems with more than one dimension. Each panel shows the fold-mean gap
(the EFE convention), the per-fold gaps as faint points, the EFE paper's best
fold-mean gap and the SBS level (gap = 1).

Usage: python plot_gap_vs_dim.py [--csv runs.csv] [--metric manhattan|cosine] [--out gap_vs_dim_<metric>.png]
"""

import argparse
import csv
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=HERE / "runs.csv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--metric", default="manhattan", help="k-NN metric to plot (runs.csv has several)")
    args = ap.parse_args()
    args.out = args.out or HERE / f"gap_vs_dim_{args.metric}.png"

    rows = [r for r in csv.DictReader(open(args.csv))
            if r["is_latest_for_config"] == "True" and r["metric"] == args.metric]
    if not rows:
        raise SystemExit(f"no runs with metric {args.metric!r}")
    # One box/point per (problem, dimension): refuse to pool different configs.
    configs = defaultdict(set)
    for r in rows:
        configs[r["problem"], r["output_dim"]].add((r["input_hash"], r["k_neighbours"], r["system_prompt"]))
    clash = {k: v for k, v in configs.items() if len(v) > 1}
    if clash:
        raise SystemExit(f"several configs share a (problem, dim); filter runs.csv first: {clash}")
    by_problem = defaultdict(list)
    for r in rows:
        by_problem[r["problem"]].append(r)
    problems = sorted(p for p, rs in by_problem.items() if len({r["output_dim"] for r in rs}) > 1)
    if not problems:
        raise SystemExit("no problem has runs at more than one dimension")

    fig, axes = plt.subplots(1, len(problems), figsize=(5.8 * len(problems), 4.6), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, problem in zip(axes[0], problems):
        rs = by_problem[problem]
        configs = {(r["input_hash"], r["k_neighbours"], r["metric"]) for r in rs}
        if len(configs) > 1:
            print(f"warning: {problem} mixes {len(configs)} configs other than dimension")
        dims = sorted({int(r["output_dim"]) for r in rs})
        fold_gaps = {d: [float(r["fold_gap"]) for r in rs if int(r["output_dim"]) == d] for d in dims}
        mean_gap = {d: float(next(r for r in rs if int(r["output_dim"]) == d)["run_fold_mean_gap"]) for d in dims}

        for d in dims:
            g = np.array(fold_gaps[d])
            jitter = d * 2 ** rng.uniform(-0.12, 0.12, len(g))
            ax.scatter(jitter, g, s=12, color="#4C72B0", alpha=0.3, linewidths=0, label="_")
        ax.plot(dims, [mean_gap[d] for d in dims], "o-", color="#4C72B0", lw=2, label="ZeroFolio (fold mean)")
        for d in dims:
            ax.annotate(f"{mean_gap[d]:.3f}", (d, mean_gap[d]), textcoords="offset points",
                        xytext=(0, 8), ha="center", fontsize=8, color="#4C72B0")

        efe_gap = float(rs[0]["efe_best_fold_mean_gap"])
        efe_name = rs[0]["efe_best_method"]
        ax.axhline(efe_gap, color="#C44E52", ls="--", lw=1.5, label=f"EFE best {efe_name} ({efe_gap:.3f})")
        ax.axhline(1.0, color="grey", ls=":", lw=1.2, label="SBS (gap = 1)")

        ax.set_xscale("log", base=2)
        ax.set_xticks(dims, [str(d) for d in dims])
        ax.minorticks_off()
        ax.set_xlabel("embedding dimension")
        ax.set_ylabel("gap  (AS − VBS) / (SBS − VBS)")
        ax.set_title(f"{problem}  (k={rs[0]['k_neighbours']}, {rs[0]['metric']})")
        top = max(max(max(v) for v in fold_gaps.values()), 1.0)
        ymax = min(top * 1.05, 3 * max(mean_gap.values()))
        ax.set_ylim(0, ymax)
        # Folds above the axis: a marker on the top edge with the actual value.
        for d in dims:
            for g in fold_gaps[d]:
                if g > ymax:
                    ax.scatter(d, ymax * 0.985, marker="^", s=30, color="#4C72B0", clip_on=False)
                    ax.annotate(f"{g:.1f}", (d, ymax * 0.985), textcoords="offset points",
                                xytext=(7, -3), fontsize=7, color="#4C72B0")
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=3, frameon=False)

    fig.suptitle(f"ZeroFolio gap vs embedding dimension ({rows[0]['embed_model']}); dots = individual folds, lower is better",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
