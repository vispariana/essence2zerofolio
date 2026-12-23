"""Box plots of per-fold gaps: EFE best vs ZeroFolio, one panel per problem.

Reads runs.csv (from collect_runs.py), keeps the newest run of each config and
draws one box per embedding dimension. The first box (red) is the EFE paper's
best method, from the 10 per-fold test gaps in
EFE_project/data/predictions/<problem>/par10scores.json (not in fold order,
which a box plot does not need). The diamond is each box's fold mean; the red
dashed line is the EFE best fold mean. Folds above the y-range are drawn as
triangles on the top edge with their value.

Usage: python plot_fold_boxplots.py [--csv runs.csv] [--metric manhattan|cosine] [--out fold_boxplots_<metric>.png] [--no-efe-box]
"""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
EFE_PREDICTIONS = HERE.parent / "EFE_project" / "data" / "predictions"
BLUE, RED = "#4C72B0", "#C44E52"
FILL = {BLUE: "#DCE4F2", RED: "#F3DADB"}


def efe_fold_gaps(problem: str, key: str) -> np.ndarray | None:
    path = EFE_PREDICTIONS / problem / "par10scores.json"
    if not path.exists():
        return None
    scores = json.loads(path.read_text())["test"]["scores"]
    return np.array(scores[key]["normalized"]) if key in scores else None


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=HERE / "runs.csv")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--no-efe-box", action="store_true", help="only the EFE goal line, no EFE box")
    ap.add_argument("--metric", default="manhattan", help="k-NN metric to plot (runs.csv has several)")
    args = ap.parse_args()
    args.out = args.out or HERE / f"fold_boxplots_{args.metric}.png"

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
    problems = sorted(by_problem)

    fig, axes = plt.subplots(1, len(problems), figsize=(5.2 * len(problems), 5.4), squeeze=False)
    for ax, problem in zip(axes[0], problems):
        rs = by_problem[problem]
        efe_key = rs[0]["efe_best_method"]
        efe_gap = float(rs[0]["efe_best_fold_mean_gap"]) if rs[0]["efe_best_fold_mean_gap"] else None

        # (tick label, per-fold gaps, colour) for each box, EFE first.
        boxes = []
        efe = None if args.no_efe_box or not efe_key else efe_fold_gaps(problem, efe_key)
        if efe is not None:
            boxes.append((f"EFE best\n{efe_key}", efe, RED))
        for d in sorted({int(r["output_dim"]) for r in rs}):
            g = np.array([float(r["fold_gap"]) for r in rs if int(r["output_dim"]) == d])
            boxes.append((f"ZF {d}", g, BLUE))
        pos = np.arange(1, len(boxes) + 1)
        gaps = [g for _, g, _ in boxes]
        means = [g.mean() for g in gaps]

        for p, (_, g, c) in zip(pos, boxes):
            ax.boxplot([g], positions=[p], widths=0.55, patch_artist=True,
                       boxprops=dict(facecolor=FILL[c], edgecolor=c),
                       medianprops=dict(color=c, lw=2), whiskerprops=dict(color=c), capprops=dict(color=c),
                       flierprops=dict(marker="o", markersize=4, markerfacecolor=c, markeredgecolor="none", alpha=0.6))
        if efe_gap is not None:
            ax.axhline(efe_gap, color=RED, ls="--", lw=1.4, label=f"EFE best fold mean = {efe_gap:.3f}")
        ax.axhline(1.0, color="grey", ls=":", lw=1.2, label="SBS (gap = 1)")

        # Y range: the boxes and whiskers plus the reference lines. Outlier folds
        # and means that an outlier drags far up go on the top edge instead.
        whisk = []
        for g in gaps:
            q1, q3 = np.percentile(g, [25, 75])
            whisk.append(g[g <= q3 + 1.5 * (q3 - q1)].max())
        base = 1.15 * max(max(whisk), efe_gap or 0, 1.0)
        ymax = 1.08 * max([base] + [m for m in means if m <= 2 * base])
        ax.set_ylim(0, ymax)

        for p, m, (_, _, c) in zip(pos, means, boxes):
            if m <= ymax:
                ax.scatter(p, m, marker="D", s=36, color="white", edgecolor=c, zorder=3)
            else:
                ax.scatter(p, ymax * 0.84, marker="D", s=36, color=c, zorder=3)
        for p, g, (_, _, c) in zip(pos, gaps, boxes):
            above = sorted(g[g > ymax], reverse=True)
            if above:
                ax.scatter(p, ymax * 0.98, marker="^", s=34, color=c, clip_on=False, zorder=4)
                ax.annotate("\n".join(f"{v:.1f}" for v in above), (p, ymax * 0.98),
                            textcoords="offset points", xytext=(6, 3), ha="left", va="top",
                            fontsize=7, color=c, linespacing=1.0)
        # Legend entries for the marker conventions.
        ax.scatter([], [], marker="D", s=36, color="white", edgecolor="black", label="fold mean (value under tick)")
        ax.scatter([], [], marker="D", s=36, color="black", label="fold mean above the axis")

        ax.set_xlim(0.4, len(boxes) + 0.6)
        ax.set_xticks(pos, [f"{lab}\nmean {m:.2f}" for (lab, _, _), m in zip(boxes, means)], fontsize=7.5)
        for t, (_, _, c) in zip(ax.get_xticklabels(), boxes):
            t.set_color(c)
        ax.set_xlabel("EFE best method | ZeroFolio (ZF) by embedding dimension")
        ax.set_ylabel("per-fold gap  (AS − VBS) / (SBS − VBS)")
        ax.set_title(f"{problem}  ({len(gaps[-1])} folds, k={rs[0]['k_neighbours']}, {rs[0]['metric']})", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=2, frameon=False)

    fig.suptitle(f"Per-fold gap, EFE best vs ZeroFolio ({rows[0]['embed_model']}); "
                 "lower is better, ▲ = fold above the axis", fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
