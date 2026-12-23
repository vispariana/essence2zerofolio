"""Fold-by-fold gap, EFE best vs ZeroFolio, one panel per problem.

par10scores.json has EFE's per-fold gaps but not in fold order, so they are
recomputed here from EFE's test_predictions_fold_<k> files: per fold, the sum
of the chosen algorithm's runtime plus the selector's recorded overhead, scored
as (AS - VBS)/(SBS - VBS) with the SBS by total time over the whole dataset,
the same as main.py. The script checks that the sorted recomputed values agree
with par10scores.json. Problems whose prediction files cannot be recomputed
(CarSequencing names an algorithm missing from the dataset) are skipped.

ZeroFolio's per-fold gaps come from runs.csv (newest run per config); by
default the dimension with the lowest fold-mean gap, or --dim.

Usage: python plot_paired_folds.py [--csv runs.csv] [--dim D] [--metric manhattan|cosine] [--out paired_folds_<metric>.png]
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
EFE = HERE.parent / "EFE_project" / "data"
BLUE, RED = "#4C72B0", "#C44E52"
FLOOR = 0.005  # log axis: gaps below this are drawn at it

# par10scores key -> folder in data/predictions/<problem>/ (K-means and neural selectors).
EFE_DIRS = {
    "($cNN, K$)": "kmeans_competitive",
    "($t, K$)": "tanh_only",
    "($p, K$)": "probabilities_only",
    "($bNN, K$)": "kmeans_fully_neural",
    "($F2F, K$)": "kmeans_fzn2feat",
    "BNN": "fully_neural",
}


def efe_fold_gaps(problem: str, key: str, n_folds: int) -> np.ndarray | None:
    """EFE's per-fold test gaps in fold order, or None if not recomputable."""
    pred_dir = EFE / "predictions" / problem / EFE_DIRS.get(key, "?")
    if not pred_dir.is_dir():
        print(f"{problem}: no prediction folder for {key}")
        return None
    records = json.loads((EFE / "datasets" / f"{problem}.json").read_text())
    times = {r["instance_name"]: {x["combination"]: x["time"] for x in r["all_times"]} for r in records}
    algs = sorted(next(iter(times.values())))
    sbs = min(algs, key=lambda a: sum(t[a] for t in times.values()))
    gaps = []
    for k in range(n_folds):
        preds = json.loads((pred_dir / f"test_predictions_fold_{k}").read_text())
        try:
            a = sum(times[p["inst"]][p["chosen_option"]] + p["time"] for p in preds)
        except KeyError as e:
            print(f"{problem}: cannot recompute {key}, unknown name {e}")
            return None
        s = sum(times[p["inst"]][sbs] for p in preds)
        v = sum(min(times[p["inst"]].values()) for p in preds)
        gaps.append((a - v) / (s - v))
    gaps = np.array(gaps)

    ref = sorted(json.loads((EFE / "predictions" / problem / "par10scores.json").read_text())
                 ["test"]["scores"][key]["normalized"])
    diff = np.max(np.abs(np.sort(gaps) - ref) / np.maximum(np.abs(ref), 1e-9))
    print(f"{problem} {key}: recomputed vs par10scores.json, max relative difference {diff:.2%}")
    return gaps


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--csv", type=Path, default=HERE / "runs.csv")
    ap.add_argument("--dim", type=int, help="ZeroFolio dimension (default: best fold mean per problem)")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--metric", default="manhattan", help="k-NN metric to plot (runs.csv has several)")
    args = ap.parse_args()
    args.out = args.out or HERE / f"paired_folds_{args.metric}.png"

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

    panels = []
    for problem in sorted(by_problem):
        rs = by_problem[problem]
        key = rs[0]["efe_best_method"]
        if not key:
            continue
        if args.dim is not None:
            dim = args.dim
        else:
            dim = int(min(rs, key=lambda r: float(r["run_fold_mean_gap"]))["output_dim"])
        zf_rows = sorted((r for r in rs if int(r["output_dim"]) == dim), key=lambda r: int(r["fold"]))
        if not zf_rows:
            print(f"{problem}: no run at dim {dim}")
            continue
        efe = efe_fold_gaps(problem, key, len(zf_rows))
        if efe is None:
            continue
        zf = np.array([float(r["fold_gap"]) for r in zf_rows])
        panels.append((problem, key, dim, efe, zf))
    if not panels:
        raise SystemExit("nothing to plot")

    fig, axes = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 4.8), squeeze=False)
    for ax, (problem, key, dim, efe, zf) in zip(axes[0], panels):
        folds = np.arange(len(zf))
        e, z = np.maximum(efe, FLOOR), np.maximum(zf, FLOOR)
        for f in folds:
            worse = zf[f] > efe[f]
            ax.plot([f, f], [e[f], z[f]], color=BLUE if not worse else "#999999", lw=1.6, zorder=1,
                    alpha=0.9 if worse else 0.6)
        ax.scatter(folds, e, color=RED, s=40, zorder=3, label=f"EFE best {key}  (mean {efe.mean():.3f})")
        ax.scatter(folds, z, color=BLUE, s=40, marker="D", zorder=3, label=f"ZeroFolio dim {dim}  (mean {zf.mean():.3f})")
        for f in folds:
            if max(zf[f], efe[f]) > 1:  # label the folds where someone loses to the SBS
                for val, y, c in ((zf[f], z[f], BLUE), (efe[f], e[f], RED)):
                    ax.annotate(f"{val:.2f}", (f, y), textcoords="offset points", xytext=(6, -3),
                                fontsize=7, color=c)
        ax.axhline(1.0, color="grey", ls=":", lw=1.2, label="SBS (gap = 1)")
        ax.set_yscale("log")
        ax.set_xticks(folds)
        ax.set_xlim(-0.6, len(folds) - 0.2)
        ax.set_xlabel("test fold")
        ax.set_ylabel("gap  (AS − VBS) / (SBS − VBS), log scale")
        n_better = int((zf < efe).sum())
        ax.set_title(f"{problem}: ZeroFolio better on {n_better}/{len(folds)} folds", fontsize=10)
        ax.grid(axis="y", which="both", alpha=0.25)
        ax.legend(fontsize=7.5, loc="upper center", bbox_to_anchor=(0.5, -0.14), ncol=2, frameon=False)

    skipped = sorted(set(by_problem) - {p for p, *_ in panels})
    note = f"; skipped (EFE folds not recomputable): {', '.join(skipped)}" if skipped else ""
    fig.suptitle("Per-fold gap, EFE best vs ZeroFolio; lower is better, grey link = ZeroFolio worse" + note,
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
