import csv
import hashlib
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import zerofolio as zf

from essence_text import iter_instance_texts

# --- Settings ---
EMBED_MODEL = "gemini-embedding-2"  # Gemini Embedding 2, as in the paper
OUTPUT_DIM = 3072 // 1  # embedding output dimensionality
SYSTEM_PROMPT = ""
ESSENCE_PATH = Path("../EFE_project/data/models/SocialGolfers/SocialGolfers.essence")
DATASET_PATH = Path("../EFE_project/data/datasets/SocialGolfers.json")
K_NEIGHBOURS = 10
METRIC = "cosine"
N_FOLDS = 10

CACHE_ROOT = Path(__file__).parent / "cache" / "embeddings"
SAVE_EVERY = 50  # flush partial embeddings to disk every N API calls (allows resuming)
MAX_WORKERS = 8  # concurrent embed requests; lower it if 429s keep coming
MAX_RETRIES = 3  # per request, exponential backoff (1, 2, 4, ... s, capped at 60 s)
RETRY_CODES = {429, 500, 502, 503, 504}
USE_BATCH_API = False  # True: one Gemini Batch API job (cheaper, but may take hours)
BATCH_POLL_SECONDS = 60


# --- Embedding cache ---
# Layout: cache/embeddings/<problem>/<model>/dim<D>/<inputs_sha12>/
#   embeddings.npy  float32 (n_records, D), NaN rows = not embedded yet
#   meta.json       model, dim, system prompt, source paths, instance names
# <inputs_sha12> hashes the exact strings sent to the model (system prompt + every
# record's text, in order), so any change to the prompt, the spec, the comment
# stripping or the dataset lands in a new directory instead of reusing stale vectors.
def cache_dir_for(inputs: list[str]) -> Path:
    h = hashlib.sha256()
    for s in inputs:
        h.update(s.encode())
        h.update(b"\x00")
    problem = DATASET_PATH.stem
    return CACHE_ROOT / problem / EMBED_MODEL / f"dim{OUTPUT_DIM}" / h.hexdigest()[:12]


def save_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, arr)
    os.replace(tmp, path)


def load_or_compute_embeddings(
    inputs: list[str], instance_names: list[str]
) -> np.ndarray:
    out_dir = cache_dir_for(inputs)
    emb_path, meta_path = out_dir / "embeddings.npy", out_dir / "meta.json"

    if emb_path.exists():
        emb = np.load(emb_path)
        assert emb.shape == (len(inputs), OUTPUT_DIM), (
            f"cached shape {emb.shape} mismatch"
        )
    else:
        out_dir.mkdir(parents=True, exist_ok=True)
        meta = {
            "model": EMBED_MODEL,
            "output_dim": OUTPUT_DIM,
            "system_prompt": SYSTEM_PROMPT,
            "essence_path": str(ESSENCE_PATH),
            "dataset_path": str(DATASET_PATH),
            "n_records": len(inputs),
            "instance_names": instance_names,
            "example_input": inputs[0],
        }
        meta_path.write_text(json.dumps(meta, indent=2))
        emb = np.full((len(inputs), OUTPUT_DIM), np.nan, dtype=np.float32)

    missing = np.flatnonzero(np.isnan(emb).any(axis=1))
    if len(missing):
        print(f"embedding {len(missing)}/{len(inputs)} records -> {out_dir}")
        from google import genai
        from google.genai import types

        client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
        config = types.EmbedContentConfig(output_dimensionality=OUTPUT_DIM)
        if USE_BATCH_API or (out_dir / "batch_job.json").exists():
            embed_with_batch(client, types, config, inputs, missing, emb, out_dir)
        else:
            embed_concurrently(client, config, inputs, missing, emb, emb_path)
        save_atomic(emb_path, emb)
        still_missing = int(np.isnan(emb).any(axis=1).sum())
        if still_missing:
            raise RuntimeError(
                f"{still_missing} records still have no embedding; rerun to retry them"
            )
    else:
        print(f"loaded cached embeddings from {out_dir}")
    return emb


# Online API: MAX_WORKERS requests in flight at once (the client is thread-safe).
# Rate-limit (429) and server errors are retried with exponential backoff. A row
# that still fails stays NaN, so the caller reports it and a rerun retries it.
def embed_one(client, config, text: str) -> list[float]:
    from google.genai import errors

    for attempt in range(MAX_RETRIES):
        try:
            result = client.models.embed_content(
                model=EMBED_MODEL, contents=text, config=config
            )
            return result.embeddings[0].values
        except errors.APIError as e:
            if e.code not in RETRY_CODES or attempt == MAX_RETRIES - 1:
                raise
            time.sleep(min(60.0, 2.0**attempt) + random.random())
    raise AssertionError("unreachable")


def embed_concurrently(client, config, inputs, missing, emb, emb_path: Path) -> None:
    pool = ThreadPoolExecutor(max_workers=MAX_WORKERS)
    futures = {pool.submit(embed_one, client, config, inputs[i]): i for i in missing}
    n_done = n_err = 0
    try:
        for fut in as_completed(futures):
            i = futures[fut]
            try:
                emb[i] = fut.result()
                n_done += 1
            except Exception as e:  # keep going; the row stays NaN
                n_err += 1
                print(f"  row {i} failed: {e}")
            if (n_done + n_err) % SAVE_EVERY == 0:
                save_atomic(emb_path, emb)
                print(f"  {n_done + n_err}/{len(missing)} ({n_err} failed)")
    finally:  # also on Ctrl-C: drop queued requests, keep what finished
        pool.shutdown(wait=False, cancel_futures=True)
        save_atomic(emb_path, emb)


# Batch API: submit one job for the missing rows and poll until it finishes.
# The job name and its row indices go to <cache dir>/batch_job.json right after
# submission, so if this script is interrupted the next run resumes polling the
# same job instead of submitting (and paying for) a second one.
def embed_with_batch(
    client, types, config, inputs, missing, emb, out_dir: Path
) -> None:
    job_path = out_dir / "batch_job.json"
    if job_path.exists():
        saved = json.loads(job_path.read_text())
        job_name, indices = saved["name"], saved["indices"]
        print(f"resuming batch job {job_name} ({len(indices)} requests)")
    else:
        indices = [int(i) for i in missing]
        job = client.batches.create_embeddings(
            model=EMBED_MODEL,
            src=types.EmbeddingsBatchJobSource(
                inlined_requests=types.EmbedContentBatch(
                    contents=[inputs[i] for i in indices], config=config
                )
            ),
            config={"display_name": f"{DATASET_PATH.stem}-{out_dir.name}"},
        )
        job_name = job.name
        job_path.write_text(json.dumps({"name": job_name, "indices": indices}))
        print(f"submitted batch job {job_name} ({len(indices)} requests)")

    done_states = {
        "JOB_STATE_SUCCEEDED",
        "JOB_STATE_FAILED",
        "JOB_STATE_CANCELLED",
        "JOB_STATE_EXPIRED",
    }
    while True:
        job = client.batches.get(name=job_name)
        state = job.state.name
        if state in done_states:
            break
        print(f"  {time.strftime('%H:%M:%S')} {state}")
        time.sleep(BATCH_POLL_SECONDS)

    job_path.unlink()  # finished either way; a rerun submits a fresh job for what is still missing
    if state != "JOB_STATE_SUCCEEDED":
        raise RuntimeError(f"batch job {job_name} ended in {state}: {job.error}")

    responses = job.dest.inlined_embed_content_responses
    assert len(responses) == len(indices), (
        f"{len(responses)} responses for {len(indices)} requests"
    )
    n_err = 0
    for i, r in zip(indices, responses):  # responses come back in request order
        if r.error is not None or r.response is None:
            n_err += 1
            continue
        emb[i] = r.response.embedding.values
    print(f"batch done: {len(indices) - n_err} embedded, {n_err} failed")


# --- Run report ---
# Every run writes into the cache dir of the embeddings it used:
#   results_<stamp>.json     settings, SBS, pooled and per-fold scores, AS/SBS/VBS
#                            per-instance time stats, how often each algorithm was picked
#   predictions_<stamp>.csv  one row per tested instance: fold, chosen algorithm, times
#   results.csv              one summary row per run, appended; compare runs here
# A timeout is time >= TIMEOUT: some over-cutoff runs in the EFE data are stored
# unpenalised (e.g. 3650 s) instead of as 36000, so `== 36000` would miss them.
TIMEOUT = 3600


def gap(as_t: float, sbs_t: float, vbs_t: float) -> float:
    """(AS - VBS) / (SBS - VBS): 0 = oracle, 1 = no better than the SBS."""
    return float((as_t - vbs_t) / (sbs_t - vbs_t)) if sbs_t != vbs_t else float("nan")


def time_stats(t: np.ndarray) -> dict:
    return {
        "total": float(t.sum()),
        "mean": float(t.mean()),
        "median": float(np.median(t)),
        "p90": float(np.percentile(t, 90)),
        "p95": float(np.percentile(t, 95)),
        "p99": float(np.percentile(t, 99)),
        "timeouts": int((t >= TIMEOUT).sum()),
    }


def scores(as_rt: np.ndarray, sbs_rt: np.ndarray, vbs_rt: np.ndarray) -> dict:
    a, s, v = as_rt.sum(), sbs_rt.sum(), vbs_rt.sum()
    return {
        "n": len(as_rt),
        "as": float(a),
        "sbs": float(s),
        "vbs": float(v),
        "as_over_sbs": float(a / s),
        "gap": gap(a, s, v),
        "as_timeouts": int((as_rt >= TIMEOUT).sum()),
        "picked_vbs_rate": float((as_rt == vbs_rt).mean()),
    }


# --- EFE paper reference ---
# EFE_project ships the paper's test scores in data/predictions/<problem>/par10scores.json
# (CarSequencing, CoveringArray, SocialGolfers; none for FLECC). `normalized` holds the
# per-fold gap (AS-VBS)/(SBS-VBS) of each selector. Its per-fold *order* does not match
# the fold numbering, so only the fold mean is comparable. The fold means reproduce
# from EFE's own prediction files with the same split and SBS as here; AutoFolio's
# include its selection overhead, and fzn2feat's are higher (feature-extraction cost).
EFE_METHODS = {  # par10scores key -> readable name (features, selector)
    "($cNN, K$)": "cNN features + K-means",
    "($t, K$)": "cNN tanh only + K-means",
    "($p, K$)": "cNN probabilities only + K-means",
    "($bNN, K$)": "bNN features + K-means",
    "($F2F, K$)": "fzn2feat + K-means",
    "($cNN, A$)": "cNN features + AutoFolio",
    "($bNN, A$)": "bNN features + AutoFolio",
    "($F2F, A$)": "fzn2feat + AutoFolio",
    "BNN": "B-NN (fully neural selector)",
}


def efe_comparison(our_fold_mean_gap: float) -> dict | None:
    path = (
        DATASET_PATH.parent.parent
        / "predictions"
        / DATASET_PATH.stem
        / "par10scores.json"
    )
    if not path.exists():
        return None
    scores_ = json.loads(path.read_text())["test"]["scores"]
    methods = sorted(
        (
            {
                "key": key,
                "method": EFE_METHODS.get(key, key),
                "fold_mean_gap": float(np.mean(v["normalized"])),
            }
            for key, v in scores_.items()
        ),
        key=lambda m: m["fold_mean_gap"],
    )
    best = methods[0]
    return {
        "source": str(path),
        "metric": "mean over the 10 test folds of (AS-VBS)/(SBS-VBS); lower is better",
        "zerofolio_fold_mean_gap": our_fold_mean_gap,
        "efe_methods": methods,
        "efe_best": best,
        "beats_efe_best": our_fold_mean_gap < best["fold_mean_gap"],
        "rank": 1 + sum(m["fold_mean_gap"] < our_fold_mean_gap for m in methods),
        "n_compared": len(methods) + 1,
    }


def write_report(
    out_dir: Path, records, algorithms, runtimes, sbs_idx, tested, predicted, fold_of
) -> dict:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    rt = runtimes[tested]
    as_rt = rt[np.arange(len(tested)), predicted]
    sbs_rt, vbs_rt = rt[:, sbs_idx], rt.min(axis=1)

    folds = []
    for k in np.unique(fold_of):
        m = fold_of == k
        folds.append({"fold": int(k), **scores(as_rt[m], sbs_rt[m], vbs_rt[m])})
    picks = np.bincount(predicted, minlength=len(algorithms))
    report = {
        "timestamp": stamp,
        "settings": {
            "embed_model": EMBED_MODEL,
            "output_dim": OUTPUT_DIM,
            "system_prompt": SYSTEM_PROMPT,
            "essence_path": str(ESSENCE_PATH),
            "dataset_path": str(DATASET_PATH),
            "k_neighbours": K_NEIGHBOURS,
            "metric": METRIC,
            "n_folds": N_FOLDS,
        },
        "cache_dir": str(out_dir),
        "n_records": len(records),
        "sbs": algorithms[sbs_idx],
        "pooled": scores(as_rt, sbs_rt, vbs_rt),  # sums over all tested instances
        "fold_mean": {  # mean of per-fold scores (EFE's par10scores.json convention)
            "gap": float(np.mean([f["gap"] for f in folds])),
            "as_over_sbs": float(np.mean([f["as_over_sbs"] for f in folds])),
        },
        "folds": folds,
        "per_instance_time": {
            "as": time_stats(as_rt),
            "sbs": time_stats(sbs_rt),
            "vbs": time_stats(vbs_rt),
        },
        "algorithm_picks": {a: int(c) for a, c in zip(algorithms, picks)},
    }
    report["efe_comparison"] = efe_comparison(report["fold_mean"]["gap"])
    (out_dir / f"results_{stamp}.json").write_text(json.dumps(report, indent=2))

    with open(out_dir / f"predictions_{stamp}.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "row",
                "instance_name",
                "fold",
                "chosen",
                "as_time",
                "sbs_time",
                "vbs_time",
                "vbs_algorithm",
            ]
        )
        for j, i in enumerate(tested):
            w.writerow(
                [
                    int(i),
                    records[i]["instance_name"],
                    int(fold_of[j]),
                    algorithms[predicted[j]],
                    as_rt[j],
                    sbs_rt[j],
                    vbs_rt[j],
                    algorithms[int(rt[j].argmin())],
                ]
            )

    p = report["pooled"]
    summary = {
        "timestamp": stamp,
        "k": K_NEIGHBOURS,
        "metric": METRIC,
        "essence": ESSENCE_PATH.name,
        "system_prompt": SYSTEM_PROMPT,
        "pooled_gap": round(p["gap"], 4),
        "pooled_as_over_sbs": round(p["as_over_sbs"], 4),
        "fold_mean_gap": round(report["fold_mean"]["gap"], 4),
        "worst_fold_gap": round(max(f["gap"] for f in folds), 4),
        "as_timeouts": p["as_timeouts"],
        "picked_vbs_rate": round(p["picked_vbs_rate"], 4),
        "as_mean": round(report["per_instance_time"]["as"]["mean"], 2),
        "sbs_mean": round(report["per_instance_time"]["sbs"]["mean"], 2),
        "vbs_mean": round(report["per_instance_time"]["vbs"]["mean"], 2),
    }
    efe = report["efe_comparison"]
    summary["efe_best_method"] = efe["efe_best"]["method"] if efe else ""
    summary["efe_best_fold_mean_gap"] = (
        round(efe["efe_best"]["fold_mean_gap"], 4) if efe else ""
    )
    summary["rank_vs_efe"] = f"{efe['rank']}/{efe['n_compared']}" if efe else ""
    index = out_dir / "results.csv"
    rows, fields = [], list(summary)
    if index.exists():
        with open(index, newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(reader)
            old = reader.fieldnames or []
        fields = old + [f for f in summary if f not in old]  # new columns appended
    with open(index, "w", newline="") as fh:  # rewritten so older rows get new columns
        w = csv.DictWriter(fh, fieldnames=fields, restval="")
        w.writeheader()
        w.writerows(rows + [summary])
    print(
        f"report: {out_dir}/results_{stamp}.json, predictions_{stamp}.csv, results.csv"
    )
    return report


# --- Data ---
records = json.loads(DATASET_PATH.read_text())
algorithms = sorted({t["combination"] for r in records for t in r["all_times"]})
algo_col = {a: i for i, a in enumerate(algorithms)}

# (n_instances, n_algorithms), already PAR10 (36000 = timeout)
runtimes = np.full((len(records), len(algorithms)), np.nan)
for i, r in enumerate(records):
    for t in r["all_times"]:
        runtimes[i, algo_col[t["combination"]]] = t["time"]

inputs = [
    SYSTEM_PROMPT + text for _, text in iter_instance_texts(ESSENCE_PATH, DATASET_PATH)
]
embeddings = load_or_compute_embeddings(inputs, [r["instance_name"] for r in records])

# --- 10-fold CV, same contiguous split as EFE_project get_dataloader ---
# Fold k tests [k*B, (k+1)*B) with B = N // 10; the trailing N % 10 records are never
# tested. all_predict.py fits on train + validation, i.e. every record outside the fold.
# SBS = lowest total PAR10 over the whole dataset, as in all_predict.py.
n = len(records)
bucket_size = n // N_FOLDS
sbs_idx = int(runtimes.sum(axis=0).argmin())
print(f"N={n}  fold size={bucket_size}  SBS={algorithms[sbs_idx]}")

tested, predicted, fold_of = [], [], []  # per tested instance, in fold order
for k in range(N_FOLDS):
    test_idx = np.arange(k * bucket_size, (k + 1) * bucket_size)
    train_idx = np.setdiff1d(np.arange(n), test_idx)

    selector = zf.KNNSelector(k=K_NEIGHBOURS, metric=METRIC)
    selector.fit(embeddings[train_idx], runtimes[train_idx])
    pred = np.asarray(selector.predict(embeddings[test_idx]))

    test_rt = runtimes[test_idx]
    as_t = test_rt[np.arange(len(pred)), pred].sum()
    sbs_t = test_rt[:, sbs_idx].sum()
    vbs_t = test_rt.min(axis=1).sum()
    (
        tested.append(test_idx),
        predicted.append(pred),
        fold_of.append(np.full(len(pred), k)),
    )
    print(f"fold {k}: AS/SBS={as_t / sbs_t:.3f}  gap={gap(as_t, sbs_t, vbs_t):.3f}")

report = write_report(
    cache_dir_for(inputs),
    records,
    algorithms,
    runtimes,
    sbs_idx,
    np.concatenate(tested),
    np.concatenate(predicted),
    np.concatenate(fold_of),
)
pooled = report["pooled"]
print(
    f"pooled: AS/SBS={pooled['as_over_sbs']:.3f}  gap (AS-VBS)/(SBS-VBS)={pooled['gap']:.3f}"
    f"  |  mean over folds: gap={report['fold_mean']['gap']:.3f}"
)

efe = report["efe_comparison"]
if efe is None:
    print(f"no EFE reference scores for {DATASET_PATH.stem}")
else:
    print(
        f"\nvs EFE paper ({DATASET_PATH.stem}, mean over folds of the gap, lower is better):"
    )
    rows = efe["efe_methods"] + [
        {
            "method": f"ZeroFolio (k={K_NEIGHBOURS}, {METRIC}, dim {OUTPUT_DIM})",
            "fold_mean_gap": efe["zerofolio_fold_mean_gap"],
            "ours": True,
        }
    ]
    for r in sorted(rows, key=lambda r: r["fold_mean_gap"]):
        mark = "  <-- this run" if r.get("ours") else ""
        print(f"  {r['fold_mean_gap']:8.3f}  {r['method']}{mark}")
    print(
        f"  rank {efe['rank']}/{efe['n_compared']}; EFE best = {efe['efe_best']['method']} "
        f"({efe['efe_best']['fold_mean_gap']:.3f})"
    )
