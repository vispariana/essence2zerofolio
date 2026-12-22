# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

This repo is a sub-project of `trans2feat2`. Read `../CLAUDE.md` first: it covers the research goal, the EFE_project data (`../EFE_project/data/datasets/<Problem>.json`), its PAR10 convention and its contiguous CV folds. None of that is repeated here. The apparent aim of this repo is to apply ZeroFolio (Szeider, `../papers/12_Algorithm_Selection_with_Ze.pdf`) to the Essence instances. As of the initial commit, no project code exists yet.

## Environment and commands

- This is a `uv` project on **Python 3.14** (`.python-version`). Dependencies: `zerofolio` (PyPI 0.1.1, numpy only), `google-genai`, and for plotting `matplotlib`, `scikit-learn` and `umap-learn`. Add packages with `uv add <pkg>` and run scripts with `uv run python <script>.py`.
- There are no tests, no linter and no build step.
- `essence_text.py` builds each input text: the Essence spec plus the record's `instance_value`, both passed through `strip_comments`. It removes whole-line and end-of-line `$` comments, and returns text that has no `$` unchanged byte for byte, which keeps cache hashes stable. Comments matter mostly for CarSequencing: every instance carries a `$ Visualisation for usage` block, about 27% of its params text. In SocialGolfers only row 252 (ThomasKirkman) has comments. CoveringArray has none. FLECC records have no `instance_value` at all.
- `main.py` embeds every record, caches the vectors and runs ZeroFolio k-NN over the EFE 10-fold split. Run it from `trans2feat2/` (its data paths are relative to there), as `zerofolioessence/.venv/bin/python zerofolioessence/main.py`. `uv run` fails in the sandbox because it cannot reach `~/.cache/uv`.
- The online embedding path keeps `MAX_WORKERS` (default 8) requests in flight with a thread pool. It retries 429 and 5xx errors with exponential backoff, up to `MAX_RETRIES`. A row that still fails stays NaN, so a rerun retries it. Ctrl-C saves what has finished.
- The embedding cache is `cache/embeddings/<problem>/<model>/dim<D>/<sha12>/` (gitignored). `sha12` hashes the exact strings sent to the model, including the system prompt, so any change to the inputs gets a fresh directory. Each directory holds `embeddings.npy` (NaN rows mean not yet embedded; reruns resume) and `meta.json`.
- Every `main.py` run writes a report into the cache dir of the embeddings it used:
  - `results_<stamp>.json`: settings, SBS, pooled and fold-mean scores, per-fold scores, AS/SBS/VBS time stats (mean, median, p90/p95/p99, timeouts) and how often each algorithm was picked.
  - `predictions_<stamp>.csv`: one row per tested instance, with its fold, the chosen algorithm and the AS, SBS and VBS times.
  - `results.csv`: one summary row appended per run, for comparing runs that used different settings.
  - "Pooled" sums over all tested instances. "Fold mean" averages the per-fold scores, which is the convention of EFE's `par10scores.json`.
  - **EFE comparison** (`efe_comparison` in the JSON; `efe_best_*` and `rank_vs_efe` in `results.csv`; also printed as a ranked table). It compares this run's fold-mean gap with the EFE paper's test scores, which are stored in `EFE_project/data/predictions/<problem>/par10scores.json`. Those exist for CarSequencing, CoveringArray and SocialGolfers, but not for FLECC.
    - Only fold means are comparable, because the per-fold `normalized` lists are not in fold order.
    - The fold means do reproduce from EFE's own prediction files with the same split and SBS. AutoFolio's include its selection overhead. fzn2feat's are higher than recomputed, presumably because they include feature-extraction cost.
    - CarSequencing's prediction files name `or-tools-1_06_chPrunedLevels.eprime`, which is not in the dataset, so its scores cannot be recomputed.
  - When the summary columns change, `results.csv` is rewritten with the merged header, so older rows get blank new columns.
  - A timeout is any time ≥ 3600, because some over-cutoff runs in the EFE data are stored unpenalised (for example 3650 s) instead of as 36000.
- `USE_BATCH_API = True` submits the missing rows as one Gemini Batch API job (`client.batches.create_embeddings`, which is experimental in google-genai 3.11). While a job is pending, `batch_job.json` in the cache dir holds its name and row indices. A rerun resumes polling that job, even with the flag off, rather than paying for a second one.
- `visualize.py <embeddings.npy>` projects embeddings to 2-D and saves one scatter panel per algorithm (`--algs pca tsne umap mds isomap spectral`). `--color best|solver|model|vbs|fold|none` reads labels from the dataset named in the `meta.json` next to the .npy, or from `--dataset`. By default it writes `viz_<algs>_<color>.png` next to the .npy. See `--help` for the metric, PCA pre-reduction, perplexity, neighbour count and sampling options. In the sandbox, set `NUMBA_CACHE_DIR=$TMPDIR/numba MPLCONFIGDIR=$TMPDIR/mpl`.
- `README.md` is empty.

## Local data (gitignored, not in the repo)

`.gitignore` excludes `embeddings/`, `*.zip` and `zerofolio-supplement/`. These hold the ZeroFolio paper's supplement (Zenodo 10.5281/zenodo.21296905):

- **`embeddings/<ASlib scenario>/s<seed>/*.npz`**: the paper's Gemini embeddings for 11 ASlib scenarios.
  - Seeds: 42, 100 and 500 for every scenario. SAT12-ALL also has 200, 300, 400, 600, 700 and 800.
  - One file per instance. The filename is the ASlib `instance_id` with `/` replaced by `__`, plus `.npz`.
  - Keys: `embedding` (3072 float64), `instance_id`, `model` (`gemini-embedding-2-preview`), `strategy` (`zdk_line_shuffle`), `max_chars` (10000), `dim` and `text_len`.
  - These are SAT, MaxSAT, CSP, ASP, QBF, MIP and graph instances. None are Essence.
- **`zerofolio-supplement/`**: CSVs that reproduce every table in the paper. Its `README.md` explains which file is which.
  - Headline numbers are the **mean over seeds**. The `A_perfold_*` files use seed 42 only.
  - There are two PAR10 conventions. `main_results.csv` pools over instances. `A_perfold_summary.csv` and `D_hybrid_results.csv` average over folds.
- **The extracted `zerofolio-supplement/` is incomplete.** Its README refers to `tool/` (`evaluate.py`, `serialize.py`, `embed.py`, `load_aslib.py`, `download_aslib.sh`, `examples/`), `LICENSE` and `requirements.txt`. These are only inside `supplement.zip`: unzip them if needed. The ASlib scenario data (runtimes, features, CV splits) is not downloaded. Get it with `tool/download_aslib.sh`.

## zerofolio library internals

The source is short: `.venv/lib/python3.14/site-packages/zerofolio/`. Things that matter when reusing it:

- `serialize(path, strategy="line_shuffle", max_chars=10000, seed=42)` takes a **file path**, not a string. EFE instances live as text inside JSON (`instance_value`, `instance_value_json`), so either write them to temporary files or reimplement the serializer.
  - The shuffle permutes line indices with `np.random.RandomState(seed).shuffle`.
  - It then truncates at the last newline before `max_chars`.
  - Essence params are usually far shorter than 10k characters, so for them the shuffle only reorders lines and nothing is truncated.
- `KNNSelector(k=10, metric="manhattan"|"cosine")` is brute force with a Python loop over test rows.
  - It takes the k nearest neighbours and weights each by `1/(d+1e-8)`.
  - Its score per algorithm is the weighted mean of the neighbours' runtimes, and it predicts the argmin.
  - So it consumes the full runtime matrix, which should be PAR10. An EFE `all_times` list must first be pivoted into an `(n_instances, n_algorithms)` array with a fixed column order.
  - `fit` raises if there are fewer training rows than `k`.
