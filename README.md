# ZeroFolio on Essence instances

Algorithm selection with ZeroFolio (Szeider) (Gemini `gemini-embedding-2` text embeddings of the Essence spec plus instance, then weighted k-NN with k=10, Manhattan distance), compared with the best method of the EFE paper (Pellegrino et al., CP 2025) on its own 10-fold split.

![Per-fold gap, EFE best vs ZeroFolio](fold_boxplots_manhattan.png)

Gap = (AS − VBS)/(SBS − VBS) per test fold, lower is better, 1 = single best solver.

- **CarSequencing:** EFE's box sits below every ZeroFolio box. ZeroFolio's best fold mean is 0.47 (dim 1536), against 0.31 for EFE.
- **CoveringArray:** ZeroFolio's median fold (0.20) beats EFE's (0.38), but a single fold at 33.9 lifts its mean to 3.57, against 0.37 for EFE.
- **SocialGolfers:** ZeroFolio's median folds (0.16–0.29) beat EFE's (0.65), but folds 1 and 7 (5.8 and 2.8) push its mean to about 1.0, against 0.62 for EFE.
- Embedding dimension matters little beyond 384. ZeroFolio's weak point is rare, catastrophic folds rather than typical ones.
