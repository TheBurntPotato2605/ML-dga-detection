# Changelog

All notable changes to this project are documented here, in reverse
chronological order (newest first).

## v3 — Discriminative features + word segmentation + hyperparameter tuning

**Goal**: push detection rate as high as possible, especially for the
hardest-to-detect DGA families (dictionary-based DGA, and families that
performed poorly in v2).

**Changes**:
- Added `word_covered_ratio` and `word_count` features (`WordSegmenter`
  class in `src/features.py`): dynamic-programming word-segmentation
  against an English dictionary, directly targeting dictionary-based DGA
  (`banjori`, `matsnu`, `suppobox`) that concatenates real words to keep
  entropy low and evade traditional n-gram detection.
- Replaced the single-direction "natural language" n-gram score with a
  **discriminative log-likelihood-ratio**: a second pair of n-gram scorers
  is now trained on the DGA domains in the training set, and the feature
  `bigram_llr` / `trigram_llr` = `dga_score - natural_score` is used instead
  of (in addition to) the natural-language score alone. This gives the model
  a direct "how DGA-like vs how natural" signal rather than a single
  one-sided measurement.
- Feature count increased from 9 to 15.
- Tuned hyperparameters for both models:
  - XGBoost: `n_estimators` 300→400, `max_depth` 6→7, `learning_rate` 0.1→0.08,
    added `subsample=0.9` and `colsample_bytree=0.9` for regularization.
  - RandomForest: `n_estimators` 300→400, added an explicit `max_depth=25` cap
    (previously unbounded) to balance accuracy against training time.
- Result: XGBoost train accuracy improved from 88.9% (v2) to 93.0% with the
  new feature set and hyperparameters. Full held-out test evaluation
  confirmed the improvement is real, not just a training-set artifact:
  - XGBoost: accuracy 83.7% → 85.5%, recall 73.2% → 76.1%, FPR 5.8% → 5.1%
  - RandomForest: accuracy 81.4% → 86.6%, recall 69.2% → 77.7%, FPR 6.5% → 4.4%
  - Notably, RandomForest now leads XGBoost on every overall metric with the
    new 15-feature set — a reversal from v2, where XGBoost led across the board.
  - Dictionary-based DGA families (the hardest segment, see v2 notes) improved
    meaningfully: `matsnu` roughly 1-27% → 36-44% detection, `suppobox`
    roughly 9-17% → 31-33%, depending on model. Still well below random-string
    DGA families (>99%), but a clear step in the right direction.
- **Known issue (not yet fixed)**: the RandomForest hyperparameters above
  (`max_depth=25, min_samples_leaf=2`) produce a `random_forest.pkl` of
  **~1.6GB** when trained on the full 580K-row training set — far too large
  to commit to the repo (GitHub hard-blocks files over 100MB), and a training
  accuracy of ~98% vs ~86.6% test accuracy indicates clear overfitting. As a
  result, `models/random_forest.pkl` is excluded via `.gitignore`; running
  `src/train.py` locally will reproduce this large file. Retuning toward a
  shallower, more regularized tree is planned for a future version (see
  "Next steps" in the README).
- `evaluate.py` rewritten to evaluate and directly compare RandomForest vs
  XGBoost side by side, with two new charts: overall metric comparison and
  per-family detection rate comparison.

## v2 — Independent train/test datasets, RandomForest vs XGBoost comparison

**Goal**: establish a trustworthy evaluation methodology and a reusable
baseline pipeline.

**Changes**:
- Train and test data now come from **two fully independent sources**:
  - Train: `chrmor/DGA_domains_dataset` (25 DGA families)
  - Test: `hmaccelerate/DGA_Detection` (58 DGA families, 35 of which are
    completely absent from train)
  This avoids the common pitfall of a random split on a single dataset,
  which tends to produce misleadingly high accuracy by letting the model
  learn dataset-specific quirks rather than genuine DGA characteristics.
- Baseline feature set: 9 lexical/statistical features (length, entropy,
  vowel/consonant ratio, digit ratio, unique-char ratio, consecutive-run
  features, and single-direction natural-language bigram/trigram score).
- Both RandomForest and XGBoost trained and evaluated for comparison.
- Evaluation breaks down detection rate by DGA family, separating families
  seen during training from completely new ones — this is the most reliable
  indicator of real-world generalization.
- `evaluate.py` auto-generates charts on every run: detection rate per
  family, confusion matrix, and family sample-count distribution.
- CLI demo (`scripts/predict.py`) added: scores an arbitrary domain and
  prints a short explanation based on the most salient features.

## v1 — Initial pipeline

- Basic project scaffolding: data download script, feature engineering
  module, training script, evaluation script.
- 9 lexical/statistical features, RandomForest + XGBoost baseline.
