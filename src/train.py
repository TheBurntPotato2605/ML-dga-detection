"""
train.py
--------
Trains all scoring artifacts and both models (RandomForest, XGBoost) on the
training set.

Artifacts trained:
- bigram/trigram "natural language" scorer: fit on English dictionary words +
  legitimate domains from the training set.
- bigram/trigram "DGA" scorer: fit on the DGA domains from the training set,
  capturing common n-gram patterns shared across known DGA algorithms. Used
  together with the natural-language scorer to compute a log-likelihood-ratio
  feature (bigram_llr / trigram_llr) - a much stronger discriminative signal
  than a single-direction score.
- WordSegmenter: dictionary-based word-segmentation coverage, targets
  dictionary-based DGA (banjori, matsnu, suppobox...).

Hyperparameters were tuned slightly beyond the first baseline (more trees /
estimators, some regularization for XGBoost) to push detection rate higher.
Training RandomForest with n_estimators=400 on ~580K rows with 15 features
can take several minutes depending on your machine - this is expected.
"""

import sys
import time
import pandas as pd
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import NgramScorer, WordSegmenter, extract_features_batch, FEATURE_NAMES

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"


def build_natural_corpus(train_df):
    """'Natural language' corpus = English dictionary + legit domains in train."""
    words_path = RAW_DIR / "english_words.txt"
    with open(words_path, encoding="utf-8") as f:
        english_words = [w.strip() for w in f if w.strip()]
    legit_domains = train_df[train_df["label"] == 0]["domain"].dropna().astype(str).tolist()
    return english_words[:150000] + legit_domains


def build_dga_corpus(train_df):
    """'DGA' corpus = all DGA domains in the training set (25 families combined)."""
    return train_df[train_df["label"] == 1]["domain"].dropna().astype(str).tolist()


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/5] Loading train set...")
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    train_df["domain"] = train_df["domain"].astype(str)
    print(f"    Train: {len(train_df)}")

    print("[2/5] Fitting natural-language and DGA n-gram scorers...")
    natural_corpus = build_natural_corpus(train_df)
    dga_corpus = build_dga_corpus(train_df)
    print(f"    Natural corpus size: {len(natural_corpus)} | DGA corpus size: {len(dga_corpus)}")

    bigram_natural = NgramScorer(n=2).fit(natural_corpus)
    trigram_natural = NgramScorer(n=3).fit(natural_corpus)
    bigram_dga = NgramScorer(n=2).fit(dga_corpus)
    trigram_dga = NgramScorer(n=3).fit(dga_corpus)

    bigram_natural.save(MODELS_DIR / "bigram_natural_scorer.pkl")
    trigram_natural.save(MODELS_DIR / "trigram_natural_scorer.pkl")
    bigram_dga.save(MODELS_DIR / "bigram_dga_scorer.pkl")
    trigram_dga.save(MODELS_DIR / "trigram_dga_scorer.pkl")

    print("[3/5] Building word segmenter (English dictionary)...")
    word_segmenter = WordSegmenter.from_wordlist_file(
        RAW_DIR / "english_words.txt", min_word_len=4, max_word_len=12
    )
    word_segmenter.save(MODELS_DIR / "word_segmenter.pkl")

    print("[4/5] Extracting features for train set...")
    t0 = time.time()
    train_feats = extract_features_batch(
        train_df["domain"].tolist(), bigram_natural, trigram_natural,
        bigram_dga, trigram_dga, word_segmenter
    )
    X_train = pd.DataFrame(train_feats)[FEATURE_NAMES]
    y_train = train_df["label"]
    print(f"    -> {X_train.shape} in {time.time()-t0:.1f}s")
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)

    print("[5/5] Training models...")

    print("  -> RandomForest (may take several minutes on large data)...")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=25, min_samples_leaf=2,
        n_jobs=-1, random_state=42, class_weight="balanced"
    )
    rf.fit(X_train, y_train)
    print(f"     Done in {time.time()-t0:.1f}s")
    with open(MODELS_DIR / "random_forest.pkl", "wb") as f:
        pickle.dump(rf, f)
    print(f"     RandomForest train accuracy: {rf.score(X_train, y_train):.4f}")

    print("  -> XGBoost...")
    t0 = time.time()
    xgb = XGBClassifier(
        n_estimators=400, max_depth=7, learning_rate=0.08,
        subsample=0.9, colsample_bytree=0.9,
        eval_metric="logloss", n_jobs=-1, random_state=42
    )
    xgb.fit(X_train, y_train)
    print(f"     Done in {time.time()-t0:.1f}s")
    with open(MODELS_DIR / "xgboost.pkl", "wb") as f:
        pickle.dump(xgb, f)
    print(f"     XGBoost train accuracy: {xgb.score(X_train, y_train):.4f}")

    print("\nSaved models and scorers to models/:")
    for p in sorted(MODELS_DIR.glob("*.pkl")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
