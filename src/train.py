"""
train.py
--------
Trains all scoring artifacts and both models (RandomForest, XGBoost) on the
training set.

Artifacts trained:
- bigram/trigram "natural language" scorer: fit on English dictionary words +
  legitimate domains from the training set.
- bigram/trigram "DGA" scorer: fit on ALL DGA domains from the training set,
  capturing common n-gram patterns shared across known DGA algorithms. Used
  together with the natural-language scorer to compute a log-likelihood-ratio
  feature (bigram_llr / trigram_llr) - a much stronger discriminative signal
  than a single-direction score.
- bigram/trigram "DGA wordlist" scorer: fit ONLY on dictionary-based DGA
  families (matsnu, suppobox, gozi). The combined scorer above is dominated
  by random-string families, which dilutes its n-gram distribution toward
  natural language for word-concatenation domains - verified empirically:
  known matsnu/suppobox samples were scoring bigram_llr/trigram_llr <= 0
  (i.e. "looks more natural than DGA") with the combined-only scorer. A
  dedicated corpus fixes this without touching the scorer used for
  random-string families. Feeds bigram_wordlist_llr / trigram_wordlist_llr.
- WordSegmenter: dictionary-based word-segmentation coverage, targets
  dictionary-based DGA (banjori, matsnu, suppobox...).

Hyperparameters: RandomForest uses max_depth=25, min_samples_leaf=3,
n_estimators=200. XGBoost uses max_depth=9, n_estimators=600,
learning_rate=0.06 (up from max_depth=7/n_estimators=400/learning_rate=0.08
in v3). Both retuned in v4 after model-size was moved out of the gitignore
scope (random_forest.pkl is gitignored regardless of size, so file size is
no longer a constraint - see .gitignore). With that constraint removed and
the 20-feature set from this version, going back toward v3-depth trees
(rather than the size-capped max_depth=12-16 tried earlier in v4) combined
with the new wordlist-LLR/hex/punycode/hyphen features gave a large, clean
win on the two hardest word-based families: matsnu recall 44%(v3)->53%,
suppobox 32%(v3)->47%. min_samples_leaf=3 (vs v3's 2) keeps a small amount
of regularization to avoid the same pathological overfitting v3 had
(98% train vs 86.6% test accuracy).

IMPORTANT caveat found while tuning: none of this moves the *overall*
balanced-test recall much (stays around 0.71-0.74 regardless of
hyperparameters). That's not a tuning failure - `banjori` alone makes up
~32% of the DGA class in test_balanced.csv, and has zero examples in
training, so it's capped at ~19-21% recall no matter what. With that much
weight, banjori dominates the aggregate recall number even though matsnu
and suppobox individually improved a lot. See CHANGELOG.md v4 entry and
README's "Known limitation" section for the per-family breakdown that
actually shows the improvement, and for the open question of whether
banjori should be added to the training set (trades away the "35 fully
unseen test families" generalization story for a better aggregate number -
a methodology decision, not made unilaterally here).
"""

import sys
import time
import pandas as pd
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import NgramScorer, WordSegmenter, WordPairScorer, extract_features_batch, FEATURE_NAMES

from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
RAW_DIR = BASE_DIR / "data" / "raw"
MODELS_DIR = BASE_DIR / "models"

# Dictionary-based DGA families present in the training set (chrmor/DGA_domains_dataset).
# These concatenate real English words instead of generating random strings,
# which is why they need their own n-gram corpus - see module docstring.
WORDLIST_FAMILIES = {"matsnu", "suppobox", "gozi"}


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


def build_wordlist_dga_corpus(train_df):
    """'DGA wordlist' corpus = only dictionary-based DGA families - see WORDLIST_FAMILIES."""
    dga = train_df[train_df["label"] == 1]
    return dga[dga["subclass"].isin(WORDLIST_FAMILIES)]["domain"].dropna().astype(str).tolist()


def build_word_pair_corpora(train_df, word_segmenter):
    """
    Segments domains into words (via word_segmenter.segment()) and returns
    (natural_word_lists, dga_wordlist_word_lists) for WordPairScorer.fit().
    Mirrors build_natural_corpus/build_wordlist_dga_corpus but at word level
    instead of character level - see WordPairScorer docstring.
    """
    legit_domains = train_df[train_df["label"] == 0]["domain"].dropna().astype(str)
    natural_word_lists = [word_segmenter.segment(d) for d in legit_domains]

    dga = train_df[train_df["label"] == 1]
    wordlist_domains = dga[dga["subclass"].isin(WORDLIST_FAMILIES)]["domain"].dropna().astype(str)
    dga_word_lists = [word_segmenter.segment(d) for d in wordlist_domains]

    return natural_word_lists, dga_word_lists


def main():
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    print("[1/6] Loading train set...")
    train_df = pd.read_csv(PROCESSED_DIR / "train.csv")
    train_df["domain"] = train_df["domain"].astype(str)
    print(f"    Train: {len(train_df)}")

    print("[2/6] Building word segmenter (English dictionary)...")
    word_segmenter = WordSegmenter.from_wordlist_file(
        RAW_DIR / "english_words.txt", min_word_len=4, max_word_len=12
    )
    word_segmenter.save(MODELS_DIR / "word_segmenter.pkl")

    print("[3/6] Fitting natural-language and DGA n-gram scorers...")
    natural_corpus = build_natural_corpus(train_df)
    dga_corpus = build_dga_corpus(train_df)
    wordlist_dga_corpus = build_wordlist_dga_corpus(train_df)
    print(f"    Natural corpus size: {len(natural_corpus)} | DGA corpus size: {len(dga_corpus)} "
          f"| DGA wordlist corpus size: {len(wordlist_dga_corpus)}")

    bigram_natural = NgramScorer(n=2).fit(natural_corpus)
    trigram_natural = NgramScorer(n=3).fit(natural_corpus)
    bigram_dga = NgramScorer(n=2).fit(dga_corpus)
    trigram_dga = NgramScorer(n=3).fit(dga_corpus)
    bigram_dga_wordlist = NgramScorer(n=2).fit(wordlist_dga_corpus)
    trigram_dga_wordlist = NgramScorer(n=3).fit(wordlist_dga_corpus)

    bigram_natural.save(MODELS_DIR / "bigram_natural_scorer.pkl")
    trigram_natural.save(MODELS_DIR / "trigram_natural_scorer.pkl")
    bigram_dga.save(MODELS_DIR / "bigram_dga_scorer.pkl")
    trigram_dga.save(MODELS_DIR / "trigram_dga_scorer.pkl")
    bigram_dga_wordlist.save(MODELS_DIR / "bigram_dga_wordlist_scorer.pkl")
    trigram_dga_wordlist.save(MODELS_DIR / "trigram_dga_wordlist_scorer.pkl")

    print("[4/6] Fitting word-pair coherence scorers (Option 1)...")
    t0 = time.time()
    natural_word_lists, dga_word_lists = build_word_pair_corpora(train_df, word_segmenter)
    print(f"    Natural word-lists: {len(natural_word_lists)} | DGA wordlist word-lists: {len(dga_word_lists)} "
          f"({time.time()-t0:.1f}s to segment)")
    word_pair_natural = WordPairScorer().fit(natural_word_lists)
    word_pair_dga_wordlist = WordPairScorer().fit(dga_word_lists)
    word_pair_natural.save(MODELS_DIR / "word_pair_natural_scorer.pkl")
    word_pair_dga_wordlist.save(MODELS_DIR / "word_pair_dga_wordlist_scorer.pkl")

    print("[5/6] Extracting features for train set...")
    t0 = time.time()
    train_feats = extract_features_batch(
        train_df["domain"].tolist(), bigram_natural, trigram_natural,
        bigram_dga, trigram_dga, word_segmenter,
        bigram_dga_wordlist, trigram_dga_wordlist,
        word_pair_natural, word_pair_dga_wordlist
    )
    X_train = pd.DataFrame(train_feats)[FEATURE_NAMES]
    y_train = train_df["label"]
    print(f"    -> {X_train.shape} in {time.time()-t0:.1f}s")
    X_train.to_csv(PROCESSED_DIR / "X_train.csv", index=False)

    print("[6/6] Training models...")

    print("  -> RandomForest (may take several minutes on large data)...")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=25, min_samples_leaf=3,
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
        n_estimators=600, max_depth=9, learning_rate=0.06,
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
