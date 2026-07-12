"""
evaluate.py
-----------
Evaluates and COMPARES both models (RandomForest, XGBoost) on the test set
(fully independent source from train). Each run prints metrics and
automatically generates charts:
- Overall metric comparison (accuracy/precision/recall/f1/fpr) between models
- Detection rate comparison per DGA family between models
- Confusion matrix per model
- Sample count distribution per family (dataset-level, model-independent)

The report also separates families that share a name with train vs families
that are completely new, since this is the most trustworthy way to evaluate
detection of DGA that has never been seen before - a plain random split on a
single dataset is very prone to producing misleadingly high scores.
"""

import sys
import pickle
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
from features import NgramScorer, WordSegmenter, WordPairScorer, extract_features_batch, FEATURE_NAMES

BASE_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

COLOR_UNSEEN = "#C44E52"     # family not present in train
COLOR_OVERLAP = "#55A868"    # family present in train
COLOR_RF = "#4C72B0"         # RandomForest color in comparison charts
COLOR_XGB = "#DD8452"        # XGBoost color in comparison charts

MODEL_FILES = {
    "random_forest": "random_forest.pkl",
    "xgboost": "xgboost.pkl",
}
MODEL_COLORS = {"random_forest": COLOR_RF, "xgboost": COLOR_XGB}
MODEL_LABELS = {"random_forest": "RandomForest", "xgboost": "XGBoost"}


def compute_metrics(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1": f1_score(y_true, y_pred),
        "fpr": fp / (fp + tn),
    }, cm


def plot_confusion_matrix(cm, model_key):
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{cm[i, j]:,}", ha="center", va="center",
                     color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=13)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["legit", "dga"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["legit", "dga"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix - {MODEL_LABELS[model_key]} (balanced test set)")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / f"chart_confusion_matrix_{model_key}.png", dpi=150)
    plt.close()


def plot_metrics_comparison(metrics_by_model: dict):
    """Overall metric comparison between RandomForest and XGBoost."""
    metric_names = ["accuracy", "precision", "recall", "f1", "fpr"]
    model_keys = list(metrics_by_model.keys())
    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(9, 5.5))
    for i, model_key in enumerate(model_keys):
        values = [metrics_by_model[model_key][m] * 100 for m in metric_names]
        offset = (i - (len(model_keys) - 1) / 2) * width
        bars = ax.bar(x + offset, values, width, label=MODEL_LABELS[model_key],
                       color=MODEL_COLORS[model_key])
        for bar, v in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 1, f"{v:.1f}",
                    ha="center", fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in metric_names])
    ax.set_ylabel("%")
    ax.set_ylim(0, 110)
    ax.set_title("Overall Metrics: RandomForest vs XGBoost\n(balanced test set)",
                 fontsize=12, fontweight="bold")
    ax.legend()
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "chart_model_comparison_overall.png", dpi=150)
    plt.close()


def plot_family_comparison(breakdown_by_model: dict):
    """Detection rate comparison per family between RandomForest and XGBoost."""
    model_keys = list(breakdown_by_model.keys())
    base = breakdown_by_model[model_keys[0]][["family", "unseen_family"]].copy()
    for model_key, breakdown in breakdown_by_model.items():
        base = base.merge(
            breakdown[["family", "detection_rate"]].rename(columns={"detection_rate": model_key}),
            on="family", how="left"
        )
    # Sort by the average detection rate across both models, ascending
    base["avg"] = base[model_keys].mean(axis=1)
    base = base.sort_values("avg")

    n = len(base)
    fig, ax = plt.subplots(figsize=(10, max(10, n * 0.28)))
    y = np.arange(n)
    height = 0.38
    for i, model_key in enumerate(model_keys):
        offset = (i - (len(model_keys) - 1) / 2) * height
        ax.barh(y + offset, base[model_key] * 100, height,
                label=MODEL_LABELS[model_key], color=MODEL_COLORS[model_key])

    ax.set_yticks(y)
    family_labels = [f"{'[NEW] ' if u else ''}{fam}" for fam, u in zip(base["family"], base["unseen_family"])]
    ax.set_yticklabels(family_labels, fontsize=8)
    ax.set_xlabel("Detection Rate (%)")
    ax.set_title("Detection Rate per DGA Family: RandomForest vs XGBoost\n"
                 "([NEW] = family completely absent from train)",
                 fontsize=11, fontweight="bold")
    ax.axvline(x=50, color="black", linestyle="--", linewidth=0.7, alpha=0.4)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "chart_model_comparison_by_family.png", dpi=150)
    plt.close()


def plot_family_distribution(test_full: pd.DataFrame):
    """Top 15 largest families in the test set - shows which ones drive overall accuracy."""
    dga_rows = test_full[test_full["label"] == 1]
    top15 = dga_rows["subclass"].value_counts().head(15)
    fig, ax = plt.subplots(figsize=(9, 5))
    bar_colors = [COLOR_UNSEEN if test_full[test_full["subclass"] == f]["is_unseen_family"].iloc[0] else COLOR_OVERLAP
                  for f in top15.index]
    ax.bar(top15.index, top15.values, color=bar_colors)
    ax.set_yscale("log")
    ax.set_ylabel("Sample count (log scale)")
    ax.set_title("Top 15 Largest DGA Families in Test Set\n(red = new family, green = present in train)",
                 fontsize=11, fontweight="bold")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(REPORTS_DIR / "chart_family_distribution.png", dpi=150)
    plt.close()


def evaluate_one_model(model, bigram_natural, trigram_natural, bigram_dga, trigram_dga,
                        word_segmenter, test_balanced, test_full,
                        bigram_dga_wordlist=None, trigram_dga_wordlist=None,
                        word_pair_natural=None, word_pair_dga_wordlist=None):
    """Returns (metrics, cm, breakdown_df, legit_fpr) for one model."""
    feats = extract_features_batch(
        test_balanced["domain"].tolist(), bigram_natural, trigram_natural,
        bigram_dga, trigram_dga, word_segmenter,
        bigram_dga_wordlist, trigram_dga_wordlist,
        word_pair_natural, word_pair_dga_wordlist
    )
    X_test = pd.DataFrame(feats)[FEATURE_NAMES]
    y_test = test_balanced["label"]
    y_pred = model.predict(X_test)
    metrics, cm = compute_metrics(y_test, y_pred)

    feats_full = extract_features_batch(
        test_full["domain"].tolist(), bigram_natural, trigram_natural,
        bigram_dga, trigram_dga, word_segmenter,
        bigram_dga_wordlist, trigram_dga_wordlist,
        word_pair_natural, word_pair_dga_wordlist
    )
    X_full = pd.DataFrame(feats_full)[FEATURE_NAMES]
    pred_full = model.predict(X_full)
    test_full = test_full.copy()
    test_full["pred"] = pred_full

    dga_rows = test_full[test_full["label"] == 1]
    rows = []
    for family, group in dga_rows.groupby("subclass"):
        rows.append({
            "family": family,
            "n": len(group),
            "unseen_family": bool(group["is_unseen_family"].iloc[0]),
            "detection_rate": round((group["pred"] == 1).mean(), 4),
        })
    breakdown = pd.DataFrame(rows)

    legit_rows = test_full[test_full["label"] == 0]
    legit_fpr = legit_rows["pred"].eq(1).mean()

    return metrics, cm, breakdown, legit_fpr


def main():
    REPORTS_DIR.mkdir(exist_ok=True)

    print("Loading scorers...")
    bigram_natural = NgramScorer.load(MODELS_DIR / "bigram_natural_scorer.pkl")
    trigram_natural = NgramScorer.load(MODELS_DIR / "trigram_natural_scorer.pkl")
    bigram_dga = NgramScorer.load(MODELS_DIR / "bigram_dga_scorer.pkl")
    trigram_dga = NgramScorer.load(MODELS_DIR / "trigram_dga_scorer.pkl")
    word_segmenter = WordSegmenter.load(MODELS_DIR / "word_segmenter.pkl")

    wordlist_path = MODELS_DIR / "bigram_dga_wordlist_scorer.pkl"
    if wordlist_path.exists():
        bigram_dga_wordlist = NgramScorer.load(MODELS_DIR / "bigram_dga_wordlist_scorer.pkl")
        trigram_dga_wordlist = NgramScorer.load(MODELS_DIR / "trigram_dga_wordlist_scorer.pkl")
    else:
        # Backward compatibility with v3 model artifacts (no wordlist scorer yet)
        bigram_dga_wordlist, trigram_dga_wordlist = None, None

    word_pair_path = MODELS_DIR / "word_pair_natural_scorer.pkl"
    if word_pair_path.exists():
        word_pair_natural = WordPairScorer.load(MODELS_DIR / "word_pair_natural_scorer.pkl")
        word_pair_dga_wordlist = WordPairScorer.load(MODELS_DIR / "word_pair_dga_wordlist_scorer.pkl")
    else:
        # Backward compatibility with pre-"Option 1" model artifacts
        word_pair_natural, word_pair_dga_wordlist = None, None

    print("Loading balanced test set (overall) and full test set (breakdown)...")
    test_balanced = pd.read_csv(PROCESSED_DIR / "test_balanced.csv")
    test_balanced = test_balanced.dropna(subset=["domain"]).reset_index(drop=True)
    test_balanced["domain"] = test_balanced["domain"].astype(str)

    test_full = pd.read_csv(PROCESSED_DIR / "test_full.csv")
    test_full = test_full.dropna(subset=["domain"]).reset_index(drop=True)
    test_full["domain"] = test_full["domain"].astype(str)

    metrics_by_model, breakdown_by_model, fpr_by_model = {}, {}, {}

    for model_key, filename in MODEL_FILES.items():
        model_path = MODELS_DIR / filename
        if not model_path.exists():
            print(f"\n[SKIPPED] {model_path} not found - run src/train.py first.")
            continue

        print(f"\n=== Evaluating {MODEL_LABELS[model_key]} ===")
        with open(model_path, "rb") as f:
            model = pickle.load(f)

        metrics, cm, breakdown, legit_fpr = evaluate_one_model(
            model, bigram_natural, trigram_natural, bigram_dga, trigram_dga,
            word_segmenter, test_balanced, test_full,
            bigram_dga_wordlist, trigram_dga_wordlist,
            word_pair_natural, word_pair_dga_wordlist
        )
        for k, v in metrics.items():
            print(f"  {k:10s}: {v:.4f}")
        print(f"  False positive rate (full test set): {legit_fpr:.4f}")

        print(f"  -> Plotting chart_confusion_matrix_{model_key}.png ...")
        plot_confusion_matrix(cm, model_key)

        metrics_by_model[model_key] = metrics
        breakdown_by_model[model_key] = breakdown
        fpr_by_model[model_key] = legit_fpr

    if len(metrics_by_model) < 2:
        print("\nOnly one model available - skipping comparison charts. "
              "Run src/train.py to obtain both RandomForest and XGBoost.")
    else:
        print("\n=== Plotting model comparison charts ===")
        print("  -> chart_model_comparison_overall.png ...")
        plot_metrics_comparison(metrics_by_model)
        print("  -> chart_model_comparison_by_family.png ...")
        plot_family_comparison(breakdown_by_model)

    print("  -> Plotting chart_family_distribution.png ...")
    plot_family_distribution(test_full)

    # Print average detection rate per family group, for each model
    for model_key, breakdown in breakdown_by_model.items():
        dga_rows_unseen = breakdown[breakdown["unseen_family"]]
        dga_rows_overlap = breakdown[~breakdown["unseen_family"]]
        overlap_detect = (dga_rows_overlap["detection_rate"] * dga_rows_overlap["n"]).sum() / dga_rows_overlap["n"].sum()
        unseen_detect = (dga_rows_unseen["detection_rate"] * dga_rows_unseen["n"]).sum() / dga_rows_unseen["n"].sum()
        print(f"\n[{MODEL_LABELS[model_key]}] Families seen in train: {overlap_detect:.4f} "
              f"| Completely new families: {unseen_detect:.4f}")

    # --- Save report ---
    with open(REPORTS_DIR / "evaluation_report.md", "w") as f:
        f.write("# DGA Detection Evaluation Report: RandomForest vs XGBoost\n\n")
        f.write("## Overall metrics (balanced test set)\n\n")
        f.write("| Metric | " + " | ".join(MODEL_LABELS[k] for k in metrics_by_model) + " |\n")
        f.write("|---|" + "---|" * len(metrics_by_model) + "\n")
        for m in ["accuracy", "precision", "recall", "f1", "fpr"]:
            row = " | ".join(f"{metrics_by_model[k][m]:.4f}" for k in metrics_by_model)
            f.write(f"| {m} | {row} |\n")
        if len(metrics_by_model) >= 2:
            f.write("\n![Overall metrics comparison](chart_model_comparison_overall.png)\n")
        for model_key in metrics_by_model:
            f.write(f"\n![Confusion Matrix {MODEL_LABELS[model_key]}](chart_confusion_matrix_{model_key}.png)\n")
        f.write("\n![Family distribution](chart_family_distribution.png)\n\n")
        if len(breakdown_by_model) >= 2:
            f.write("## Detection rate comparison per family\n\n")
            f.write("![Per-family comparison](chart_model_comparison_by_family.png)\n\n")

    print(f"\nSaved report and charts to {REPORTS_DIR}")
    for p in sorted(REPORTS_DIR.glob("chart_*.png")):
        print(f"  - {p.name}")


if __name__ == "__main__":
    main()
