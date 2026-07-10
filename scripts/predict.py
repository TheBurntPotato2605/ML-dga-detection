"""
predict.py
----------
CLI demo simulating a threat-intel tool: takes one or more domains, returns
the probability of being DGA-generated along with a short human-readable
explanation based on the most salient features.

Usage:
    python3 scripts/predict.py google.com
    python3 scripts/predict.py kq3v9zxpqm7f1a.com xk29fj182hd.net
    python3 scripts/predict.py --model random_forest facebook.com
"""

import sys
import argparse
import pickle
import pandas as pd
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from features import NgramScorer, WordSegmenter, extract_features, FEATURE_NAMES

BASE_DIR = Path(__file__).resolve().parent.parent
MODELS_DIR = BASE_DIR / "models"


def strip_tld(domain: str) -> str:
    """Extracts the main domain part, dropping the TLD (e.g. 'sub.google.com' -> 'google')."""
    domain = domain.strip().lower()
    parts = domain.split(".")
    if len(parts) >= 2:
        return parts[-2]
    return parts[0]


def load_artifacts(model_name: str):
    with open(MODELS_DIR / f"{model_name}.pkl", "rb") as f:
        model = pickle.load(f)
    bigram_natural = NgramScorer.load(MODELS_DIR / "bigram_natural_scorer.pkl")
    trigram_natural = NgramScorer.load(MODELS_DIR / "trigram_natural_scorer.pkl")
    bigram_dga = NgramScorer.load(MODELS_DIR / "bigram_dga_scorer.pkl")
    trigram_dga = NgramScorer.load(MODELS_DIR / "trigram_dga_scorer.pkl")
    word_segmenter = WordSegmenter.load(MODELS_DIR / "word_segmenter.pkl")
    return model, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter


def explain(feat: dict, proba_dga: float) -> list:
    """Generates a few short explanations based on salient feature thresholds."""
    reasons = []
    if feat["entropy"] > 3.5:
        reasons.append(f"unusually high entropy ({feat['entropy']:.2f} bits)")
    if feat["bigram_llr"] > 1.0:
        reasons.append(f"bigram pattern matches known DGA style much more than natural language "
                        f"(log-likelihood-ratio {feat['bigram_llr']:.2f})")
    elif feat["bigram_natural_score"] < -8:
        reasons.append(f"very low natural-language bigram score ({feat['bigram_natural_score']:.2f}) "
                        f"- doesn't resemble English words")
    if feat["consecutive_consonant_max"] >= 4:
        reasons.append(f"contains a run of {feat['consecutive_consonant_max']} consecutive consonants")
    if feat["digit_ratio"] > 0.2:
        reasons.append(f"high digit ratio ({feat['digit_ratio']*100:.0f}%)")
    if feat["vowel_consonant_ratio"] < 0.2:
        reasons.append("very few vowels relative to consonants")
    if feat["word_covered_ratio"] > 0.6 and feat["word_count"] >= 2:
        if proba_dga >= 0.5:
            reasons.append(f"built from {feat['word_count']} recognizable English words "
                            f"({feat['word_covered_ratio']*100:.0f}% coverage) yet still flagged as DGA - "
                            f"likely a dictionary-based DGA family (e.g. banjori, matsnu, suppobox)")
        else:
            reasons.append(f"built from {feat['word_count']} recognizable English words "
                            f"({feat['word_covered_ratio']*100:.0f}% coverage), consistent with a legitimate domain")
    if not reasons:
        reasons.append("all features fall within the normal range for legitimate domains")
    return reasons


def predict_domain(domain: str, model, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter):
    name_part = strip_tld(domain)
    feat = extract_features(name_part, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter)
    X = pd.DataFrame([feat])[FEATURE_NAMES]
    proba_dga = model.predict_proba(X)[0][1]
    label = "DGA" if proba_dga >= 0.5 else "LEGIT"
    return {
        "domain": domain,
        "name_part_analyzed": name_part,
        "prediction": label,
        "proba_dga": round(float(proba_dga), 4),
        "features": feat,
        "reasons": explain(feat, proba_dga),
    }


def main():
    parser = argparse.ArgumentParser(description="Predict whether a domain is DGA-generated")
    parser.add_argument("domains", nargs="+", help="One or more domains to check")
    parser.add_argument("--model", default="xgboost", choices=["xgboost", "random_forest"],
                         help="Model to use (default: xgboost)")
    args = parser.parse_args()

    model, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter = load_artifacts(args.model)

    for domain in args.domains:
        result = predict_domain(domain, model, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter)
        print(f"\nDomain          : {result['domain']}")
        print(f"Analyzed part   : '{result['name_part_analyzed']}'")
        print(f"Prediction      : {result['prediction']}  (DGA probability = {result['proba_dga']:.2%})")
        print("Reasons:")
        for r in result["reasons"]:
            print(f"  - {r}")


if __name__ == "__main__":
    main()
