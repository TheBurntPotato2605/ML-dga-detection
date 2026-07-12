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
from features import NgramScorer, WordSegmenter, WordPairScorer, extract_features, FEATURE_NAMES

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

    wordlist_path = MODELS_DIR / "bigram_dga_wordlist_scorer.pkl"
    if wordlist_path.exists():
        bigram_dga_wordlist = NgramScorer.load(MODELS_DIR / "bigram_dga_wordlist_scorer.pkl")
        trigram_dga_wordlist = NgramScorer.load(MODELS_DIR / "trigram_dga_wordlist_scorer.pkl")
    else:
        bigram_dga_wordlist, trigram_dga_wordlist = None, None

    word_pair_path = MODELS_DIR / "word_pair_natural_scorer.pkl"
    if word_pair_path.exists():
        word_pair_natural = WordPairScorer.load(MODELS_DIR / "word_pair_natural_scorer.pkl")
        word_pair_dga_wordlist = WordPairScorer.load(MODELS_DIR / "word_pair_dga_wordlist_scorer.pkl")
    else:
        word_pair_natural, word_pair_dga_wordlist = None, None

    return (model, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter,
            bigram_dga_wordlist, trigram_dga_wordlist, word_pair_natural, word_pair_dga_wordlist)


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
    if "trigram_wordlist_llr" in feat and feat["trigram_wordlist_llr"] > 0.3:
        reasons.append(f"word-pairing pattern matches known dictionary-based DGA families "
                        f"much more than natural language (wordlist log-likelihood-ratio "
                        f"{feat['trigram_wordlist_llr']:.2f})")
    if feat.get("is_punycode", 0) >= 1.0:
        reasons.append("punycode/IDN-encoded domain (xn-- prefix) - character statistics differ from "
                        "both English and typical DGA output, treat this prediction with extra caution")
    if feat.get("hex_ratio", 0) > 0.85 and feat["length"] <= 16:
        reasons.append(f"short, almost entirely hexadecimal string ({feat['hex_ratio']*100:.0f}% hex "
                        f"characters) - resembles both hash-based DGA and legitimate CDN/API subdomains, "
                        f"a known hard case for lexical features alone")
    if feat.get("hyphen_ratio", 0) > 0 and feat["word_covered_ratio"] > 0.4:
        reasons.append("contains hyphen(s) alongside recognizable words - a pattern typical of "
                        "human-registered multi-word domains, rarely seen in DGA output")
    if feat.get("has_repeated_word", 0) >= 1.0:
        reasons.append("contains the exact same word twice in a row - unusual for a human-chosen "
                        "domain, a pattern sometimes used by dictionary-based DGA")
    if feat.get("word_pair_llr", 0) > 0.5:
        reasons.append(f"the specific words in this domain don't plausibly belong next to each other "
                        f"the way they typically do in real domains (word-pair log-likelihood-ratio "
                        f"{feat['word_pair_llr']:.2f})")
    if not reasons:
        reasons.append("all features fall within the normal range for legitimate domains")
    return reasons


def predict_domain(domain: str, model, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter,
                    bigram_dga_wordlist=None, trigram_dga_wordlist=None,
                    word_pair_natural=None, word_pair_dga_wordlist=None):
    name_part = strip_tld(domain)
    feat = extract_features(name_part, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter,
                             bigram_dga_wordlist, trigram_dga_wordlist,
                             word_pair_natural, word_pair_dga_wordlist)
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

    (model, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter,
     bigram_dga_wordlist, trigram_dga_wordlist,
     word_pair_natural, word_pair_dga_wordlist) = load_artifacts(args.model)

    for domain in args.domains:
        result = predict_domain(domain, model, bigram_natural, trigram_natural, bigram_dga, trigram_dga,
                                 word_segmenter, bigram_dga_wordlist, trigram_dga_wordlist,
                                 word_pair_natural, word_pair_dga_wordlist)
        print(f"\nDomain          : {result['domain']}")
        print(f"Analyzed part   : '{result['name_part_analyzed']}'")
        print(f"Prediction      : {result['prediction']}  (DGA probability = {result['proba_dga']:.2%})")
        print("Reasons:")
        for r in result["reasons"]:
            print(f"  - {r}")


if __name__ == "__main__":
    main()
