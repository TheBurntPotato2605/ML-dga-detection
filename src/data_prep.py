"""
data_prep.py
------------
Prepares data from two fully independent sources:
- TRAIN: the entire chrmor/DGA_domains_dataset (25 DGA families + Alexa legit)
- TEST : the entire hmaccelerate/DGA_Detection dataset (58 DGA families + Normal legit)

Train and test come from two different datasets so that model evaluation
reflects true generalization ability, instead of a random split on a single
dataset (which is prone to overfitting on dataset-specific quirks and
producing misleadingly high scores).

These two datasets share a common lineage (Netlab 360 / Bambenek), so 24 of
the 25 TRAIN families share a name with families in TEST - this overlap is
not perfectly "clean" (specific domains could coincide). However, TEST
includes 34 families that are COMPLETELY ABSENT from TRAIN (e.g. banjori,
gameover, locky, qakbot...) - this is the most trustworthy portion for
evaluating generalization.
"""

import re
import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = BASE_DIR / "data" / "raw"
PROCESSED_DIR = BASE_DIR / "data" / "processed"


def clean_token(token: str) -> str:
    token = str(token).lower().strip()
    return re.sub(r"[^a-z0-9\-]", "", token)


def strip_tld(domain: str) -> str:
    domain = str(domain).strip().lower()
    parts = domain.split(".")
    return parts[-2] if len(parts) >= 2 else parts[0]


def load_train_raw():
    """Source 1: chrmor - used as TRAIN."""
    df = pd.read_csv(RAW_DIR / "dga_domains_train.csv", names=["class", "subclass", "full_domain"])
    df["domain"] = df["full_domain"].apply(strip_tld).apply(clean_token)
    df["subclass"] = df["subclass"].str.lower()
    df["subclass"] = df["subclass"].replace({"alexa": "legit"})
    df["label"] = (df["class"] == "dga").astype(int)
    return df[["domain", "class", "subclass", "label"]]


def load_test_raw():
    """Source 2: hmaccelerate - used as TEST (fully independent of train)."""
    df = pd.read_csv(RAW_DIR / "dga_domains_test.csv")
    df["domain"] = df["Domain"].apply(strip_tld).apply(clean_token)
    df["subclass"] = df["DGA_family"].str.lower()
    df["subclass"] = df["subclass"].replace({"none": "legit"})
    df["class"] = df["Type"].map({"DGA": "dga", "Normal": "legit"})
    df["label"] = (df["class"] == "dga").astype(int)
    return df[["domain", "class", "subclass", "label"]]


def dedup_clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df[df["domain"].str.len() >= 2].copy()
    df = df.drop_duplicates(subset=["domain", "class"]).reset_index(drop=True)
    return df


def balance(df: pd.DataFrame, random_state: int = 42) -> pd.DataFrame:
    n_dga = (df["label"] == 1).sum()
    n_legit = (df["label"] == 0).sum()
    n = min(n_dga, n_legit)
    legit = df[df["label"] == 0].sample(n=n, random_state=random_state)
    dga = df[df["label"] == 1].sample(n=n, random_state=random_state) if n_dga > n else df[df["label"] == 1]
    return pd.concat([legit, dga]).sample(frac=1, random_state=random_state).reset_index(drop=True)


def main():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("=== TRAIN: chrmor dataset (25 families) ===")
    train_df = dedup_clean(load_train_raw())
    print(f"After cleaning: {len(train_df)}")
    print(train_df["class"].value_counts().to_string())
    train_balanced = balance(train_df)
    print(f"After balancing: {len(train_balanced)}")
    train_balanced.to_csv(PROCESSED_DIR / "train.csv", index=False)

    print("\n=== TEST: hmaccelerate dataset (58 families) ===")
    test_df = dedup_clean(load_test_raw())
    print(f"After cleaning: {len(test_df)}")
    print(test_df["class"].value_counts().to_string())
    print(f"Number of DGA families: {test_df[test_df['label']==1]['subclass'].nunique()}")

    # Flag families that are COMPLETELY new (not present in train) for
    # separate analysis later
    train_families = set(train_df[train_df["label"] == 1]["subclass"].unique())
    test_df["is_unseen_family"] = (test_df["label"] == 1) & (~test_df["subclass"].isin(train_families))
    n_unseen_family = test_df["subclass"][test_df["is_unseen_family"]].nunique()
    print(f"Number of COMPLETELY NEW families (not in train): {n_unseen_family}")

    test_df.to_csv(PROCESSED_DIR / "test_full.csv", index=False)

    # Balanced test set (for a clean apples-to-apples comparison of overall metrics)
    test_balanced = balance(test_df.drop(columns=["is_unseen_family"]))
    test_balanced.to_csv(PROCESSED_DIR / "test_balanced.csv", index=False)
    print(f"\nBalanced test set (used for overall metrics): {len(test_balanced)}")

    print(f"\nSaved to {PROCESSED_DIR}: train.csv, test_full.csv, test_balanced.csv")


if __name__ == "__main__":
    main()
