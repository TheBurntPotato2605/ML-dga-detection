"""
features.py
------------
Extracts lexical/statistical features from a domain name string (TLD
excluded) to distinguish legitimate (human-registered) domains from DGA
(malware-generated) domains.

Feature groups:
1. String length
2. Shannon entropy
3. Vowel-to-consonant ratio
4. Digit ratio
5. Consecutive-character runs (consonants, digits)
6. Two-directional n-gram score:
   - "Natural": how much the string resembles English words + legitimate
     domains
   - "DGA": how much the string resembles known DGA-generated domains
   The difference between these two scores (log-likelihood-ratio) is a much
   stronger discriminative signal than using either direction alone.
7. Word segmentation: the fraction of the domain that can be covered by
   valid English dictionary words, plus the number of words found. This
   targets dictionary-based DGA families (banjori, matsnu, suppobox...)
   that concatenate real words specifically to evade entropy/n-gram-based
   detection.
"""

import math
import re
import pickle
from collections import Counter

VOWELS = set("aeiou")


def shannon_entropy(s: str) -> float:
    """Shannon entropy (bits) of the character string."""
    if not s:
        return 0.0
    freq = Counter(s)
    length = len(s)
    return -sum((c / length) * math.log2(c / length) for c in freq.values())


def vowel_consonant_ratio(s: str) -> float:
    """Vowel count / consonant count. Avoids division by zero."""
    letters = [c for c in s if c.isalpha()]
    if not letters:
        return 0.0
    vowels = sum(1 for c in letters if c in VOWELS)
    consonants = len(letters) - vowels
    return vowels / consonants if consonants > 0 else vowels


def digit_ratio(s: str) -> float:
    """Fraction of characters that are digits."""
    if not s:
        return 0.0
    digits = sum(1 for c in s if c.isdigit())
    return digits / len(s)


def unique_char_ratio(s: str) -> float:
    """Unique characters / total length (DGA domains tend to be more varied)."""
    if not s:
        return 0.0
    return len(set(s)) / len(s)


def consecutive_consonant_max(s: str) -> int:
    """Length of the longest run of consecutive consonants."""
    letters = re.sub(r"[^a-z]", "", s.lower())
    max_run, cur_run = 0, 0
    for c in letters:
        if c not in VOWELS:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0
    return max_run


def consecutive_digit_max(s: str) -> int:
    """Length of the longest run of consecutive digits."""
    max_run, cur_run = 0, 0
    for c in s:
        if c.isdigit():
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            cur_run = 0
    return max_run


class NgramScorer:
    """
    Learns bigram/trigram frequencies from an arbitrary corpus, then scores a
    new string as the mean log-probability (Laplace-smoothed) of its n-grams
    under that corpus - a simplified n-gram language model perplexity. A
    higher score means the string resembles the training corpus more.

    Used twice with two different corpora (natural language vs known DGA
    domains) to build a discriminative feature - see extract_features().
    """

    def __init__(self, n: int = 2):
        self.n = n
        self.ngram_counts = Counter()
        self.total = 0
        self.fitted = False

    def fit(self, corpus_strings):
        for s in corpus_strings:
            s = s.lower()
            for i in range(len(s) - self.n + 1):
                self.ngram_counts[s[i:i + self.n]] += 1
        self.total = sum(self.ngram_counts.values())
        self.fitted = True
        return self

    def score(self, s: str) -> float:
        """Mean log-probability (Laplace smoothing) of s's n-grams."""
        if not self.fitted:
            raise RuntimeError("NgramScorer not fitted yet - call fit() first.")
        s = s.lower()
        if len(s) < self.n:
            return 0.0
        vocab_size = len(self.ngram_counts) + 1
        scores = []
        for i in range(len(s) - self.n + 1):
            gram = s[i:i + self.n]
            count = self.ngram_counts.get(gram, 0)
            prob = (count + 1) / (self.total + vocab_size)  # Laplace smoothing
            scores.append(math.log(prob))
        return sum(scores) / len(scores)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"n": self.n, "ngram_counts": self.ngram_counts,
                         "total": self.total, "fitted": self.fitted}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls(n=data["n"])
        obj.ngram_counts = data["ngram_counts"]
        obj.total = data["total"]
        obj.fitted = data["fitted"]
        return obj


class WordSegmenter:
    """
    Measures whether a domain is "built from real English words" - targeting
    the blind spot of entropy/n-gram features: dictionary-based DGA (banjori,
    Suppobox, Matsnu, Conficker...) concatenates real words (e.g.
    'applepiegarden'), which keeps entropy low and n-gram score high, making
    it look legitimate even though it's DGA-generated.

    Uses dynamic programming (the classic word-segmentation / word-break
    problem) to find the maximal-coverage segmentation of the domain into
    dictionary words, returning the fraction of characters covered and the
    number of words found.
    """

    def __init__(self, wordset: set, min_word_len: int = 4, max_word_len: int = 12):
        self.wordset = wordset
        self.min_word_len = min_word_len
        self.max_word_len = max_word_len

    @classmethod
    def from_wordlist_file(cls, path, min_word_len: int = 4, max_word_len: int = 12):
        with open(path, encoding="utf-8") as f:
            words = {w.strip().lower() for w in f if len(w.strip()) >= min_word_len}
        return cls(words, min_word_len, max_word_len)

    def covered_ratio(self, s: str) -> float:
        """Fraction of s covered by >=1 valid English word (DP word-break)."""
        s = s.lower()
        n = len(s)
        if n == 0:
            return 0.0
        dp = [0] * (n + 1)  # dp[i] = max chars covered within s[:i]
        for i in range(1, n + 1):
            dp[i] = dp[i - 1]  # default: character s[i-1] is not covered
            start = max(0, i - self.max_word_len)
            for j in range(start, i - self.min_word_len + 1):
                if s[j:i] in self.wordset:
                    covered = dp[j] + (i - j)
                    if covered > dp[i]:
                        dp[i] = covered
        return dp[n] / n

    def word_count(self, s: str) -> int:
        """Number of valid, non-overlapping English words found via greedy segmentation."""
        s = s.lower()
        n = len(s)
        i, count = 0, 0
        while i < n:
            matched = False
            for length in range(min(self.max_word_len, n - i), self.min_word_len - 1, -1):
                if s[i:i + length] in self.wordset:
                    count += 1
                    i += length
                    matched = True
                    break
            if not matched:
                i += 1
        return count

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"wordset": self.wordset, "min_word_len": self.min_word_len,
                         "max_word_len": self.max_word_len}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        return cls(data["wordset"], data["min_word_len"], data["max_word_len"])


FEATURE_NAMES = [
    "length",
    "entropy",
    "vowel_consonant_ratio",
    "digit_ratio",
    "unique_char_ratio",
    "consecutive_consonant_max",
    "consecutive_digit_max",
    "bigram_natural_score",
    "trigram_natural_score",
    "bigram_dga_score",
    "trigram_dga_score",
    "bigram_llr",
    "trigram_llr",
    "word_covered_ratio",
    "word_count",
]


def extract_features(domain: str,
                      bigram_natural: NgramScorer, trigram_natural: NgramScorer,
                      bigram_dga: NgramScorer, trigram_dga: NgramScorer,
                      word_segmenter: WordSegmenter) -> dict:
    """
    Extracts all features for a single domain (name part only, no TLD).
    Returns a dict {feature_name: value} matching FEATURE_NAMES order.
    """
    d = domain.lower().strip()

    bi_nat = bigram_natural.score(d)
    tri_nat = trigram_natural.score(d)
    bi_dga = bigram_dga.score(d)
    tri_dga = trigram_dga.score(d)

    return {
        "length": len(d),
        "entropy": shannon_entropy(d),
        "vowel_consonant_ratio": vowel_consonant_ratio(d),
        "digit_ratio": digit_ratio(d),
        "unique_char_ratio": unique_char_ratio(d),
        "consecutive_consonant_max": consecutive_consonant_max(d),
        "consecutive_digit_max": consecutive_digit_max(d),
        "bigram_natural_score": bi_nat,
        "trigram_natural_score": tri_nat,
        "bigram_dga_score": bi_dga,
        "trigram_dga_score": tri_dga,
        # log-likelihood-ratio: > 0 means the string looks more like known
        # DGA patterns than natural language
        "bigram_llr": bi_dga - bi_nat,
        "trigram_llr": tri_dga - tri_nat,
        "word_covered_ratio": word_segmenter.covered_ratio(d),
        "word_count": word_segmenter.word_count(d),
    }


def extract_features_batch(domains, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter):
    """Extracts features for a list of domains, returns list[dict]."""
    return [extract_features(d, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter)
            for d in domains]
