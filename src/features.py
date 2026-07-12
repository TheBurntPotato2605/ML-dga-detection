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
8. Wordlist-specific n-gram score: a SECOND DGA n-gram model fitted only on
   dictionary-based DGA families (matsnu, suppobox, gozi). The general DGA
   corpus (feature group 6) is dominated by random-string families, so its
   n-gram distribution ends up very close to natural language for
   word-concatenation domains, making bigram_llr/trigram_llr collapse to
   ~0 (or even flip sign) for exactly the family group they're supposed to
   help catch. A dedicated corpus keeps that signal sharp without touching
   the general-purpose scorer used for random-string families.
9. Encoding/format flags: hex_ratio, is_punycode, hyphen_ratio. Added after
   manual stress-testing turned up concrete failures the features above
   don't cover - a hex-heavy short domain scored confidently "legit" despite
   both LLR features leaning "DGA" (04f645a5.com), and a punycode/IDN domain
   scored confidently "legit" despite unusually low natural-language score
   (xn--... encodings have their own character distribution that doesn't
   match either English or the DGA corpus, so without an explicit flag the
   model has to guess). hyphen_ratio targets the fact that dictionary-based
   DGA concatenates words without separators, while legitimate multi-word
   domains commonly use hyphens.
10. Word-pair coherence ("Option 1" from project notes, backed by published
    research on wordlist-DGA detection - see CHANGELOG.md v4 addendum):
    word_covered_ratio/word_count only tell us a domain is built from real
    words, not whether those specific words plausibly belong next to each
    other. word_pair_llr scores that directly - the word-level analogue of
    bigram_llr/trigram_llr, using WordPairScorer instead of NgramScorer (see
    that class's docstring). has_repeated_word is a cheap, targeted
    companion: DGA domains built from the same real word twice in a row
    (e.g. 'disaalallowdisallow') were being scored confidently legit even
    with word_pair_llr, since a word repeating with itself is a degenerate
    case a general-purpose word-pair frequency corpus doesn't specifically
    single out.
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


HEX_CHARS = set("0123456789abcdef")


def hex_ratio(s: str) -> float:
    """
    Fraction of characters that are valid hexadecimal digits (0-9a-f).
    Targets hash-like domains (e.g. '04f645a5', commonly seen in both
    CDN/API subdomains and some DGA families) that entropy/digit_ratio
    alone don't specifically flag as a distinct pattern from either random
    letters or random digits.
    """
    if not s:
        return 0.0
    return sum(1 for c in s if c in HEX_CHARS) / len(s)


def is_punycode(s: str) -> float:
    """
    1.0 if the domain is IDN/punycode-encoded ('xn--' prefix), else 0.0.
    Punycode strings have very different character statistics from both
    English words and typical DGA output (encoded non-ASCII text), so without
    this flag they get scored against a distribution they don't belong to.
    """
    return 1.0 if s.startswith("xn--") else 0.0


def hyphen_ratio(s: str) -> float:
    """
    Fraction of characters that are hyphens. Legitimate multi-word domains
    often use hyphens as separators (e.g. 'paypal-security'); DGA algorithms
    - including dictionary-based ones that concatenate real words - almost
    never do, since hyphens must be generated deliberately rather than as a
    side effect of string generation.
    """
    if not s:
        return 0.0
    return s.count("-") / len(s)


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


class WordPairScorer:
    """
    Word-level analogue of NgramScorer: instead of character n-grams, learns
    frequencies of *adjacent word pairs* from a corpus of already-segmented
    word lists (see WordSegmenter.segment()), then scores a new word list as
    the mean log-probability (Laplace-smoothed) of its consecutive word
    pairs.

    Why this exists: word_covered_ratio/word_count (and bigram_wordlist_llr/
    trigram_wordlist_llr, which operate on raw characters) can tell that a
    domain is "built from real English words", but not whether those
    specific words plausibly belong *next to each other* - which is exactly
    the difference between a coherent brand-like name (e.g. 'goldenstate')
    and two words concatenated at random by a dictionary-based DGA (e.g.
    'applepiegarden'). Real word pairs cluster around a comparatively small
    set of common combinations; DGA word-pairing has no such constraint, so
    it looks close to uniformly random over the dictionary - the natural
    word-level counterpart to how bigram_llr/trigram_llr already separate
    character-level randomness from natural language. Matches published
    approach for wordlist DGA detection (word-correlation/part-of-speech
    features - see CHANGELOG.md v4 addendum for the specific papers).

    Used twice, same as NgramScorer: once fit on word pairs from legitimate
    domains ("natural"), once on word pairs from dictionary-based DGA
    families in train ("dga wordlist") - see build_word_pair_corpora() in
    train.py.
    """

    def __init__(self):
        self.pair_counts = Counter()
        self.total = 0
        self.fitted = False

    def fit(self, word_lists):
        """word_lists: iterable of word lists, e.g. output of WordSegmenter.segment()."""
        for words in word_lists:
            for i in range(len(words) - 1):
                self.pair_counts[(words[i], words[i + 1])] += 1
        self.total = sum(self.pair_counts.values())
        self.fitted = True
        return self

    def score(self, words: list) -> float:
        """
        Mean log-probability (Laplace smoothing) of the word list's
        consecutive pairs. Returns 0.0 (neutral) if there are fewer than 2
        words - there's no pair to judge.

        NOTE: don't use this alone to build an LLR by subtracting two
        Laplace-smoothed scores the way NgramScorer's char-level scores are
        subtracted - see word_pair_llr() below for why, and use that
        instead when comparing two WordPairScorer corpora.
        """
        if not self.fitted:
            raise RuntimeError("WordPairScorer not fitted yet - call fit() first.")
        if len(words) < 2:
            return 0.0
        vocab_size = len(self.pair_counts) + 1
        scores = []
        for i in range(len(words) - 1):
            pair = (words[i], words[i + 1])
            count = self.pair_counts.get(pair, 0)
            prob = (count + 1) / (self.total + vocab_size)
            scores.append(math.log(prob))
        return sum(scores) / len(scores)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump({"pair_counts": self.pair_counts, "total": self.total}, f)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        obj = cls()
        obj.pair_counts = data["pair_counts"]
        obj.total = data["total"]
        obj.fitted = True
        return obj


def word_pair_llr(words: list, wp_natural: "WordPairScorer", wp_dga_wordlist: "WordPairScorer") -> float:
    """
    Log-likelihood-ratio between the two WordPairScorer corpora, computed
    pair-by-pair rather than by subtracting two independent Laplace-smoothed
    WordPairScorer.score() calls.

    Why: the space of possible word pairs is enormous (any English word x
    any English word) compared to what a few hundred thousand domains can
    cover - empirically, only ~24% of a sample of legitimate domains' word
    pairs were actually observed in the training corpus. Laplace smoothing
    handles that fine for a SINGLE corpus (it's designed for sparse data),
    but subtracting two independently-smoothed scores breaks down: a pair
    unseen in BOTH corpora doesn't cancel out to a neutral 0 - it produces
    whatever constant offset happens to fall out of the two corpora's
    smoothing denominators (measured at +0.68 here), which then gets
    applied to every domain with no information content, biasing every
    domain with any uncommon word pair toward "looks like DGA" regardless
    of whether it actually does. This function sidesteps that by treating
    "unseen in both" as no signal (skipped, not scored as 0.68), and only
    scoring pairs where at least one corpus has actually seen them.
    """
    if len(words) < 2:
        return 0.0
    contributions = []
    nat_vocab = len(wp_natural.pair_counts) + 1
    dga_vocab = len(wp_dga_wordlist.pair_counts) + 1
    for i in range(len(words) - 1):
        pair = (words[i], words[i + 1])
        nat_count = wp_natural.pair_counts.get(pair, 0)
        dga_count = wp_dga_wordlist.pair_counts.get(pair, 0)
        if nat_count == 0 and dga_count == 0:
            continue  # no information for this pair in either corpus - skip
        nat_prob = (nat_count + 1) / (wp_natural.total + nat_vocab)
        dga_prob = (dga_count + 1) / (wp_dga_wordlist.total + dga_vocab)
        contributions.append(math.log(dga_prob) - math.log(nat_prob))
    if not contributions:
        return 0.0
    return sum(contributions) / len(contributions)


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

    def segment(self, s: str) -> list:
        """
        Returns the actual list of words in the maximal-coverage DP
        segmentation (same DP as covered_ratio - unlike word_count's greedy
        pass, this reconstructs the specific words chosen, needed for
        word-pair-level features - see WordPairScorer).
        """
        s = s.lower()
        n = len(s)
        if n == 0:
            return []
        dp = [0] * (n + 1)
        choice = [None] * (n + 1)  # choice[i] = start index j of the word ending at i, if any
        for i in range(1, n + 1):
            dp[i] = dp[i - 1]
            choice[i] = None
            start = max(0, i - self.max_word_len)
            for j in range(start, i - self.min_word_len + 1):
                if s[j:i] in self.wordset:
                    covered = dp[j] + (i - j)
                    if covered > dp[i]:
                        dp[i] = covered
                        choice[i] = j
        words = []
        i = n
        while i > 0:
            j = choice[i]
            if j is None:
                i -= 1  # uncovered character, skip
            else:
                words.append(s[j:i])
                i = j
        words.reverse()
        return words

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
    "bigram_wordlist_llr",
    "trigram_wordlist_llr",
    "hex_ratio",
    "is_punycode",
    "hyphen_ratio",
    "has_repeated_word",
]


def extract_features(domain: str,
                      bigram_natural: NgramScorer, trigram_natural: NgramScorer,
                      bigram_dga: NgramScorer, trigram_dga: NgramScorer,
                      word_segmenter: WordSegmenter,
                      bigram_dga_wordlist: NgramScorer = None,
                      trigram_dga_wordlist: NgramScorer = None,
                      word_pair_natural: "WordPairScorer" = None,
                      word_pair_dga_wordlist: "WordPairScorer" = None) -> dict:
    """
    Extracts all features for a single domain (name part only, no TLD).
    Returns a dict {feature_name: value} matching FEATURE_NAMES order.

    bigram_dga_wordlist / trigram_dga_wordlist are optional for backward
    compatibility with older callers; when omitted, the wordlist-LLR
    features fall back to the general bigram_dga/trigram_dga scorer (i.e.
    behave like v3). word_pair_natural / word_pair_dga_wordlist are accepted
    for backward/forward compatibility but currently unused - word_pair_llr
    was tried and measurably hurt the model (FPR 4.7%->31.4% on a held-out
    sample); see word_pair_llr()'s docstring and CHANGELOG.md v4 addendum
    "Option 1, attempted" before reviving it.
    """
    d = domain.lower().strip()

    bi_nat = bigram_natural.score(d)
    tri_nat = trigram_natural.score(d)
    bi_dga = bigram_dga.score(d)
    tri_dga = trigram_dga.score(d)

    bi_dga_wl = (bigram_dga_wordlist or bigram_dga).score(d)
    tri_dga_wl = (trigram_dga_wordlist or trigram_dga).score(d)

    words = word_segmenter.segment(d)
    # NOTE: word_pair_llr (WordPairScorer-based coherence score) was tried here
    # and REJECTED after measurement - see word_pair_llr()'s docstring and
    # CHANGELOG.md v4 addendum "Option 1, attempted". It's still available as a
    # function for anyone who wants to experiment further, just not wired in by
    # default: including it caused a measured false-positive-rate regression
    # from 4.7% to 31.4% on a held-out sample, for reasons not yet fully
    # root-caused. has_repeated_word (cheap, isolated, and separately verified
    # not to cause this problem) is kept.
    has_repeated_word = 1.0 if any(words[i] == words[i + 1] for i in range(len(words) - 1)) else 0.0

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
        # same idea as bigram_llr/trigram_llr, but scored against a DGA
        # n-gram model fitted ONLY on dictionary-based families - see
        # module docstring, feature group 8.
        "bigram_wordlist_llr": bi_dga_wl - bi_nat,
        "trigram_wordlist_llr": tri_dga_wl - tri_nat,
        "hex_ratio": hex_ratio(d),
        "is_punycode": is_punycode(d),
        "hyphen_ratio": hyphen_ratio(d),
        # "Option 1" - word-pair coherence (see WordPairScorer docstring and
        # CHANGELOG.md v4 addendum): word_covered_ratio/word_count already
        # tell us a domain is built from real words; has_repeated_word is the
        # part of that idea that survived measurement (word_pair_llr did not
        # - see note above).
        "has_repeated_word": has_repeated_word,
    }


def extract_features_batch(domains, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter,
                            bigram_dga_wordlist=None, trigram_dga_wordlist=None,
                            word_pair_natural=None, word_pair_dga_wordlist=None):
    """Extracts features for a list of domains, returns list[dict]."""
    return [extract_features(d, bigram_natural, trigram_natural, bigram_dga, trigram_dga, word_segmenter,
                              bigram_dga_wordlist, trigram_dga_wordlist,
                              word_pair_natural, word_pair_dga_wordlist)
            for d in domains]
