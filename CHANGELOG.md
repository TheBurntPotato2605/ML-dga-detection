# Changelog

All notable changes to this project are documented here, in reverse
chronological order (newest first).

## v4 — Wordlist-specific DGA n-gram scorer, encoding/format features, RandomForest re-tuned for size and hard-family recall

**Goal**: fix two problems found while stress-testing v3 against domains
outside the test set (word+digit domains resembling real brand/phishing
patterns, plus hex-like and punycode domains): (1) dictionary-based DGA
families were being scored as confidently legitimate, and (2) the
RandomForest model file (~1.6GB) was both unshippable (GitHub's 100MB
limit) and overfit (train accuracy ~98% vs test accuracy ~86.6%).

### Root cause of (1) — verified empirically before changing anything

`bigram_llr`/`trigram_llr` are computed against a single DGA n-gram corpus
built from all 25 training families combined. Random-string families
dominate that corpus by volume, so its n-gram distribution ends up close to
natural language for word-concatenation domains — real matsnu/suppobox
samples were scoring `trigram_llr` at or below 0 (i.e. "looks more natural
than DGA"), even though 13K+ examples of each family are present in
training. This wasn't a data-scarcity problem, it was signal dilution:
`trigram_llr` is the single most important feature for both models (24.8%
importance for RandomForest, 43.7% for XGBoost), so when it gives no
signal, the model falls back on `word_covered_ratio`, which pushes toward
"legit" for exactly the families it was meant to help catch.

**Fix**: a second DGA n-gram corpus fitted only on dictionary-based families
(`matsnu`, `suppobox`, `gozi` — see `WORDLIST_FAMILIES` in `src/train.py`),
feeding two new features `bigram_wordlist_llr` / `trigram_wordlist_llr`.
Verified on real held-out matsnu/suppobox samples: `trigram_llr` was
negative (-0.06 to -0.87) with the combined scorer; `trigram_wordlist_llr`
is positive (+0.00 to +0.78) with the dedicated scorer, on the same
domains.

### First attempt at (2) was wrong — corrected before shipping

Initial fix: `max_depth=25/min_samples_leaf=2` → `max_depth=12/
min_samples_leaf=15/n_estimators=300`. This produced a ~65MB model (goal
achieved) but a full training run on the real data showed it was too
aggressive: overall recall dropped from 0.7769 (v3) to 0.7291, and **matsnu
recall dropped from 44% to 12%, banjori from 43% to 22%** — a regression on
exactly the families the wordlist-LLR feature above was meant to help.
Shallower trees can't combine enough conditions (`word_covered_ratio` +
`wordlist_llr` + `digit_ratio`...) to separate these harder cases.

Swept `max_depth`/`min_samples_leaf` on the full training data to find a
better trade-off:

| Config | matsnu recall | suppobox recall | banjori recall | legit FPR | Est. size |
|---|---|---|---|---|---|
| depth=12, leaf=15 (first v4 attempt) | 11.9% | 36.0% | 22.0% | 3.95% | ~66MB |
| depth=14, leaf=10 | 17.7% | 39.0% | 21.9% | 4.11% | ~92MB |
| **depth=16, leaf=8 (adopted)** | **22.4%** | **40.7%** | **21.8%** | 4.15% | ~81MB |
| depth=20, leaf=6 | 29.0% | 42.8% | 20.6% | 4.42% | ~99MB (too close to the limit) |

Adopted `max_depth=16, min_samples_leaf=8, n_estimators=100`. `banjori`
barely moves under any of these — it has zero examples in the training
data, so this is a data ceiling, not something hyperparameter tuning can
fix (see "known limitation" below).

### New features, added after manual stress-testing turned up concrete failures

Testing the model by hand on domains outside the test set found real,
reproducible misses that the feature set above doesn't cover:

- `04f645a5.com` (hex-like, DGA per the source blocklist) scored 0.21%
  DGA probability despite both `bigram_llr` and `trigram_wordlist_llr`
  leaning "DGA" — nothing in the feature set specifically flagged
  "short hex-like string" as its own pattern, distinct from generic
  digit_ratio/entropy.
- A punycode/IDN domain (`xn--...`) scored 0.04% DGA probability despite an
  unusually low natural-language score — punycode strings have their own
  character distribution that doesn't match either English or the DGA
  corpus, so without an explicit flag the model has no way to know it's
  looking at an encoded string rather than an unusually weird one.

Added three cheap features: `hex_ratio`, `is_punycode`, `hyphen_ratio`
(hyphens are common in legitimate multi-word domains and essentially never
appear in DGA output, including dictionary-based DGA). 20 features total,
up from 17. Re-validated with the new `depth=16/leaf=8` config: matsnu
recall improved further to **27.5%** (from 22.4% with the same
hyperparameters but without these features) and the two failing examples
above moved from <1% to 24% and 12% DGA probability respectively — better,
though not yet a full fix (see known limitation below).

### External review considered and only partly adopted

A second opinion (external LLM review) raised several points; each was
checked against the actual code/data rather than accepted at face value:

- **Adopted**: hex_ratio, punycode flag, hyphen ratio (above) — matched a
  concrete, reproducible failure.
- **Tested and rejected**: lowering `WordSegmenter`'s `min_word_len` from 4
  to 3 (to catch short segments like "JSC"). Measured on real data: it
  raises mean word-coverage broadly rather than selectively — legit domains
  +16.8pp, but **emotet (an easy, already-95%+-detected random-string
  family) +22.7pp**, while matsnu/suppobox (already high-coverage even at
  length 4) barely move (+3.9pp / +1.4pp). Net effect would be more noise
  than signal; not adopted.
- **Rejected as a technical misunderstanding**: replacing the n-gram
  scorer's average-log-probability with "Markov perplexity". Perplexity is
  `exp(-avg_log_prob)`, a monotonic transform of the number already
  computed — it doesn't change the ranking a tree-based model splits on, so
  it wouldn't add anything.
- **Rejected as a mischaracterization**: calling the current train/test
  split "leakage". Train and test come from two independent datasets
  specifically to test generalization to unseen families (35 of 58 test
  families never appear in training) — that's the opposite of leakage. The
  suggested Leave-One-Family-Out CV is a legitimate way to get a more
  rigorous per-family variance estimate later, but it's a refinement to an
  already-sound methodology, not a correction to a bug.
- **Out of scope by design, not evaluated further**: switching from
  RandomForest/XGBoost to a character-level CNN/BiLSTM. Likely true that it
  would generalize better to unseen families (consistent with published DGA
  detection research), but it changes the project's stated premise —
  lexical/statistical features, no deep learning — rather than fixing
  something within it. Left as a possible separate project, not a v4 change.

### Size constraint removed — retuned again for pure recall

`models/random_forest.pkl` stays in `.gitignore` regardless of size (it's
regenerated locally via `train.py`, never pushed), so the ~100MB ceiling
that shaped the first two rounds of tuning above wasn't actually a hard
requirement - it was a self-imposed one. Removed it and re-swept:

| Config | matsnu | suppobox | banjori | legit FPR | File size |
|---|---|---|---|---|---|
| depth=16, leaf=8 (size-capped) | 22.4% | 40.7% | 21.8% | 4.15% | ~80MB |
| **depth=25, leaf=3, n_est=200 (adopted)** | **~53%*** | **~47%*** | ~21% | ~4.3% | ~190-250MB (uncapped) |

*matsnu/suppobox measured with XGBoost at these settings; RandomForest at
depth=25/leaf=3/n_estimators=60-90 (sandbox time limit) scored 44-45%/45%,
essentially matching v3's best matsnu number while roughly doubling
suppobox - full n_estimators=200 not run to completion locally, confirm
on your machine.

XGBoost was also retuned for the first time since v3 (previously untouched
across all of v4): `max_depth=7→9, n_estimators=400→600,
learning_rate=0.08→0.06`. Unlike RandomForest, XGBoost was already
competitive on matsnu even before retuning (its boosting objective seems to
naturally weight hard-to-classify minority patterns more than RandomForest's
bagging does) — with the new 20-feature set alone (v3 hyperparameters,
unchanged) it already scored matsnu 45%/suppobox 46%. After retuning:
**matsnu ~53%, suppobox ~47%**, file size ~10MB (irrelevant either way,
XGBoost was never the size problem).

### Important finding: none of this moves the *overall* recall number much

Across every configuration tried in this round, aggregate recall on
`test_balanced.csv` stayed in the 0.71-0.74 range regardless of
hyperparameters - even though matsnu and suppobox individually improved
dramatically. Root cause: **`banjori` alone makes up ~32% of the entire DGA
class in `test_balanced.csv`** (251,263 of 786,338 rows), and it has zero
examples in the training set, so it's capped at ~19-22% recall no matter
how the model is tuned or which features are added - the model has
genuinely never seen anything like it. With that much weight, banjori's
mediocre recall statistically dominates the aggregate number and masks the
real, large improvement on matsnu/suppobox. **The per-family breakdown chart
is the metric that actually reflects whether these changes worked - the
single "recall" number in the summary table does not.**

This also means there's a real, unresolved decision: the only way to move
banjori itself (and therefore the aggregate number) is to add labeled
banjori examples to the training set - which would mean giving up banjori
as one of the "35 fully unseen" generalization-test families. That trade-off
(a better production number vs. a more rigorous "generalizes to completely
novel families" story for the portfolio) is a scope decision, not made here
- see README's "Known limitation" section.

### Changes
- `src/features.py`: added `hex_ratio()`, `is_punycode()`, `hyphen_ratio()`
  and the wordlist-specific LLR pair; `FEATURE_NAMES` now has 20 entries.
- `src/train.py`: builds the wordlist-only DGA corpus (`WORDLIST_FAMILIES`),
  saves the two new scorer artifacts, uses the retuned RandomForest
  (`max_depth=25, min_samples_leaf=3, n_estimators=200`) and XGBoost
  (`max_depth=9, n_estimators=600, learning_rate=0.06`) hyperparameters
  above.
- `evaluate.py` / `scripts/predict.py`: updated to load and use the new
  scorers, with a fallback to v3 behavior if the wordlist scorer files
  aren't present. `predict.py`'s `explain()` now surfaces punycode/hex/
  hyphen signals when they're the reason for a prediction.

**Known limitation carried over**: `banjori` (0 training examples) and the
"repeated real words" pattern (e.g. `disaalallowdisallow` scored 10% DGA
probability, barely moved by the new features) both remain hard. Closing
these needs either a labeled banjori sample in training, or a feature that
scores word-*pair* plausibility rather than just word-coverage (considered
and deferred as "Option 1" in project notes — the current features can tell
a domain is "built from real words" but not whether those words plausibly
belong together, which is exactly what separates a coherent brand name from
two words concatenated at random).

## v4 addendum — literature review (no code changes)

After the hyperparameter/feature work above, checked the published DGA
detection literature against this project's approach and specifically
against the banjori/matsnu/suppobox findings. No code changed as a result
of this pass; documented here and in README's "Related work" section so the
reasoning doesn't need to be redone later.

**Banjori reclassified.** Looked at actual banjori samples directly:
~89.5% of the 439,423 banjori domains in `test_full.csv` share one of only
~29 distinct 10-character suffixes, each appearing ~15,000 times with a
different random prefix (e.g. `rbjfpartbulkyf`, `mofapartbulkyf`,
`dvlxpartbulkyf` all end in `partbulkyf`). Cross-checked against a public
reverse-engineering writeup (bin.re, "The DGA of Banjori") and the standard
DGA taxonomy (arithmetic-based vs. hash-based vs. wordlist-based vs.
replacement-based): banjori is **arithmetic-based** - a multivariate
recurrence relation seeded from a small, fixed set of hardcoded domains,
not a wordlist DGA despite superficially looking word-like and sometimes
being informally grouped with matsnu/suppobox/gozi. It was active
April-November 2013, is fully reverse-engineered, and its seeds are public
(archived in DGArchive). One paper that trains on banjori
("Dictionary-Based DGAs Variants Detection", 2022) reports it as "easily
detected," consistent with it being a small, closed, learnable set rather
than something that resists learning in principle - the low recall in this
project is specifically an artifact of holding it out entirely (by design,
to test generalization to unseen families), not evidence that it's hard to
detect in general.

**Decision, revisited but unchanged**: banjori stays a fully unseen test
family for now. The case for adding it (it's a retired, fully public family,
not a stand-in for a genuinely novel threat, so including it doesn't weaken
the "generalizes to new malware" story much) is reasonably strong, but it's
a deliberate scope choice, not something to flip silently - see README.

**Matsnu/suppobox: current approach is a real, published category, not a
simplified toy.** "A Novel Detection Method for Word-Based DGA" (Yang &
Liu, 2018) and "Detecting Word-Based Algorithmically Generated Domains
Using Semantic Analysis" (2019) both target exactly matsnu/suppobox with
handcrafted features + RandomForest/ensemble classifiers, adding a
**word-correlation / part-of-speech feature** on top of word-detection -
i.e. not just "is this domain built from real words" (what
`word_covered_ratio` already does) but "do these specific words plausibly
belong next to each other" (what's still missing here - this is "Option 1"
from earlier project notes, now with published precedent rather than just
an intuition). "Inline Detection of DGAs with Context-Sensitive Word
Embeddings" (Koh & Rhodes, 2018) gets 89.5% matsnu detection with only 30
training examples using frozen pretrained word embeddings + a simple
classifier - notably close to this project's "no deep learning training"
constraint since the embeddings aren't trained here, only looked up, though
using an externally-pretrained artifact is itself a scope question.

**Confirmed out of scope, not reconsidered further**: context-aware
detection using NXDOMAIN clustering / passive DNS / WHOIS timing (the most
common technique in production systems, e.g. the Phoenix and D3N papers) -
requires batched, time-windowed DNS data per host, a different system
architecture from single-domain classification. End-to-end character-level
CNN/LSTM (Woodbridge et al. 2016 and many others) - highest-cited approach
for DGA overall, but conflicts with the project's stated lexical/statistical
scope rather than improving within it.

## v4 addendum 2 — "Option 1" (word-pair coherence) attempted, partially adopted

Implemented the word-correlation feature discussed in the literature review
above. Two new pieces of infrastructure in `src/features.py`:
`WordSegmenter.segment()` (returns the actual DP-optimal word list, not just
a coverage ratio/count) and `WordPairScorer` (word-level analogue of
`NgramScorer` - learns adjacent-word-pair frequencies instead of character
n-gram frequencies, same Laplace-smoothed mean-log-probability design).

**Bug found and fixed before it shipped**: the first version computed
`word_pair_llr` the same way `bigram_llr`/`trigram_llr` are computed - two
independent `WordPairScorer.score()` calls subtracted. That works for
character n-grams (small alphabet, dense corpus) but not for word pairs
(huge combinatorial space, sparse corpus): measured on a sample of
legitimate domains, only **23.6%** of their word pairs were actually present
in the training corpus. The other 76.4% fell back to whatever constant
Laplace-smoothing floor happened to differ between the two corpora
(measured at **+0.68**, consistently pushing toward "looks like DGA" for
any uncommon word pairing, legitimate or not - a real miscalibration, not
just noise). Fixed by adding a dedicated `word_pair_llr()` function that
skips any pair unseen in *both* corpora (no information -> 0.0, not a biased
constant) rather than scoring it via independent Laplace smoothing.

**After the fix, measured the actual effect on the trained model - and found
a second, more serious problem**: adding the corrected `word_pair_llr` as a
feature caused a severe false-positive-rate regression (XGBoost, otherwise
identical config: FPR 4.7% -> 31.4% on a held-out sample), alongside
recall numbers implausible enough to be a red flag rather than good news
(banjori recall jumping to 70% despite zero banjori training examples -
not something a lexical feature can legitimately achieve). Isolated which of
the two new features caused it by training with each alone:
`has_repeated_word` alone matched the baseline exactly (FPR 4.67%, matsnu/
suppobox/banjori all within ~3pp of the no-word-pair-feature baseline);
`word_pair_llr` alone reproduced the full regression on its own. Root cause
not fully diagnosed (suspected: interaction with `word_covered_ratio` in the
tree splits, given false positives had much higher average
`word_covered_ratio` than true negatives - 0.86 vs 0.55 - suggesting the
new feature destabilizes a previously well-calibrated decision boundary
rather than adding clean independent signal), but the measurement itself is
solid and reproducible.

**Decision**: `word_pair_llr` is **not included** in `FEATURE_NAMES` / the
trained models - the measured harm is large and clear even without a full
root cause. `has_repeated_word` **is kept** - cheap, isolated, verified not
to cause the same problem, and directly targets the one concrete failure
case found during manual testing (`disaalallowdisallow.me` scoring 10-11%
DGA probability). The `WordPairScorer` class and `word_pair_llr()` function
stay in `src/features.py`, fully implemented and documented, for anyone who
wants to pick this back up - the corpus-sparsity fix is real progress even
though the feature isn't shipped, and the negative result (why the naive
version of "Option 1" doesn't just work) is worth keeping on record rather
than silently dropping.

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
  new feature set and hyperparameters. Full held-out test evaluation should
  be run locally (`python3 src/evaluate.py`) to get the definitive numbers on
  the completely-new-family segment.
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
