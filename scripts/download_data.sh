#!/bin/bash
# Downloads the raw data needed to run the full pipeline.
# Run from the repo root: bash scripts/download_data.sh

set -e
mkdir -p data/raw

echo ">> [TRAIN] chrmor/DGA_domains_dataset (25 families, Netlab 360 source)..."
curl -sL -o data/raw/dga_domains_train.csv \
  "https://raw.githubusercontent.com/chrmor/DGA_domains_dataset/master/dga_domains_full.csv"

echo ">> [TEST] hmaccelerate/DGA_Detection (58 families, Netlab 360 + Bambenek source)..."
curl -sL -o data/raw/dga_domains_test.csv \
  "https://raw.githubusercontent.com/hmaccelerate/DGA_Detection/master/data/mixed_domain.csv"

echo ">> English words corpus (dwyl/english-words), used for n-gram scorer + word segmenter..."
curl -sL -o data/raw/english_words.txt \
  "https://raw.githubusercontent.com/dwyl/english-words/master/words_alpha.txt"

echo ">> Done. Checking:"
wc -l data/raw/dga_domains_train.csv data/raw/dga_domains_test.csv data/raw/english_words.txt
