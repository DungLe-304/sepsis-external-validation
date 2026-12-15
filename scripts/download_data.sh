#!/usr/bin/env bash
# Download PhysioNet/CinC Challenge 2019 training data (sets A and B) into data/raw/.
set -euo pipefail

DEST="data/raw"
URL="https://physionet.org/files/challenge-2019/1.0.0/training/"

mkdir -p "$DEST"
if ! command -v wget >/dev/null 2>&1; then
  echo "wget not found. On macOS: brew install wget" >&2
  exit 1
fi

wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" -P "$DEST" "$URL"

echo "Hospital A files: $(find "$DEST" -path '*training_setA*' -name '*.psv' | wc -l)  (expected 20336)"
echo "Hospital B files: $(find "$DEST" -path '*training_setB*' -name '*.psv' | wc -l)  (expected 20000)"
