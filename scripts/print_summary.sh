#!/usr/bin/env bash
# Prints site/index.html to reports/summary.pdf (print CSS in site/style.css) and takes the
# social preview image site/preview.png. Run it after every change in site/.
# Needs Google Chrome or Chromium; set CHROME if it is not in the default macOS location.
set -euo pipefail
cd "$(dirname "$0")/.."
CHROME="${CHROME:-/Applications/Google Chrome.app/Contents/MacOS/Google Chrome}"
PAGE="file://${PWD// /%20}/site/index.html"
PROFILE="$(mktemp -d)"
trap 'rm -rf "$PROFILE"' EXIT

# Headless Chrome can stay open after writing its file, so wait for the file, then stop it.
chrome() {
  local out="$1" pid; shift
  rm -f "$out"
  "$CHROME" --headless --disable-gpu --no-first-run --user-data-dir="$PROFILE" "$@" "$PAGE" >/dev/null 2>&1 &
  pid=$!
  for _ in $(seq 60); do
    kill -0 "$pid" 2>/dev/null || break
    [ -s "$out" ] && { sleep 1; break; }
    sleep 0.5
  done
  kill "$pid" 2>/dev/null || true
  wait "$pid" 2>/dev/null || true
  [ -s "$out" ] || { echo "Chrome did not write $out" >&2; exit 1; }
}

chrome "$PWD/reports/summary.pdf" --no-pdf-header-footer --print-to-pdf="$PWD/reports/summary.pdf"
chrome "$PWD/site/preview.png" --hide-scrollbars --window-size=1200,630 --screenshot="$PWD/site/preview.png"

# tests/test_site.py compares these, so a page edited after printing is noticed.
shasum -a 256 site/index.html site/style.css reports/summary.pdf > reports/summary.sources.sha256
echo "Wrote reports/summary.pdf and site/preview.png"
