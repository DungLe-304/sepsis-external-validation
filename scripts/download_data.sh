#!/usr/bin/env bash
# Download PhysioNet/CinC Challenge 2019 training data (sets A and B) into data/raw/.
#
# Source: PhysioNet's official open-data mirror on AWS S3 (bucket "physionet-open"),
# which holds the same files as https://physionet.org/files/challenge-2019/1.0.0/.
# We use the mirror because a recursive wget from physionet.org fetches the 40,336
# files one connection at a time (~1.3 files/s, i.e. 8+ hours); the mirror allows
# parallel downloads (a few minutes).
#
# Output layout: data/raw/training/training_setA/*.psv and .../training_setB/*.psv
# Integrity: every file is checked against its S3 ETag (= MD5 for these single-part
# objects); the script exits non-zero on any mismatch or wrong file count.
# Re-running is safe: files that already exist are skipped, then everything is re-verified.
#
# Requires: curl, python3. Optional env var: JOBS (parallel downloads, default 16).
set -euo pipefail

DEST="data/raw"
BUCKET_URL="https://physionet-open.s3.amazonaws.com"
PREFIX="challenge-2019/1.0.0/training/"
JOBS="${JOBS:-16}"
MANIFEST="$DEST/manifest.tsv"   # columns: relative_path <TAB> md5

mkdir -p "$DEST"
for cmd in curl python3; do
  command -v "$cmd" >/dev/null 2>&1 || { echo "$cmd not found" >&2; exit 1; }
done

# 1) List all objects under the prefix (S3 ListObjectsV2, 1000 keys per page).
echo "Listing files on the PhysioNet S3 mirror..."
: > "$MANIFEST.tmp"
token=""
while :; do
  if [[ -z "$token" ]]; then
    page=$(curl -sf --retry 3 -G "$BUCKET_URL/" --data-urlencode "list-type=2" --data-urlencode "prefix=$PREFIX")
  else
    page=$(curl -sf --retry 3 -G "$BUCKET_URL/" --data-urlencode "list-type=2" --data-urlencode "prefix=$PREFIX" \
             --data-urlencode "continuation-token=$token")
  fi
  # Parse each <Contents> entry as XML: append "path<TAB>md5" for .psv files to the
  # manifest and print the continuation token (empty on the last page). An ETag that is
  # not a plain 32-hex MD5 (e.g. a multipart upload) is an error, not a silent skip.
  token=$(printf '%s' "$page" | python3 -c '
import re, sys, xml.etree.ElementTree as ET
ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
root = ET.fromstring(sys.stdin.read())
with open(sys.argv[1], "a") as out:
    for c in root.findall("s:Contents", ns):
        key = c.findtext("s:Key", namespaces=ns)
        etag = (c.findtext("s:ETag", namespaces=ns) or "").strip(chr(34))
        if not key.endswith(".psv"):
            continue
        if not re.fullmatch(r"[0-9a-f]{32}", etag):
            sys.exit(f"Unexpected ETag {etag!r} for {key}: cannot verify by MD5")
        out.write(key[len("challenge-2019/1.0.0/"):] + "\t" + etag + "\n")
print(root.findtext("s:NextContinuationToken", default="", namespaces=ns))
' "$MANIFEST.tmp")
  [[ -z "$token" ]] && break
done
sort "$MANIFEST.tmp" > "$MANIFEST" && rm "$MANIFEST.tmp"
echo "Manifest: $(wc -l < "$MANIFEST" | tr -d ' ') files listed."

# 2) Download missing files in parallel.
echo "Downloading with $JOBS parallel connections..."
cut -f1 "$MANIFEST" | while read -r rel; do
  [[ -s "$DEST/$rel" ]] || echo "$rel"
done | xargs -P "$JOBS" -I{} curl -sf --retry 5 --retry-delay 2 --create-dirs --remove-on-error \
          -o "$DEST/{}" "$BUCKET_URL/challenge-2019/1.0.0/{}" \
  || echo "Some downloads failed; verifying what is present (re-run to fetch the rest)." >&2

# 3) Verify MD5 of every file and the expected counts.
python3 - "$DEST" "$MANIFEST" <<'PY'
import hashlib, pathlib, sys
dest, manifest = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
bad, counts = [], {"training_setA": 0, "training_setB": 0}
for line in manifest.read_text().splitlines():
    rel, md5 = line.split("\t")
    path = dest / rel
    if not path.is_file() or hashlib.md5(path.read_bytes()).hexdigest() != md5:
        bad.append(rel)
    for s in counts:
        if f"/{s}/" in rel:
            counts[s] += 1
print(f"Hospital A files: {counts['training_setA']}  (expected 20336)")
print(f"Hospital B files: {counts['training_setB']}  (expected 20000)")
print(f"MD5 mismatches or missing: {len(bad)}")
if bad or counts != {"training_setA": 20336, "training_setB": 20000}:
    for rel in bad:  # delete corrupt/partial files so a re-run fetches them again
        (dest / rel).unlink(missing_ok=True)
    print("FAILED (bad files deleted; re-run the script): " + ", ".join(bad[:10]), file=sys.stderr)
    sys.exit(1)
print("All files present and verified.")
PY
