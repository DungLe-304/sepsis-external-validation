---
title: 0002 — Download data from PhysioNet's S3 mirror with MD5 verification
type: decision
id: 0002
date: 2026-12-15
status: accepted
agent: claude-code
tags: [decision, data, reproducibility]
---

# 0002 — Download data from PhysioNet's S3 mirror with MD5 verification

## Context
The original `scripts/download_data.sh` used `wget -r` against `physionet.org/files/challenge-2019/1.0.0/training/`. In practice it fetched one file per connection at ~1.3 files/s, i.e. 8+ hours for 40,336 files. The single "complete training database (42 MB)" archive link goes through an access-request form on archive.physionet.org, which a script cannot use. PhysioNet's `SHA256SUMS.txt` for this project covers only the license and two diagrams, not the patient files.

## Options considered
1. **Keep recursive wget** — official host, no change; but 8+ hours, no integrity check.
2. **Parallel downloads from physionet.org** — faster, but places heavy parallel load on PhysioNet's own server.
3. **PhysioNet's official open-data mirror on AWS S3 (`physionet-open` bucket), parallel curl, MD5 check against S3 ETags** — same files, built for parallel access, verifiable.

## Decision
Option 3. `scripts/download_data.sh` lists the bucket prefix `challenge-2019/1.0.0/training/`, writes `data/raw/manifest.tsv` (path, MD5), downloads missing files with 16 parallel `curl` jobs, and verifies every file's MD5 and the expected counts (20,336 A / 20,000 B). It exits non-zero and deletes bad files on any mismatch.

## Reasoning
- Same data: the ~160 files fetched earlier from physionet.org by wget passed the MD5 check against the S3 manifest, so the two sources are byte-identical on that sample.
- The run on 2026-12-15 took ~13 min; the re-run reported 20,336 A, 20,000 B, 0 MD5 mismatches.
- An explicit checksum manifest strengthens reproducibility (hard constraint 7 in [[AGENTS]]).

## Consequences
- Requires `curl` and `python3` only (no `wget`, no AWS CLI).
- Directory layout is unchanged: `data/raw/training/training_setA|B/*.psv`.
- If the S3 mirror ever disappears, fall back to the wget command in [[data]].

## Links
[[data]] · [[roadmap]] · [[devlog/2026-12-15]]
