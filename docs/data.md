---
title: Data
type: reference
tags: [data, physionet]
updated: 2026-12-15
---

# Data — PhysioNet/Computing in Cardiology Challenge 2019

**Source:** https://physionet.org/content/challenge-2019/1.0.0/
**License:** Creative Commons Attribution 4.0 (open access; cite Reyna et al., 2020 and the PhysioNet citation).

## Facts
- **Training set A:** 20,336 patients. **Training set B:** 20,000 patients. Total 40,336. Download ≈ 42 MB.
- Data come from ICUs of three hospital systems; two are public (A and B), the third was hidden and used only for challenge scoring. Per the challenge paper (Reyna et al., 2020), A = Beth Israel Deaconess Medical Center, B = Emory University Hospital. *(Verify against the paper before quoting in the report.)*
- **Format:** one pipe-delimited `.psv` file per patient (e.g. `p000001.psv`), identical header, **one row per hour** in the ICU. Missing values are `NaN`.

## Variables (41 columns)
**Vital signs (8):** HR, O2Sat, Temp, SBP, MAP, DBP, Resp, EtCO2

**Laboratory values (26):** BaseExcess, HCO3, FiO2, pH, PaCO2, SaO2, AST, BUN, Alkalinephos, Calcium, Chloride, Creatinine, Bilirubin_direct, Glucose, Lactate, Magnesium, Phosphate, Potassium, Bilirubin_total, TroponinI, Hct, Hgb, PTT, WBC, Fibrinogen, Platelets

**Demographics / admin (6):** Age, Gender, Unit1 (MICU), Unit2 (SICU), HospAdmTime (hours between hospital admission and ICU admission), ICULOS (ICU length of stay in hours, = the time index)

**Outcome (1):** SepsisLabel

> Confirm the exact column list from the header of a downloaded file; `src/config.py` should define the groups from the real header.

## Label definition (critical)
- Sepsis follows **Sepsis-3**: an acute change in SOFA score ≥ 2 together with clinical suspicion of infection (blood culture or IV antibiotic orders).
- Onset time *t_sepsis* = the earlier of *t_suspicion* and *t_SOFA*, given *t_SOFA* falls within 24 h before to 12 h after *t_suspicion*.
- **SepsisLabel = 1 for t ≥ t_sepsis − 6** for septic patients; 0 before. Non-septic patients are 0 throughout.
- ⇒ The label is **shifted 6 hours early**. Predicting `SepsisLabel` at hour *t* = predicting sepsis ~6 hours ahead.
- ⇒ For a septic patient, **t_sepsis = (first hour with SepsisLabel = 1) + 6**. Note that for patients who are septic on ICU arrival, the first positive hour can be hour 1 — consider how to handle them (keep, or report a sensitivity analysis excluding patients positive in the first few hours). Log the decision.

## Download
```bash
bash scripts/download_data.sh   # ~13 min; parallel curl from PhysioNet's S3 mirror + MD5 check
# slow fallback (8+ hours, no checksum check):
# wget -r -N -c -np -nH --cut-dirs=3 -R "index.html*" -P data/raw https://physionet.org/files/challenge-2019/1.0.0/training/
```
Result: `data/raw/training/training_setA/*.psv`, `data/raw/training/training_setB/*.psv` and `data/raw/manifest.tsv` (path, MD5). Why the mirror: [[decisions/0002-data-download-s3-mirror]].
Verified 2026-12-15: 20,336 A files, 20,000 B files, 0 MD5 mismatches; all 40,336 files share one identical 41-column header.

Official scoring code (utility score): https://github.com/physionetchallenges/evaluation-2019 — use it to validate our own implementation in `src/evaluate.py`.

## Known pitfalls
1. **Heavy missingness.** Vitals are recorded most hours; many labs are missing in >90% of rows. Missingness is informative (a clinician chose to order the test) — and is hospital-specific. This is central to RQ2.
2. **Row-level splitting leaks.** Always split by patient.
3. **Backward-fill / whole-stay statistics leak the future.** Only forward-fill and trailing windows.
4. **Class imbalance:** ~7% of patients and ~2% of rows are positive. Use AUPRC, utility, class weights or `scale_pos_weight`; never report accuracy alone.
5. **Patients with very short stays** or positive at admission behave differently — describe them in EDA.
6. **Units/ranges:** check implausible values (e.g., Temp, FiO2 scale 0–1 vs %); decide on clipping and log it.
7. **Hospital differences in units/practice** (e.g., EtCO2 or certain labs nearly absent in one hospital) — document in the shift analysis rather than "fixing" silently.

## Processed data contract (`data/processed/hourly.parquet`)
| column | type | note |
|---|---|---|
| patient_id | category | file stem, e.g. `p000001` |
| hospital | category | `A` or `B` |
| hour | int16 | 0-based row index within patient; **not** ICULOS − 1 (records can start late) |
| <34 measurements + 5 static> | float32 | as in source |
| ICULOS | int16 | hours since ICU admission; the time index *t* for leakage rules |
| SepsisLabel | int8 | as in source |
| septic_patient | bool | patient ever has SepsisLabel = 1 |
| onset_iculos | float32 | ICULOS of first positive row + 6; NaN for non-septic — [[decisions/0004-onset-on-iculos-scale]] |
| positive_at_entry | bool | SepsisLabel = 1 in the first recorded row — [[decisions/0005-patients-positive-at-entry]] |

`septic_patient`, `onset_iculos` and `positive_at_entry` use the whole stay: they are for EDA, stratification and evaluation only, **never model features**.
Built by `python -m src.load` (≈ 2.5 min); re-read ≈ 1 s; 1,552,210 rows; 17 MB on disk.

### Record structure (verified on all files, 2026-12-15)
- ICULOS increases by exactly 1 per row (no gaps); SepsisLabel never goes 1 → 0.
- Age, Gender, HospAdmTime are constant per patient; Unit1/Unit2 are either fully present or fully missing per patient (missing for 9,522 A / 6,095 B patients).
- Records often start after ICU admission (first ICULOS > 1): 7,497 patients in A (37%) vs 1,296 in B (6%).

## Related notes
[[project-brief]] · [[evaluation]] · [[roadmap]]
