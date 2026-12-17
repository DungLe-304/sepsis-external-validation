# Does a Sepsis Early-Warning Model Survive a Change of Hospital?

**Short answer: not well. At both hospitals, a model brought in from the other one ranked sepsis risk clearly worse than a model trained locally. Of the fixes I tested, training on both hospitals' data helped most and recovered most of the loss, but it needed labelled records from about 16,000 patients at the new hospital.**

Independent project. Not a medical device and not for clinical use.

**[Project page](https://dungle-304.github.io/sepsis-external-validation/)** · **[1-page PDF](reports/summary.pdf)**

## Key results

![AUROC of the imported, pooled and local models at each hospital](results/summary/auroc_by_hospital.png)

AUROC measures how well a model ranks the hourly risk of sepsis: 0.5 is chance and 1.0 is perfect. Square brackets show 95% confidence intervals.

| Tested on | Imported (other hospital) | Pooled (both hospitals) | Local (same hospital) |
|---|---|---|---|
| Hospital A patients | 0.744 [0.724, 0.764] | 0.813 [0.795, 0.832] | 0.820 [0.801, 0.838] |
| Hospital B patients | 0.751 [0.721, 0.778] | 0.838 [0.813, 0.861] | 0.846 [0.823, 0.868] |

**What changes for patients when the pooled model replaces the imported one**

| | Hospital A patients (B→A) | Hospital B patients (A→B) |
|---|---|---|
| Septic patients caught | 89.1% → 88.5%: −0.6 points [−3.9, 2.3] | 58.3% → 82.0%: +23.7 points [18.3, 29.2] |
| Non-septic patients alerted | 71.4% → 47.9%: −23.5 points [−25.2, −21.9] | 25.0% → 26.5%: +1.5 points [0.3, 2.8] |
| Challenge utility score | 0.267 → 0.399: +0.132 [0.102, 0.165] | 0.227 → 0.371: +0.143 [0.103, 0.187] |

*Caught* means at least one alert between 12 hours before and 3 hours after sepsis onset. *Alerted* means at least one alert during the stay. The utility score rewards timely alerts and penalises missed and false ones: 1 is the best possible and 0 equals never alerting.

- **Hospital B gains by missing fewer cases:** the pooled model catches 54 more of the 228 septic patients. The trade-off is a few more false alarms: it alerts on 56 more of the 3,772 non-septic patients.
- **Hospital A gains by raising fewer false alarms:** the pooled model alerts on 872 fewer of the 3,710 non-septic patients. The trade-off is small: it catches 2 fewer of the 358 septic patients, a difference too small to tell apart from chance.

**What to keep in mind**
- **The two models rely on different signals.** The strongest feature is the time since FiO2 (inspired oxygen) was last recorded for the Hospital A model, and the time between hospital and ICU admission for the Hospital B model ([feature ranking](results/phase4/figures/shap_top_features.png)). FiO2 is recorded in 14.2% of patient-hours at Hospital A but only 2.3% at Hospital B. This is a description from the training data, not proof of cause.
- **Pooling is not a cheap fix.** It used labels from about 16,000 patients at the new hospital, which also set its alert threshold. A model trained locally on those same patients did at least as well on AUROC.
- **A new alert threshold from 1,000 labelled patients did not help.** The change in utility was +0.002 [−0.012, 0.017] at A and −0.006 [−0.019, 0.006] at B.
- **Recalibrating the risks on 1,000 labelled patients** improved calibration at A but not at B, where there was little to correct.
- **Removing the features that record when and how often tests were done** made the imported model worse at both hospitals.

All results: [`docs/results-phase4.md`](docs/results-phase4.md). Source of the two tables and the patient counts: [`summary_results.csv`](results/summary/summary_results.csv).

## Question
Hospitals differ in their patients, their lab-ordering habits and their record keeping. How much does a sepsis early-warning model lose when it moves to another hospital, and which inexpensive fixes recover the loss?

## Data
The [PhysioNet/Computing in Cardiology Challenge 2019](https://physionet.org/content/challenge-2019/1.0.0/): hourly intensive-care records of 40,336 patients from two US hospital systems (A: 20,336; B: 20,000). Sepsis occurs in 8.8% of patients at A and 5.7% at B. Each hour has up to 40 variables: vital signs, lab results and basic patient information.

**The data is not included in this repo.** It is available from PhysioNet under CC BY 4.0.

## Approach
- **Predict every hour, using only the past.** Automated tests check that no feature uses later data.
- **Split by patient.** Each hospital's test set (20% of its patients) was kept out of all training and tuning.
- **Compare on the same patients.** The imported, pooled and local models are scored on the same test patients. The main model is LightGBM, a gradient-boosted tree model; logistic regression and simple clinical rules serve as comparisons.
- **Decide the rules first.** Metrics and hypothesis tests were written down before each scoring run ([`docs/decisions`](docs/decisions)). Confidence intervals come from resampling patients 1,000 times.
- **Tools.** Built with Claude Code as a coding assistant.

## Limitations
- There are only two hospitals, so the results may not carry over to a third.
- The evaluation is retrospective. Nobody used these alerts in patient care.
- Sepsis labels come from an algorithm applied to health records, not from clinicians reviewing each case.
- The fixes, including pooling, were designed after the first test results were known, and were scored on the same test patients. They need confirmation on new data.
- The confidence intervals are not adjusted for the number of comparisons.

## How to run it
**Quick check, no patient data needed.** Requires Python 3.12 or later; the pinned versions were built on Python 3.13.

```bash
git clone https://github.com/DungLe-304/sepsis-external-validation.git
cd sepsis-external-validation
python3 -m venv .venv && source .venv/bin/activate
brew install libomp                     # macOS only, needed by LightGBM
pip install -r requirements-lock.txt
pytest -q                               # tests that need patient data are skipped
python -m src.phase4_report             # rebuilds the table of fixes and two figures
python -m src.summary                   # rebuilds the figure and numbers above
```

The last two commands start from the result tables stored in this repo. They do not retrain or rescore any model.

**Data preparation.** This downloads the data (about 42 MB in 40,336 small files) and builds the features:

```bash
bash scripts/download_data.sh
python -m src.load && python -m src.features && python -m src.splits
```

The training and test-set scripts refuse to run again by default, because each test set was meant to be scored only once per phase. The full pipeline and file formats are described in [`docs/data.md`](docs/data.md) and [`docs/evaluation.md`](docs/evaluation.md).

## Licence and data citation
The code is under the [MIT Licence](LICENSE). The official Challenge scoring script in `tests/reference/` keeps its own BSD 2-Clause licence. The PhysioNet data is not part of this repo and is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Reyna MA, Josef CS, Jeter R, et al. Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019. *Critical Care Medicine*. 2020;48(2):210–217. [doi:10.1097/CCM.0000000000004145](https://doi.org/10.1097/CCM.0000000000004145)
- Goldberger AL, Amaral LAN, Glass L, et al. PhysioBank, PhysioToolkit, and PhysioNet: Components of a New Research Resource for Complex Physiologic Signals. *Circulation*. 2000;101(23):e215–e220.

## Author
Dung C. (Tony) Le, Data Science, Truman State University · [GitHub](https://github.com/DungLe-304) · [LinkedIn](https://www.linkedin.com/in/dung-le430/)
