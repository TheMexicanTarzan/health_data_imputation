# Data and software metadata

## Software

- Python 3.12.7 (CPython, 64-bit), Windows 11.
- Package versions are pinned in [requirements.txt](requirements.txt). Main ones: numpy 2.2.6,
  pandas 3.0.3, scipy 1.18.0, scikit-learn 1.9.0 (`IterativeImputer` with `BayesianRidge`),
  statsmodels 0.14.6, PyWavelets 1.9.0, matplotlib 3.11.0, umap-learn 0.5.12, joblib 1.5.3.
  The simulation screening also uses POT 0.9.6.post1 (TWI), hyperimpute 0.1.17, hapc 2.3.1,
  torch 2.12.1 and tensorflow 2.21.0.

## Datasets

Both cohorts are public datasets of the Jaeb Center for Health Research, downloaded from
<https://public.jaeb.org/datasets/diabetes> (`jaebpublic` in `refs.bib`).

### Dataset 1: T1D Exchange, severe hypoglycaemia in older adults

| | |
|---|---|
| Jaeb study title | Severe Hypoglycemia in Older Adults with Type 1 Diabetes: A Study to Identify Factors Associated with the Occurrence of Severe Hypoglycemia in Older Adults with T1D |
| Archive | `SevereHypoDataset.zip` |
| URL | <https://live-jchrpublicdatasets.s3.amazonaws.com/Diabetes/Public Datasets/SevereHypoDataset-c14d3739-6a20-449c-bbae-c02ff1764a91.zip> |
| Protocol | `T1DX Older Adult SH Protocol v2.0 01-29-14 FINAL.pdf` (same page) |
| Reference | Weinstock RS et al., *Diabetes Care* 2016;39(4):603-610, doi:10.2337/dc15-1426 (`Weinstock2015`; PMID 26681721) |
| Design | Case-control study at 18 T1D Exchange Clinic Network centres; age >= 60 y, T1D >= 20 y; 101 cases (>= 1 severe hypoglycaemic event in the prior 12 months), 100 age-matched controls |
| CGM | **Blinded** CGM (the abstract reports "blinded continuous glucose monitoring (CGM) metrics"). **Device model: not yet confirmed.** The publisher (diabetesjournals.org) refused automated access, the article is not in PMC, and the PubMed abstract does not name the device. Copy it from the Methods section of the article. |
| Files in `data/` | `BDemoLifeDiabHxMgmt.txt`, `BSampleResults.txt` (tables from the archive, `|`-separated); `dia_dia_hypo.csv` (derived: one row per participant-day, 288 five-minute slots `CGM_001`..`CGM_288`, `dia` = integer study day) |

### Dataset 2: JDRF CGM randomized clinical trial

| | |
|---|---|
| Jaeb study title | JDRF Continuous Glucose Monitoring (JDRF CGM RCT), ClinicalTrials.gov NCT00406133 |
| Archive | `RT_CGM_Randomized_Clinical_Trial.zip` |
| URL | <https://live-jchrpublicdatasets.s3.amazonaws.com/Diabetes/Public Datasets/RT_CGM_Randomized_Clinical_Trial.zip> |
| References | JDRF CGM Study Group, *N Engl J Med* 2008;359:1464-1476, doi:10.1056/NEJMoa0805017 (`JDRF2008`; 322 participants, HbA1c 7.0-10.0%); JDRF CGM Study Group, *Diabetes Care* 2009;32(8):1378-1383, doi:10.2337/dc09-0108 (`juvenile2009effect`; 129 participants, HbA1c < 7.0%; PMC2713649) |
| CGM devices (RT-CGM arm) | DexCom SEVEN (DexCom, San Diego, CA); MiniMed Paradigm REAL-Time Insulin Pump and Continuous Glucose Monitoring System (Medtronic MiniMed, Northridge, CA); FreeStyle Navigator (Abbott Diabetes Care, Alameda, CA) (JDRF 2009, Methods) |
| Blinded CGM | A run-in of "blinded" CGM before randomization, and, for the control group, one week of blinded wear (one of the three devices, values recorded but not displayed) after the 13- and 26-week visits (JDRF 2009, Methods) |
| Files in `data_2/` | `tblAPtSummary.csv` (one row per randomized participant: 451, 232 RT-CGM / 219 control, with `RandDt` and `TxGroup`), `tblALabHbA1c.csv` (central-lab HbA1c, five visits); `dataset2cgm.csv` (derived: one row per participant-day, `dia` = calendar date, 288 five-minute slots) |

**What `dataset2cgm.csv` contains (checked in R7, `src/trial_contrast.py`).** Relative to each
participant's randomization date, the RT-CGM arm has CGM from day 0 onward. The control arm
has none before about day 174 (30 control days in weeks 0-26 in total) and none before
randomization. The blinded run-in and the control group's blinded weeks 13 and 26 are
therefore **not** in this extract; it appears to contain only unblinded RT-CGM use. If the
blinded-wear tables are present in the Jaeb archive, `dataset2cgm.csv` would need to be
re-derived from them to estimate the randomized-phase contrast. About 16-18% of day-rows
alternate observed and missing slots, consistent with a device storing a reading every
10 minutes placed on the 5-minute grid.
