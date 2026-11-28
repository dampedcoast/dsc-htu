# SMOKESCREEN v10_final: reproducible submission

Produces `submissions/sub_v10_final.csv` (6,399 rows + header). Local nested CV 0.86537
(Smoking AUC 0.9786, Gamma_GT RMSLE 0.1141).

## What it is
The v8_ties base (default parameters, 5 folds) plus the changes that survived an honest test.
That test hid 41% of the training rows as a pretend test set, so no label of those rows touched
tuning, pseudo-labels or selection:
1. `--pseudo 1.0`: the no-rapid-test model also trains on test rows whose Gamma_GT is nearly known
   from their rapid test (+0.0006 score on hidden rows).
2. `--loo-cols poc_cal ggt_bayes`: validation and test rows take their cartridge-batch offsets from every
   training label except their own.
3. `--smk-offset 0.7`: the Smoking boosters start from 0.7 x the employer's smoking logit.
4. `--sex-feat`: a label-free hidden-sex group (KMeans, 2 clusters, on height, hemoglobin, creatinine,
   weight) added as two features (+0.0002 more on hidden rows).
Tuned parameters are NOT used: re-tuned honestly they gained +0.0003 +/- 0.0003, which is noise.

## Files
| File | What it is |
|---|---|
| `solution_v10.py` | The whole pipeline: cleaning, calibration features, models, blending, submission |
| `requirements.txt` | Python packages, pinned to the versions used |

## Setup
1. Python 3.11 or newer.
2. `pip install -r requirements.txt`
3. Put the three competition files **in this same folder**: `train.csv`, `test.csv`, `sample_submission.csv`
   (download them from the Kaggle competition page; they are not included).

## Run
Quick check (a few minutes, weaker model, do NOT submit its output):
```
python solution_v10.py --fast --out submissions/check_fast.csv
```
The v10_final submission:
```
python solution_v10.py --all-ties --pseudo 1.0 --folds 5 --loo-cols poc_cal ggt_bayes --smk-offset 0.7 --sex-feat --out submissions/sub_v10_final.csv
```
No tuned-parameter file is needed. Output goes to `submissions/` next to the script.

## Expected run time
About 22 minutes on an 8-core desktop CPU (25-30 if other jobs are running); roughly 45-60 minutes on
Kaggle or a 2-4 core machine. No GPU needed.

## Notes
- Results can differ in the 4th decimal on another machine (thread scheduling in the boosting libraries).
- Smoking is written as a ranking score in [0, 1] (AUC only needs the order).
- Gamma_GT is modelled on log1p scale and written back with expm1, clipped to [1, 1000].
- The docstring at the top of `solution_v10.py` describes an earlier v10 variant that used tuned parameters and
  10 folds; follow this README for the final configuration.
