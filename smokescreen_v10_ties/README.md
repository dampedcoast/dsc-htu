# SMOKESCREEN v10_ties: reproducible submission

Produces `submissions/sub_v10_ties.csv` (6,399 rows + header).
Public leaderboard 0.86290. Local nested CV 0.86476 (Smoking AUC 0.9783, Gamma_GT RMSLE 0.1145).

This is the v8_ties setup (no tuned parameters, no pseudo-labels, 5 folds) plus the two v10 changes:
1. `--loo-cols poc_cal ggt_bayes`: validation and test rows take their cartridge-batch offsets from every
   training label except their own.
2. `--smk-offset 0.7`: the Smoking boosters start from 0.7 x the employer's smoking logit.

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
Quick check that everything works (a few minutes, weaker model, do NOT submit its output):
```
python solution_v10.py --fast --out submissions/check_fast.csv
```
The v10_ties submission:
```
python solution_v10.py --all-ties --folds 5 --loo-cols poc_cal ggt_bayes --smk-offset 0.7 --out submissions/sub_v10_ties.csv
```
No tuned-parameter file is needed. Output goes to `submissions/` next to the script.

## Expected run time
About 13 minutes on an 8-core desktop CPU; roughly 30-40 minutes on Kaggle or a 2-4 core machine. No GPU needed.

## Notes
- Results can differ in the 4th decimal on another machine (thread scheduling in the boosting libraries).
- Smoking is written as a ranking score in [0, 1] (AUC only needs the order).
- Gamma_GT is modelled on log1p scale and written back with expm1, clipped to [1, 1000].
- The docstring at the top of `solution_v10.py` describes the full v10 run, which adds tuned parameters,
  pseudo-labels and 10 folds. That version scored 0.86216 on the public leaderboard, so it is not what this
  package submits.
