# SMOKESCREEN v9 — reproducible submission

Produces `submissions/sub_v9.csv` (cross-validated score 0.8650: Smoking AUC 0.9783, Gamma_GT RMSLE 0.1143).

## Files
| File | What it is |
|---|---|
| `solution_v9.py` | The whole pipeline: cleaning, calibration features, models, blending, submission |
| `tuned_v9.json` | Tuned LightGBM parameters (needed for the exact v9 result) |
| `requirements.txt` | Python packages, pinned to the versions used |

## Setup
1. Python 3.11 or newer (the pinned numpy, pandas, scipy and scikit-learn need 3.11+).
2. `pip install -r requirements.txt`
3. Put the three competition files **in this same folder**: `train.csv`, `test.csv`, `sample_submission.csv`
   (download them from the Kaggle competition page; they are not included).

## Run
Quick check that everything works (about 2–5 minutes, weaker model, do NOT submit its output):
```
python solution_v9.py --fast --out submissions/check_fast.csv
```
Full v9 (the submitted version):
```
python solution_v9.py --all-ties --pseudo 1.0 --tuned tuned_v9.json --folds 10 --out submissions/sub_v9.csv
```
Progress is printed with elapsed minutes. At the end it prints the CV score and writes
`submissions/sub_v9.csv` (6,399 rows + header) and `submissions/sub_v9.oof.npz` (out-of-fold predictions).

## Expected run time (full v9)
| Machine | Approx. time |
|---|---|
| 8-core desktop CPU (reference run) | 43 min |
| 4-core laptop | 1.5–2 h |
| Google Colab free CPU (2 cores) | 3–4 h |
A GPU is not needed. Close other heavy programs while it runs.

## Notes
- Results can differ in the 4th decimal on another machine (thread scheduling in the boosting libraries);
  the CV score should still read about 0.865.
- Smoking is written as a ranking score in [0, 1] (rank-average of 7 models' probabilities): AUC only needs the order.
- Gamma_GT is modelled on log1p scale and written back with expm1, clipped to [1, 1000].
