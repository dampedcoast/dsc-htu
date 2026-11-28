"""SMOKESCREEN — two-stage Gamma_GT / Smoking pipeline.

score = 0.5*(2*AUC-1) + 0.5*(1 - RMSLE/0.5041)

Cleaning (from how each column was measured):
  * Urine_Creatinine: centre E reports umol/L (x88.4) -> convert to mg/dL.
  * POC_GGT: each cartridge batch has a multiplicative calibration offset
    (log POC = log GGT + batch offset + small noise). Floored at 3 (detection limit).
  * Urine_Cotinine / Urine_EtG: diluted by urine volume -> divide by creatinine;
    each central-lab plate has its own offset.
  * Eyesight 9.9 = blind code, not acuity. LDL is computed from the other lipids -> dropped.
  * Workplace_ID: smoking rates cluster strongly by employer -> target encoding.
Group calibration offsets and target encodings that use labels are computed inside each
fold (inner K-fold for the fold's own training rows), so validation rows never see their own labels.

Stages (same 10 stratified folds throughout):
  0a. Smoking without GGT                          -> OOF smk0
  0b. log1p(Gamma_GT) without any POC column       -> OOF ggt0   (for rows with no POC reading)
  1.  log1p(Gamma_GT) with smk0, ggt0              -> OOF ggt_pred
      Batch offsets also use unlabelled rows (log POC - ggt0, down-weighted). Besides the plain models,
      "residual" GBMs start from the calibrated POC reading (or ggt0 where there is none) and learn the correction.
  2.  Smoking with ggt_pred                        -> OOF smoking
Each stage blends its models with non-negative least squares; Gamma_GT gets separate weights for
rows with POC missing / floored / normal. The whole pipeline is repeated per seed and averaged.
Every model uses all cleaned + engineered + group features (no feature selection).
Usage: python solution.py [--fast] [--seeds N [N ...]]     (default seeds: 42 7 2026, or 42 with --fast)
"""
import argparse
import warnings

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from scipy.optimize import nnls
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

_ap = argparse.ArgumentParser()
_ap.add_argument("--fast", action="store_true")
_ap.add_argument("--seeds", type=int, nargs="+")
ARGS = _ap.parse_args()
FAST = ARGS.fast
SEEDS = ARGS.seeds or ([42] if FAST else [42, 7, 2026])
SEED = SEEDS[0]                      # current seed; run_seed() sets it (and FOLDS) for each pass
N_FOLDS = 5 if FAST else 10
INNER_FOLDS = 5
N_EST = 3000
LR = 0.05 if FAST else 0.02
SMOOTH = dict(wp=10, poc=2, cot=5)   # shrinkage (pseudo-counts) for in-fold group estimates
POC_FLOOR = 3
W_UNL = 0.1                          # weight of an unlabelled row in a batch offset (its ggt0 is much noisier than a label)
G0 = None                            # no-POC Gamma_GT prediction for every row of `full`, set after stage 0b

ID, T_SMK, T_GGT = "ID", "Smoking", "Gamma_GT"
tr = pd.read_csv("train.csv")
te = pd.read_csv("test.csv")
ss = pd.read_csv("sample_submission.csv")
assert (ss[ID].values == te[ID].values).all() and len(te) == 6399
assert T_GGT not in te.columns and T_SMK not in te.columns
n = len(tr)
y_smk = tr[T_SMK].values
y_log = np.log1p(tr[T_GGT].values)


def rmsle(y_true, y_pred):
    y_pred = np.clip(y_pred, 1, 1000)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def comp_score(auc, r):
    return 0.5 * (2 * auc - 1) + 0.5 * (1 - r / 0.5041)


# ---------------------------------------------------------------- cleaning + unsupervised features
def clean(df):
    d = df.copy()
    d["Visit_Quarter"] = d["Visit_Quarter"].str[1:].astype(int)
    d["Screening_Center"] = d["Screening_Center"].map(lambda c: ord(c) - 65)
    d["Urine_Creatinine"] = np.where(d["Screening_Center"] == 4, d["Urine_Creatinine"] / 88.4, d["Urine_Creatinine"])
    for c in ["Eyesight_L", "Eyesight_R"]:
        d[c + "_blind"] = (d[c] > 5).astype(float)
        d[c] = d[c].mask(d[c] > 5)
    d = d.drop(columns=["LDL"])

    d["poc_log"] = np.log(d["POC_GGT"])
    d["poc_floor"] = (d["POC_GGT"] <= POC_FLOOR).astype(float).where(d["POC_GGT"].notna())
    d["poc_batch_n"] = d.groupby("POC_Batch")["POC_GGT"].transform("count")
    d["poc_bc"] = d["poc_log"] - d.groupby("POC_Batch")["poc_log"].transform("mean")

    d["cot_cr"] = np.log(d["Urine_Cotinine_ng_mL"] / d["Urine_Creatinine"])
    d["etg_cr"] = np.log(d["Urine_EtG_ng_mL"] / d["Urine_Creatinine"])
    for c in ["cot_cr", "etg_cr"]:
        d[c + "_pc"] = d[c] - d.groupby("Urine_Plate")[c].transform("median")

    e = 1e-6
    d["tg_hdl"] = d.Triglyceride / (d.HDL + e)
    d["nonhdl"] = d.Cholesterol_Total - d.HDL
    d["ast_alt"] = d.AST / (d.ALT + e)
    d["waist_height"] = d.Waist_cm / d.Height_cm
    d["pulse_pressure"] = d.BP_Systolic - d.BP_Diastolic
    d["hb_height"] = d.Hemoglobin * d.Height_cm
    return d


full = clean(pd.concat([tr.drop(columns=[T_SMK, T_GGT]), te], ignore_index=True))
GROUPS = full[["Workplace_ID", "POC_Batch", "Urine_Plate"]]
BASE = full.drop(columns=[ID, "Workplace_ID", "POC_Batch", "Urine_Plate"])
TEST_IDX = np.arange(n, len(full))
POC_COLS = ["POC_GGT", "poc_log", "poc_floor", "poc_batch_n", "poc_bc", "poc_cal"]
SEG = np.select([full["POC_GGT"].isna(), full["POC_GGT"] <= POC_FLOOR], [0, 1], 2)   # POC missing / floored / normal


# ---------------------------------------------------------------- supervised (in-fold) group features
def shrunk_offset(key, d, fit, prior, k):
    """Per-row group mean of d over `fit` rows, shrunk toward per-row `prior` with k pseudo-counts."""
    g = pd.DataFrame({"k": key[fit], "d": d[fit]}).dropna().groupby("k")["d"].agg(["sum", "count"])
    s = key.map(g["sum"]).fillna(0).values
    c = key.map(g["count"]).fillna(0).values
    return (s + k * prior) / (c + k)


def group_feats(fit, rows):
    """Label-based features for `rows` (positions in full) using labels of `fit` rows only."""
    out = {}
    ysm = pd.Series(np.r_[y_smk, np.full(len(te), np.nan)])
    ylg = pd.Series(np.r_[y_log, np.full(len(te), np.nan)])
    wp = GROUPS["Workplace_ID"]
    m_s, m_g = np.nanmean(ysm[fit]), np.nanmean(ylg[fit])
    out["wp_te_smk"] = shrunk_offset(wp, ysm.values, fit, m_s, SMOOTH["wp"])[rows]
    out["wp_te_ggt"] = shrunk_offset(wp, ylg.values, fit, m_g, SMOOTH["wp"])[rows]

    # POC batch calibration: d = log POC - log GGT; prior = unsupervised batch offset
    poc = full["poc_log"].values
    d = (poc - np.log(np.expm1(ylg.values))).copy()
    d[full["poc_floor"].values == 1] = np.nan          # censored readings say nothing about the offset
    prior = (full.groupby(GROUPS["POC_Batch"])["poc_log"].transform("mean") - np.nanmean(np.log(np.expm1(ylg[fit])))).values
    # rows without a label (validation/test/inner held-out) add log POC - log ggt0 at weight W_UNL
    du = poc - np.log(np.expm1(G0)) if G0 is not None else np.full(len(full), np.nan)
    lab = fit & ~np.isnan(d)
    unl = ~fit & (full["poc_floor"].values == 0) & ~np.isnan(du)
    w = np.select([lab, unl], [1.0, W_UNL], 0.0)
    s = pd.Series(w * np.select([lab, unl], [d, du], 0.0)).groupby(GROUPS["POC_Batch"]).transform("sum").values
    c = pd.Series(w).groupby(GROUPS["POC_Batch"]).transform("sum").values
    off = (s + SMOOTH["poc"] * prior) / (c + SMOOTH["poc"])
    out["poc_cal"] = (poc - off)[rows]

    # Cotinine plate calibration: residual from class mean
    cc = full["cot_cr"].values
    mu = pd.Series(cc[fit]).groupby(ysm.values[fit]).mean()
    d = cc - ysm.map(mu).values
    prior = (full.groupby(GROUPS["Urine_Plate"])["cot_cr"].transform("median") - np.nanmedian(cc[fit])).values
    off = shrunk_offset(GROUPS["Urine_Plate"], d, fit, prior, SMOOTH["cot"])
    out["cot_cal"] = (cc - off)[rows]
    return pd.DataFrame(out)


def fold_frames(tr_idx, va_idx, extra):
    """Return (Xtr, Xva, Xte) with group features; training rows encoded by inner K-fold."""
    parts = []
    for a, b in KFold(INNER_FOLDS, shuffle=True, random_state=SEED).split(tr_idx):
        fit = np.zeros(len(full), bool); fit[tr_idx[a]] = True
        parts.append(group_feats(fit, tr_idx[b]).set_index(pd.Index(b)))
    g_tr = pd.concat(parts).sort_index().reset_index(drop=True)
    fit = np.zeros(len(full), bool); fit[tr_idx] = True
    g_vt = group_feats(fit, np.r_[va_idx, TEST_IDX])
    X = pd.concat([BASE, extra], axis=1)
    Xtr = pd.concat([X.iloc[tr_idx].reset_index(drop=True), g_tr], axis=1)
    Xvt = pd.concat([X.iloc[np.r_[va_idx, TEST_IDX]].reset_index(drop=True), g_vt], axis=1)
    return Xtr, Xvt.iloc[: len(va_idx)], Xvt.iloc[len(va_idx):]


# ---------------------------------------------------------------- models
def start(X):
    """Starting point for residual GBMs: calibrated POC reading, or ggt0 where it is missing/floored."""
    return np.where(X["poc_floor"].values == 0, np.log1p(np.exp(X["poc_cal"].values)), X["ggt0"].values)


def gbm(kind, clf, params, resid=False):
    def run(Xa, ya, Xv, yv, Xt):
        ba, bv, bt = (start(Xa), start(Xv), start(Xt)) if resid else (None, None, None)
        if kind == "lgb":
            M = lgb.LGBMClassifier if clf else lgb.LGBMRegressor
            m = M(n_estimators=N_EST, learning_rate=LR, random_state=SEED, verbose=-1, n_jobs=-1, **params)
            m.fit(Xa, ya, init_score=ba, eval_set=[(Xv, yv)], eval_init_score=None if bv is None else [bv],
                  callbacks=[lgb.early_stopping(150, verbose=False)])
            if clf:
                p = lambda Z, b: m.predict_proba(Z)[:, 1]
            else:
                p = lambda Z, b: m.predict(Z) + (0 if b is None else b)     # LightGBM leaves init_score out
        elif kind == "xgb":
            M = xgb.XGBClassifier if clf else xgb.XGBRegressor
            m = M(n_estimators=N_EST, learning_rate=LR, random_state=SEED, tree_method="hist",
                  early_stopping_rounds=150, n_jobs=-1, **params)
            m.fit(Xa, ya, base_margin=ba, eval_set=[(Xv, yv)], base_margin_eval_set=None if bv is None else [bv], verbose=False)
            p = (lambda Z, b: m.predict_proba(Z)[:, 1]) if clf else (lambda Z, b: m.predict(Z, base_margin=b))
        else:
            M = CatBoostClassifier if clf else CatBoostRegressor
            m = M(iterations=N_EST, learning_rate=LR * 2, random_seed=SEED, verbose=0,
                  early_stopping_rounds=150, thread_count=-1, allow_writing_files=False, **params)
            m.fit(Pool(Xa, ya, baseline=ba), eval_set=Pool(Xv, yv, baseline=bv))
            p = (lambda Z, b: m.predict_proba(Z)[:, 1]) if clf else (lambda Z, b: m.predict(Pool(Z, baseline=b)))
        return p(Xv, bv), p(Xt, bt)
    return run


def linear(clf):
    def run(Xa, ya, Xv, yv, Xt):
        med, lo, hi = Xa.median(), Xa.quantile(0.005), Xa.quantile(0.995)
        f = lambda Z: Z.fillna(med).clip(lo, hi, axis=1)
        m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000) if clf else Ridge(alpha=10))
        m.fit(f(Xa), ya)
        p = (lambda Z: m.predict_proba(f(Z))[:, 1]) if clf else (lambda Z: m.predict(f(Z)))
        return p(Xv), p(Xt)
    return run


LGB_A = dict(num_leaves=15, min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.6, reg_lambda=5)
LGB_B = dict(num_leaves=7, min_child_samples=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10)
XGB = dict(max_depth=4, subsample=0.8, colsample_bytree=0.6, min_child_weight=5, reg_lambda=5)
CB = dict(depth=6, l2_leaf_reg=5)


def models(clf, light=False, resid=False):
    ms = {
        "lgb_a": gbm("lgb", clf, LGB_A),
        "lgb_b": gbm("lgb", clf, LGB_B),
        "xgb": gbm("xgb", clf, XGB),
        "cb": gbm("cb", clf, CB),
        "lin": linear(clf),
    }
    if light:
        return {"lgb_a": ms["lgb_a"]}
    if resid:
        ms.update({"lgb_a_r": gbm("lgb", clf, LGB_A, True), "lgb_b_r": gbm("lgb", clf, LGB_B, True),
                   "xgb_r": gbm("xgb", clf, XGB, True), "cb_r": gbm("cb", clf, CB, True)})
    return ms


def blend(label, oof, tst, y, seg):
    """Non-negative least-squares weights, fitted separately for each segment value."""
    names = list(oof)
    P, T = np.column_stack([oof[k] for k in names]), np.column_stack([tst[k] for k in names])
    po, pt = np.zeros(n), np.zeros(len(te))
    for s in np.unique(seg[:n]):
        a, b = seg[:n] == s, seg[n:] == s
        w = nnls(P[a], y[a])[0]
        if set(np.unique(y)) <= {0, 1} and w.sum() > 0:
            w = w / w.sum()                     # probabilities stay in [0, 1]; AUC is unaffected by the scale
        po[a], pt[b] = P[a] @ w, T[b] @ w
        tag = f"seg {s} " if len(np.unique(seg)) > 1 else ""
        print(f"[{label}] {tag}weights {{{', '.join(f'{k}: {v:.2f}' for k, v in zip(names, w) if v > 0)}}}")
    return po, pt


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def run_stage(label, y, clf, extra, light=False, resid=False, drop=(), seg=None):
    score_fn = roc_auc_score if clf else rmse
    ms = models(clf, light, resid)
    oof = {k: np.zeros(n) for k in ms}
    tst = {k: np.zeros(len(te)) for k in ms}
    for a, v in FOLDS:
        Xa, Xv, Xt = (X.drop(columns=list(drop)) for X in fold_frames(a, v, extra))
        for k, fn in ms.items():
            pv, pt = fn(Xa, y[a], Xv, y[v], Xt)
            oof[k][v] = pv
            tst[k] += pt / N_FOLDS
    for k in ms:
        print(f"[{label}] {k:7s} CV {score_fn(y, oof[k]):.5f}", flush=True)
    if len(ms) == 1:
        k = next(iter(ms))
        return oof[k], tst[k]
    po, pt = blend(label, oof, tst, y, np.zeros(len(full), int) if seg is None else seg)
    print(f"[{label}] blend   CV {score_fn(y, po):.5f}", flush=True)
    return po, pt


def run_seed(seed):
    global SEED, FOLDS, G0
    SEED, G0 = seed, None
    FOLDS = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=seed).split(np.zeros(n), y_smk))
    print(f"\n======== seed {seed}", flush=True)
    # 0a: quick smoking model without GGT, used as a feature for GGT
    smk0_oof, smk0_tst = run_stage("Smoking-0", y_smk, True, pd.DataFrame(index=full.index), light=True)
    extra = pd.DataFrame({"smk0": np.r_[smk0_oof, smk0_tst]})
    # 0b: Gamma_GT without POC -> covers rows with no usable reading, and lets unlabelled rows inform batch offsets
    g0_oof, g0_tst = run_stage("GammaGT-noPOC", y_log, False, extra, drop=POC_COLS)
    G0 = np.r_[g0_oof, g0_tst]
    # 1: Gamma_GT (log1p), blended separately for POC missing / floored / normal rows
    extra["ggt0"] = G0
    ggt_oof, ggt_tst = run_stage("GammaGT", y_log, False, extra, resid=True, seg=SEG)
    # 2: Smoking with predicted GGT (OOF on train, fold-average on test — never the true value)
    smk_oof, smk_tst = run_stage("Smoking", y_smk, True, pd.DataFrame({"ggt_pred": np.r_[ggt_oof, ggt_tst]}))
    auc, r = roc_auc_score(y_smk, smk_oof), rmsle(tr[T_GGT].values, np.expm1(ggt_oof))
    print(f"seed {seed}: CV score {comp_score(auc, r):.4f} | AUC {auc:.4f} | RMSLE {r:.4f}", flush=True)
    return smk_oof, smk_tst, ggt_oof, ggt_tst


def main():
    runs = [run_seed(s) for s in SEEDS]
    smk_oof, smk_tst, ggt_oof, ggt_tst = (np.mean(x, axis=0) for x in zip(*runs))

    auc = roc_auc_score(y_smk, smk_oof)
    r = rmsle(tr[T_GGT].values, np.expm1(ggt_oof))
    score = comp_score(auc, r)
    print(f"\nCV score {score:.4f} | AUC {auc:.4f} | RMSLE {r:.4f}   [seeds={SEEDS} fast={FAST}]")

    sub = pd.DataFrame({ID: te[ID].values, T_SMK: smk_tst, T_GGT: np.clip(np.expm1(ggt_tst), 1, 1000)})
    assert len(sub) == 6399 and sub[ID].is_unique and (sub[ID].values == ss[ID].values).all()
    assert np.isfinite(sub[[T_SMK, T_GGT]].to_numpy()).all() and sub[T_SMK].nunique() > 1
    sub.to_csv("submission.csv", index=False)
    print("saved submission.csv", sub.shape)


if __name__ == "__main__":
    main()
