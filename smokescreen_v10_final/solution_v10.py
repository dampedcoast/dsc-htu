"""SMOKESCREEN v10 — v9 + all-label rapid-test calibration for validation/test rows + employer offset for Smoking.

v10 additions (single LightGBM, 5 folds x 3 seeds, nested CV 0.86445 -> 0.86496; each change wins on every seed):
  --loo-cols poc_cal ggt_bayes   Validation and test rows get their POC batch offsets from EVERY training label except
                                 their own (a test row sees all 9,002 labels at submission time; before, it saw only the
                                 training fold's). Training rows keep their inner-fold features. Only the rapid-test columns
                                 use this: the Bayesian posterior is precision-weighted, so sharper offsets help it directly,
                                 whereas the Smoking trees mis-weight sharper employer features (all columns: AUC -0.00015).
                                 Gamma_GT RMSLE 0.11454 -> 0.11429.
  --smk-offset 0.7               Smoking boosters (LightGBM, XGBoost, CatBoost) start from 0.7 x the employer's smoking logit
                                 instead of only seeing it as a feature: shallow trees approximate a smooth per-employer shift
                                 poorly. AUC 0.97806 -> 0.97832 (scale 1.0: +0.00022, 1.4: -0.00013).

--- v8 / v9 notes ---
SMOKESCREEN v8 — v6/v7 pipeline + transductive workplace effects + Bayesian POC calibration.

score = 0.5*(2*AUC-1) + 0.5*(1 - RMSLE/0.5041)

What is new compared with solution.py / model_v7 (each measured with the same folds, 3 seeds, single LightGBM):
  1. Workplace effects from ALL rows, not only the labelled ones (+0.0022).
     Workplace smoking rates have a true between-employer sd of ~0.31 and workplace log-GGT means ~0.29, but the old
     target encoding only saw ~13 labelled rows per workplace. Test/validation rows of the same employer carry the same
     information through their features: a calibrated POC reading is almost the GGT itself, and a light logistic model
     gives a good soft smoking label. We pool labels (fit rows) + these estimates (every other row, never the row itself)
     and use the residual against a feature-only baseline, so the encoding measures the employer, not its workforce mix.
  2. Explicit Bayesian GGT for rows with a POC reading (+0.0018).
     log POC = log GGT + batch offset + N(0, 0.0915^2), rounded to an integer, floored at 3. The prior is the no-POC
     model (sd = its own OOF RMSE). Batch offsets pool labelled rows and unlabelled rows (weighted by their larger
     uncertainty); rounding variance grows for small readings; floor rows get a truncated-normal posterior mean.
     The residual GBMs then start from this posterior instead of the raw calibrated reading.
  3. Multi-family ensemble (LightGBM x2, XGBoost x2, CatBoost x2, linear) blended per segment with NNLS
     (Gamma_GT: no POC / floor / normal POC; Smoking: rank NNLS). Blend weights are checked with nested CV.

Cleaning (unchanged from v6 — verified): centre E urine creatinine umol/L -> mg/dL (/88.4); eyesight 9.9 = blind code;
LDL dropped (computed from the other lipids); cotinine/EtG divided by creatinine; POC batch / cotinine plate offsets
in-fold. Optional (--tg-from-ldl): recover missing Triglyceride from LDL (neutral in CV, off by default).

v9 additions (all measured on the same folds/seeds): --all-ties (data-driven employer shrinkage, exact interval
posterior, covariate-adjusted creatinine, TG recovered from LDL, test rows in cotinine plate offsets: each a tie),
--pseudo 1.0 (no-POC model also trained on test rows whose GGT is nearly known from their rapid test: +0.0002),
--tuned (Optuna-retuned LightGBM, checked on an unseen seed), --folds 10.
Leakage check: rebuilding the no-POC prior fully inside each fold changes the CV score by -0.00002.

Usage: python solution_v10.py [--fast] [--seeds 42 7 2026] [--folds 5] [--out submissions/sub_v10.csv]
Full v10 run (~50 min):
  python solution_v10.py --all-ties --pseudo 1.0 --tuned smokescreen_v9/tuned_v9.json --folds 10 --loo-cols poc_cal ggt_bayes --smk-offset 0.7 --out submissions/sub_v10.csv
"""
import argparse
import json
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostClassifier, CatBoostRegressor, Pool
from scipy.optimize import nnls
from sklearn.cluster import KMeans
from scipy.special import expit, logit
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

ap = argparse.ArgumentParser()
ap.add_argument("--fast", action="store_true")
ap.add_argument("--seeds", type=int, nargs="+")
ap.add_argument("--folds", type=int, default=5)
ap.add_argument("--tg-from-ldl", action="store_true")
ap.add_argument("--eb-k", action="store_true", help="estimate employer shrinkage from the data (GLMM-style) instead of k=10/3")
ap.add_argument("--exact-post", action="store_true", help="exact interval likelihood for the integer POC reading (grid posterior)")
ap.add_argument("--cas", action="store_true", help="covariate-adjusted creatinine standardization (O'Brien et al. 2016)")
ap.add_argument("--cot-unl", action="store_true", help="cotinine plate offsets also from unlabelled rows (soft labels from a model without cotinine)")
ap.add_argument("--pseudo", type=float, default=0.0, help="weight of pseudo-labelled test rows (GGT posterior from their rapid test) in the no-POC model")
ap.add_argument("--tuned", default=None, help="JSON of retuned LightGBM params per sub-task ({task: {params: {...}}})")
ap.add_argument("--all-ties", action="store_true", help="turn on every option that tested as a tie: --eb-k --exact-post --cas --tg-from-ldl --cot-unl")
ap.add_argument("--loo-cols", nargs="+", default=None, help="v10: these group features for validation/test rows use every training label except the row's own")
ap.add_argument("--smk-offset", type=float, default=0.0, help="v10: Smoking boosters start from this x the employer smoking logit (0 = off)")
ap.add_argument("--sex-feat", action="store_true", help="v10: label-free hidden-sex group (KMeans k=2 on height, hemoglobin, creatinine, weight) as two extra features")
ap.add_argument("--out", default="submissions/sub_v10.csv")
ARGS = ap.parse_args()
if ARGS.all_ties:
    ARGS.eb_k = ARGS.exact_post = ARGS.cas = ARGS.tg_from_ldl = ARGS.cot_unl = True
FAST = ARGS.fast
SEEDS = ARGS.seeds or ([42] if FAST else [42, 7, 2026])
K = ARGS.folds
LR = 0.08 if FAST else 0.03
N_EST = 5000
ROOT = Path(__file__).resolve().parent
T0 = time.time()

ID, T_SMK, T_GGT = "ID", "Smoking", "Gamma_GT"
tr = pd.read_csv(ROOT / "train.csv")
te = pd.read_csv(ROOT / "test.csv")
ss = pd.read_csv(ROOT / "sample_submission.csv")
assert (ss[ID].values == te[ID].values).all() and len(te) == 6399
n, n_te = len(tr), len(te)
y_smk = tr[T_SMK].values.astype(float)
y_log = np.log1p(tr[T_GGT].values)
POC_FLOOR = 3
S_POC = 0.0915            # within-batch sd of log POC - log GGT (measured; flat over GGT level, centre, quarter)
K0_OFF = 1 / 0.86 ** 2    # prior precision of a batch offset (offsets have sd ~0.86)
SMOOTH = dict(wp=10, poc=0.5, cot=5, wp_all=3)


def rmsle(y_true, y_pred):
    y_pred = np.clip(y_pred, 1, 1000)
    return float(np.sqrt(np.mean((np.log1p(y_pred) - np.log1p(y_true)) ** 2)))


def comp_score(auc, r):
    return 0.5 * (2 * auc - 1) + 0.5 * (1 - r / 0.5041)


def log(*a):
    print(f"[{(time.time() - T0) / 60:5.1f}m]", *a, flush=True)


# ---------------------------------------------------------------- cleaning + label-free features
def clean(df):
    d = df.copy()
    d["Visit_Quarter"] = d["Visit_Quarter"].str[1:].astype(int)
    d["Screening_Center"] = d["Screening_Center"].map(lambda c: ord(c) - 65)
    d["Urine_Creatinine"] = np.where(d["Screening_Center"] == 4, d["Urine_Creatinine"] / 88.4, d["Urine_Creatinine"])
    for c in ["Eyesight_L", "Eyesight_R"]:
        d[c + "_blind"] = (d[c] > 5).astype(float)
        d[c] = d[c].mask(d[c] > 5)
    if ARGS.tg_from_ldl:
        rec = 5 * (d.Cholesterol_Total - d.HDL - d.LDL)
        d["Triglyceride"] = d.Triglyceride.fillna(rec.clip(lower=10))
    d = d.drop(columns=["LDL"])
    d["poc_log"] = np.log(d["POC_GGT"])
    d["poc_floor"] = (d["POC_GGT"] <= POC_FLOOR).astype(float).where(d["POC_GGT"].notna())
    d["poc_batch_n"] = d.groupby("POC_Batch")["POC_GGT"].transform("count")
    d["poc_bc"] = d["poc_log"] - d.groupby("POC_Batch")["poc_log"].transform("mean")
    d["cot_cr"] = np.log(d["Urine_Cotinine_ng_mL"] / d["Urine_Creatinine"])
    d["etg_cr"] = np.log(d["Urine_EtG_ng_mL"] / d["Urine_Creatinine"])
    if ARGS.cas:   # divide by observed / expected creatinine, expected from body build (label-free)
        B = ["Age", "BMI", "Height_cm", "Weight_kg", "Serum_Creatinine", "Hemoglobin", "Waist_cm"]
        Xb = d[B].fillna(d[B].median())
        lcr = np.log(d["Urine_Creatinine"]); m = lcr.notna()
        lc_hat = Ridge(alpha=1e-6).fit(Xb[m], lcr[m]).predict(Xb)
        d["cot_cr"] += lc_hat; d["etg_cr"] += lc_hat
    for c in ["cot_cr", "etg_cr"]:
        d[c + "_pc"] = d[c] - d.groupby("Urine_Plate")[c].transform("median")
    e = 1e-6
    d["tg_hdl"] = d.Triglyceride / (d.HDL + e)
    d["nonhdl"] = d.Cholesterol_Total - d.HDL
    d["ast_alt"] = d.AST / (d.ALT + e)
    d["waist_height"] = d.Waist_cm / d.Height_cm
    d["pulse_pressure"] = d.BP_Systolic - d.BP_Diastolic
    d["hb_height"] = d.Hemoglobin * d.Height_cm
    if ARGS.sex_feat:   # label-free, fitted on every row (train + test): two clusters ~ sex; plus signed distance margin
        cols = ["Height_cm", "Hemoglobin", "Serum_Creatinine", "Weight_kg"]
        med, sd = d[cols].median(), d[cols].std()
        Z = ((d[cols].fillna(med) - med) / sd).values
        km = KMeans(2, n_init=10, random_state=0).fit(Z)
        dist = km.transform(Z)
        big = int(np.argmax(km.cluster_centers_[:, 0]))          # cluster 1 = the taller one, so the label is stable
        d["sex_cl"] = (km.labels_ == big).astype(float)
        d["sex_m"] = dist[:, 1 - big] - dist[:, big]
    return d.replace([np.inf, -np.inf], np.nan)


full = clean(pd.concat([tr.drop(columns=[T_SMK, T_GGT]), te], ignore_index=True))
N = len(full)
GROUPS = full[["Workplace_ID", "POC_Batch", "Urine_Plate"]]
BASE = full.drop(columns=[ID, "Workplace_ID", "POC_Batch", "Urine_Plate"])
TEST_IDX = np.arange(n, N)
POC_COLS = ["POC_GGT", "poc_log", "poc_floor", "poc_batch_n", "poc_bc", "poc_cal", "ggt_bayes"]
ysm_all = np.r_[y_smk, np.full(n_te, np.nan)]
ylg_all = np.r_[y_log, np.full(n_te, np.nan)]
gl_all = np.log(np.expm1(ylg_all))
poc_all = full["poc_log"].values
P_RAW = full["POC_GGT"].values
floor_all = full["poc_floor"].values == 1
has_poc = ~np.isnan(poc_all) & ~floor_all
WP_CODES = pd.factorize(GROUPS["Workplace_ID"].values)[0]
NWP = WP_CODES.max() + 1
B_CODES = pd.factorize(GROUPS["POC_Batch"].fillna(-1).values)[0]
PL_CODES = pd.factorize(GROUPS["Urine_Plate"].fillna(-1).values)[0]
NPL = PL_CODES.max() + 1
SEG = np.select([np.isnan(poc_all), floor_all], [0, 1], 2)          # 0 no POC, 1 floor, 2 normal POC
SOFT_COLS = ["Hemoglobin", "Height_cm", "Weight_kg", "Triglyceride", "HDL", "Exhaled_CO_ppm", "Household_Smoke_Exposure",
             "Waist_cm", "Age", "Metabolic_Age_Gap", "Serum_Creatinine", "Dental_Caries", "Screening_Center"]
NOPOC_BASE = [c for c in BASE.columns if c not in POC_COLS]
MU = None      # log1p no-POC prediction per row of `full` (OOF for train) — set between stage A and stage B
SIG = 0.27     # sd of the no-POC prior (set to that model's OOF RMSE)


# ---------------------------------------------------------------- in-fold group features
def shrunk_offset(key, d, fit, prior, k, loo=False):
    g = pd.DataFrame({"k": key[fit], "d": d[fit]}).dropna().groupby("k")["d"].agg(["sum", "count"])
    s = key.map(g["sum"]).fillna(0).values
    c = key.map(g["count"]).fillna(0).values
    if loo:   # remove each labelled row's own contribution
        own = fit & ~np.isnan(d)
        s, c = s - np.where(own, d, 0.0), c - own
    return (s + k * prior) / (c + k)


def eb_k(key, vals, fit):
    """Pseudo-count k = within-group variance / between-group variance (method of moments, Gaussian GLMM)."""
    g = pd.DataFrame({"k": key[fit], "v": vals[fit]}).dropna().groupby("k")["v"]
    nn, mm, vv = g.count(), g.mean(), g.var()
    s2 = np.nansum((nn - 1) * vv) / max(np.sum(nn - 1), 1)
    tau2 = max(np.var(mm) - np.mean(s2 / nn), 1e-6)
    return float(s2 / tau2)


def wp_loo_mean(vals, rows, k):
    """Workplace mean of vals (NaN = no information) over all rows except the target row itself, shrunk to 0."""
    ok = ~np.isnan(vals)
    v = np.where(ok, vals, 0.0)
    S = np.bincount(WP_CODES, v, NWP); C = np.bincount(WP_CODES, ok.astype(float), NWP)
    return (S[WP_CODES[rows]] - v[rows]) / (C[WP_CODES[rows]] - ok[rows] + k)


def bayes_post(fit, rows, loo=False):
    """Posterior mean of log1p(GGT): no-POC prior N(mu, SIG^2) x POC reading (batch offset, rounding, floor)."""
    mu = np.log(np.expm1(MU))
    vr = (1.0 / np.maximum(np.nan_to_num(P_RAW, nan=1), 1)) ** 2 / 12          # integer rounding, log scale
    wl = np.where(fit & has_poc, 1 / (S_POC ** 2 + vr), 0.0)
    wu = np.where(~fit & has_poc, 1 / (S_POC ** 2 + vr + SIG ** 2), 0.0)
    dl = np.where(fit & has_poc, poc_all - gl_all, 0.0)
    du = np.where(~fit & has_poc, poc_all - mu, 0.0)
    nb = B_CODES.max() + 1
    SW = np.bincount(B_CODES, wl * dl + wu * du, nb); W = np.bincount(B_CODES, wl + wu, nb)
    sw, w = SW[B_CODES] - wu * du, W[B_CODES] - wu                            # never the row's own reading
    if loo:
        sw, w = sw - wl * dl, w - wl
    off, voff = sw / (w + K0_OFF), 1 / (w + K0_OFF)
    m, vm = poc_all - off, S_POC ** 2 + vr + voff
    pv = 1 / (1 / SIG ** 2 + 1 / vm)
    post = pv * (mu / SIG ** 2 + m / vm)
    ub = np.log(POC_FLOOR + 0.5) - off                                         # floor: true reading < 3.5
    sd = np.sqrt(SIG ** 2 + S_POC ** 2 + voff)
    z = (ub - mu) / sd
    pf = mu - (SIG ** 2 / sd) * norm.pdf(z) / np.maximum(norm.cdf(z), 1e-12)
    post = np.where(floor_all, pf, np.where(has_poc, post, mu))
    res = np.log1p(np.exp(post))
    if ARGS.exact_post:
        idx = rows[~np.isnan(P_RAW[rows])]
        res = res.copy()
        res[idx] = exact_post(mu[idx], off[idx], voff[idx], P_RAW[idx])
    return res[rows]


def exact_post(mu, off, voff, r, s_pure=0.085, chunk=2000):
    """E[log1p(GGT)] on a grid: prior N(mu, SIG^2) x P(reading rounds to r, or to <= 3 at the floor | GGT)."""
    out = np.empty(len(mu))
    grid = np.linspace(-6, 6, 241)[None, :]
    for i in range(0, len(mu), chunk):
        m, o, v, rr = (x[i:i + chunk, None] for x in (mu, off, voff, r))
        g = m + SIG * grid
        sm = np.sqrt(s_pure ** 2 + v)
        hi = np.log(rr + 0.5)
        lo = np.where(rr <= POC_FLOOR, -np.inf, np.log(np.maximum(rr - 0.5, 1e-9)))
        lik = norm.cdf((hi - g - o) / sm) - norm.cdf((lo - g - o) / sm)
        w = np.exp(-0.5 * grid ** 2) * lik + 1e-300
        out[i:i + chunk] = (np.log1p(np.exp(g)) * w).sum(1) / w.sum(1)
    return out


def group_feats(fit, rows, loo=False, fm=None):
    out = {}
    fm = fit if fm is None else fm      # rows the small helper models are fitted on (never the evaluated rows)
    ysm, ylg = pd.Series(ysm_all), pd.Series(ylg_all)
    wp = GROUPS["Workplace_ID"]
    m_s, m_g = np.nanmean(ysm[fit]), np.nanmean(ylg[fit])
    if ARGS.eb_k:   # employer shrinkage estimated from the fold's labels (GLMM-style) instead of fixed pseudo-counts
        k_te_s = k_all_s = eb_k(wp, ysm.values, fit)
        k_te_g = k_all_g = eb_k(wp, ylg.values, fit)
    else:
        k_te_s = k_te_g = SMOOTH["wp"]
        k_all_s = k_all_g = SMOOTH["wp_all"]
    out["wp_te_smk"] = shrunk_offset(wp, ysm.values, fit, m_s, k_te_s, loo)[rows]
    out["wp_te_ggt"] = shrunk_offset(wp, ylg.values, fit, m_g, k_te_g, loo)[rows]
    # POC batch calibration (v6)
    d = poc_all - gl_all
    d[floor_all] = np.nan
    prior = (full.groupby(GROUPS["POC_Batch"])["poc_log"].transform("mean") - np.nanmean(gl_all[fit])).values
    poc_cal = poc_all - shrunk_offset(GROUPS["POC_Batch"], d, fit, prior, SMOOTH["poc"], loo)
    out["poc_cal"] = poc_cal[rows]
    # cotinine plate calibration (v6)
    cc = full["cot_cr"].values
    mu_c = pd.Series(cc[fm]).groupby(ysm.values[fm]).mean()
    dd = cc - ysm.map(mu_c).values
    prior = (full.groupby(GROUPS["Urine_Plate"])["cot_cr"].transform("median") - np.nanmedian(cc[fit])).values
    offc = shrunk_offset(GROUPS["Urine_Plate"], dd, fit, prior, SMOOTH["cot"], loo)
    if ARGS.cot_unl:   # unlabelled rows vote too: residual from their expected class mean, down-weighted by label uncertainty
        Xn = BASE[SOFT_COLS]; Xn = Xn.fillna(Xn[fit].median())
        pn = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xn[fm], ysm_all[fm]).predict_proba(Xn)[:, 1]
        m0, m1 = mu_c.get(0.0), mu_c.get(1.0); dlt = m1 - m0; s2 = 0.33 ** 2
        okc = ~np.isnan(cc)
        dl = np.where(fit & okc, dd, 0.0); wl = np.where(fit & okc, 1 / s2, 0.0)
        du = np.where(~fit & okc, cc - (m0 + pn * dlt), 0.0)
        wu = np.where(~fit & okc, 1 / (s2 + dlt ** 2 * pn * (1 - pn)), 0.0)
        SW = np.bincount(PL_CODES, wl * dl + wu * du, NPL); W = np.bincount(PL_CODES, wl + wu, NPL)
        sw, w = SW[PL_CODES] - wu * du, W[PL_CODES] - wu                    # never the row's own reading
        if loo:
            sw, w = sw - wl * dl, w - wl
        k0 = SMOOTH["cot"] / s2
        offc = (sw + k0 * np.nan_to_num(prior)) / (w + k0)
    cot_cal = cc - offc
    out["cot_cal"] = cot_cal[rows]

    # NEW: transductive workplace effects
    X = BASE[SOFT_COLS].copy(); X["cot_cal"] = cot_cal; X["cot_na"] = np.isnan(cot_cal).astype(float)
    Xf = X.fillna(X[fit].median())
    p = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)).fit(Xf[fm], ysm_all[fm]).predict_proba(Xf)[:, 1]
    out["smk_soft"] = p[rows]
    est_s = np.where(fit, ysm_all, p)
    out["wp_smk_all"] = wp_loo_mean(est_s - m_s, rows, k_all_s) + m_s
    out["wp_smk_res"] = wp_loo_mean(np.where(fit, ysm_all - p, np.nan), rows, k_all_s)
    G = BASE[NOPOC_BASE].copy(); G["cot_cal"] = cot_cal
    Gf = G.fillna(G[fit].median())
    for c in G.columns:
        Gf[c + "_na"] = G[c].isna().astype(float)
    bp = make_pipeline(StandardScaler(), Ridge(alpha=10)).fit(Gf[fm], ylg_all[fm]).predict(Gf)
    est_g = np.where(fit, ylg_all, np.where(has_poc, np.log1p(np.exp(poc_cal)), np.nan))
    out["wp_ggt_all"] = wp_loo_mean(est_g - m_g, rows, k_all_g) + m_g
    out["wp_ggt_res"] = wp_loo_mean(est_g - bp, rows, k_all_g)
    out["ggt_ridge"] = bp[rows]
    if MU is not None:
        out["ggt_bayes"] = bayes_post(fit, rows, loo)
    return pd.DataFrame(out)


def fold_frames(tr_idx, va_idx, seed):
    parts = []
    for a, b in KFold(5, shuffle=True, random_state=seed).split(tr_idx):
        fit = np.zeros(N, bool); fit[tr_idx[a]] = True
        parts.append(group_feats(fit, tr_idx[b]).set_index(pd.Index(b)))
    g_tr = pd.concat(parts).sort_index().reset_index(drop=True)
    fit = np.zeros(N, bool); fit[tr_idx] = True
    rows = np.r_[va_idx, TEST_IDX]
    g_vt = group_feats(fit, rows)
    if ARGS.loo_cols:   # v10: these columns use every training label except the row's own (what a test row sees at submission)
        every = np.zeros(N, bool); every[:n] = True
        g_all = group_feats(every, rows, loo=True, fm=fit)
        g_vt = g_vt.assign(**{c: g_all[c].values for c in ARGS.loo_cols if c in g_all})
    Xtr = pd.concat([BASE.iloc[tr_idx].reset_index(drop=True), g_tr], axis=1)
    Xvt = pd.concat([BASE.iloc[rows].reset_index(drop=True), g_vt], axis=1)
    return Xtr, Xvt.iloc[: len(va_idx)].reset_index(drop=True), Xvt.iloc[len(va_idx):].reset_index(drop=True)


# ---------------------------------------------------------------- models
LGB_P = {"smk": dict(num_leaves=4, min_child_samples=77, subsample=0.603, subsample_freq=1, colsample_bytree=0.408, reg_lambda=2.31, reg_alpha=1.35),
         "poc": dict(num_leaves=4, min_child_samples=21, subsample=0.745, subsample_freq=1, colsample_bytree=0.969, reg_lambda=0.193, reg_alpha=0.203),
         "nopoc": dict(num_leaves=11, min_child_samples=93, subsample=0.584, subsample_freq=1, colsample_bytree=0.65, reg_lambda=0.529, reg_alpha=0.089)}
LGB_B = dict(num_leaves=7, max_depth=3, min_child_samples=50, subsample=0.7, subsample_freq=1, colsample_bytree=0.4, reg_lambda=10)
if ARGS.tuned:
    _tp = Path(ARGS.tuned) if Path(ARGS.tuned).is_absolute() else ROOT / ARGS.tuned   # relative to this script's folder
    for _t, _r in json.loads(_tp.read_text()).items():
        LGB_P[_t] = _r["params"]


def smk_offsets(Xa, Xv, Xt):
    """v10: scaled employer smoking logit (centred) as the boosters' starting score."""
    f = lambda Z: ARGS.smk_offset * (logit(np.clip(Z["wp_smk_all"].values, 0.01, 0.99)) - logit(np.mean(y_smk)))
    return f(Xa), f(Xv), f(Xt)


def m_lgb(params_for):
    def fit(task, Xa, ya, Xv, yv, Xt, seed, w=None):
        clf = task == "smk"
        M = lgb.LGBMClassifier if clf else lgb.LGBMRegressor
        m = M(n_estimators=N_EST, learning_rate=LR, random_state=seed, verbose=-1, n_jobs=-1, **params_for(task))
        if clf and ARGS.smk_offset:
            oa, ov, ot = smk_offsets(Xa, Xv, Xt)
            m.fit(Xa, ya, sample_weight=w, init_score=oa, eval_set=[(Xv, yv)], eval_init_score=[ov],
                  callbacks=[lgb.early_stopping(200, verbose=False)])
            return expit(m.predict(Xv, raw_score=True) + ov), expit(m.predict(Xt, raw_score=True) + ot)
        m.fit(Xa, ya, sample_weight=w, eval_set=[(Xv, yv)], callbacks=[lgb.early_stopping(200, verbose=False)])
        p = (lambda Z: m.predict_proba(Z)[:, 1]) if clf else m.predict
        return p(Xv), p(Xt)
    return fit


def m_xgb(params):
    def fit(task, Xa, ya, Xv, yv, Xt, seed, w=None):
        clf = task == "smk"
        M = xgb.XGBClassifier if clf else xgb.XGBRegressor
        m = M(n_estimators=N_EST, learning_rate=LR, random_state=seed, tree_method="hist", early_stopping_rounds=200, n_jobs=-1, **params)
        if clf and ARGS.smk_offset:
            oa, ov, ot = smk_offsets(Xa, Xv, Xt)
            m.fit(Xa, ya, sample_weight=w, base_margin=oa, eval_set=[(Xv, yv)], base_margin_eval_set=[ov], verbose=False)
            return m.predict_proba(Xv, base_margin=ov)[:, 1], m.predict_proba(Xt, base_margin=ot)[:, 1]
        m.fit(Xa, ya, sample_weight=w, eval_set=[(Xv, yv)], verbose=False)
        p = (lambda Z: m.predict_proba(Z)[:, 1]) if clf else m.predict
        return p(Xv), p(Xt)
    return fit


def m_cb(depth, l2):
    def fit(task, Xa, ya, Xv, yv, Xt, seed, w=None):
        clf = task == "smk"
        M = CatBoostClassifier if clf else CatBoostRegressor
        m = M(iterations=N_EST, learning_rate=LR * 2, depth=depth, l2_leaf_reg=l2, random_seed=seed, verbose=0,
              early_stopping_rounds=200, thread_count=-1, allow_writing_files=False, boosting_type="Plain")
        if clf and ARGS.smk_offset:
            oa, ov, ot = smk_offsets(Xa, Xv, Xt)
            m.fit(Pool(Xa, ya, weight=w, baseline=oa), eval_set=Pool(Xv, yv, baseline=ov))
            return m.predict_proba(Pool(Xv, baseline=ov))[:, 1], m.predict_proba(Pool(Xt, baseline=ot))[:, 1]
        m.fit(Xa, ya, sample_weight=w, eval_set=(Xv, yv))
        p = (lambda Z: m.predict_proba(Z)[:, 1]) if clf else m.predict
        return p(Xv), p(Xt)
    return fit


def m_lin(task, Xa, ya, Xv, yv, Xt, seed, w=None):
    med, lo, hi = Xa.median(), Xa.quantile(0.005), Xa.quantile(0.995)
    f = lambda Z: pd.concat([Z.fillna(med).clip(lo, hi, axis=1), Z.isna().astype(float).add_suffix("_na")], axis=1)
    clf = task == "smk"
    m = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=3000) if clf else Ridge(alpha=10))
    m.fit(f(Xa), ya, **({} if w is None else {m.steps[-1][0] + "__sample_weight": w}))
    p = (lambda Z: m.predict_proba(f(Z))[:, 1]) if clf else (lambda Z: m.predict(f(Z)))
    return p(Xv), p(Xt)


MODELS = {"lgb": m_lgb(lambda t: LGB_P[t]), "lgb_b": m_lgb(lambda t: LGB_B),
          "xgb_d3": m_xgb(dict(max_depth=3, subsample=0.8, colsample_bytree=0.8, min_child_weight=5, reg_lambda=2)),
          "xgb_d5": m_xgb(dict(max_depth=5, subsample=0.7, colsample_bytree=0.5, min_child_weight=10, reg_lambda=5)),
          "cb_d4": m_cb(4, 10), "cb_d6": m_cb(6, 5), "lin": m_lin}
if FAST:
    MODELS = {k: MODELS[k] for k in ["lgb", "xgb_d3", "lin"]}
TASKS = ["nopoc", "smk", "poc"]


def task_data(task, a, v, Xa, Xv, Xt):
    """Columns / target / base for one sub-task. poc = residual on the Bayesian posterior."""
    if task == "nopoc":
        c = [x for x in Xa.columns if x not in POC_COLS]
        return Xa[c], Xv[c], Xt[c], y_log[a], y_log[v], 0.0, 0.0, 0.0
    if task == "poc":
        ca, cv, ct = Xa["ggt_bayes"].values, Xv["ggt_bayes"].values, Xt["ggt_bayes"].values
        return Xa, Xv, Xt, y_log[a] - ca, y_log[v] - cv, ca, cv, ct
    return Xa, Xv, Xt, y_smk[a], y_smk[v], 0.0, 0.0, 0.0


def run_task(task, frames, seed, oof, tst):
    for name, fn in MODELS.items():
        o, t = np.zeros(n), np.zeros(n_te)
        for a, v, Xa, Xv, Xt in frames:
            xa, xv, xt, ya, yv, ca, cv, ct = task_data(task, a, v, Xa, Xv, Xt)
            w = None
            if task == "nopoc" and ARGS.pseudo > 0 and "ggt_bayes" in Xt.columns:
                # pseudo-labels: test rows with a usable rapid test, target = their Bayesian GGT posterior
                pm = (Xt["POC_GGT"] > POC_FLOOR).values
                xa = pd.concat([xa, xt[pm]], ignore_index=True)
                ya = np.r_[ya, Xt["ggt_bayes"].values[pm]]
                w = np.r_[np.ones(len(a)), np.full(pm.sum(), ARGS.pseudo)]
            pv, pt = fn(task, xa, ya, xv, yv, xt, seed, w)
            o[v] = np.ravel(pv) + cv
            t += (np.ravel(pt) + ct) / len(frames)
        oof[task][name].append(o); tst[task][name].append(t)
        sc = roc_auc_score(y_smk, o) if task == "smk" else np.sqrt(np.mean((o - y_log)[mask_for(task)] ** 2))
        log(f"seed {seed} {task:5s} {name:7s} {'AUC' if task == 'smk' else 'RMSE'} {sc:.5f}")


def mask_for(task):
    return {"smk": np.ones(n, bool), "poc": SEG[:n] > 0, "nopoc": SEG[:n] == 0}[task]


# ---------------------------------------------------------------- main loop
oof = {t: {m: [] for m in MODELS} for t in TASKS}
tst = {t: {m: [] for m in MODELS} for t in TASKS}
bay_oof, bay_tst = [], []
fold_ids = []
for seed in SEEDS:
    folds = list(StratifiedKFold(K, shuffle=True, random_state=seed).split(np.zeros(n), y_smk))
    fid = np.zeros(n, int)
    for k, (_, v) in enumerate(folds):
        fid[v] = k
    fold_ids.append(fid)
    # stage A: no-POC GGT models (their blend is the prior for the Bayesian POC posterior)
    MU = None
    frames = [(a, v, *fold_frames(a, v, seed)) for a, v in folds]
    log(f"seed {seed}: stage-A frames built")
    run_task("nopoc", frames, seed, oof, tst)
    P = np.column_stack([oof["nopoc"][m][-1] for m in MODELS]); T = np.column_stack([tst["nopoc"][m][-1] for m in MODELS])
    w = nnls(P, y_log)[0]
    mu_oof, mu_tst = P @ w, T @ w
    SIG = float(np.sqrt(np.mean((mu_oof - y_log) ** 2)))
    MU = np.r_[mu_oof, mu_tst]
    log(f"seed {seed}: no-POC prior RMSE (SIG) {SIG:.4f}")
    # stage B: frames now include ggt_bayes; Smoking + POC residual models
    frames = [(a, v, *fold_frames(a, v, seed)) for a, v in folds]
    bo = np.zeros(n); bt = np.zeros(n_te)
    for a, v, Xa, Xv, Xt in frames:
        bo[v] = Xv["ggt_bayes"].values; bt += Xt["ggt_bayes"].values / len(frames)
    bay_oof.append(bo); bay_tst.append(bt)
    log(f"seed {seed}: Bayesian posterior RMSE on POC rows {np.sqrt(np.mean((bo - y_log)[SEG[:n] > 0] ** 2)):.5f}")
    if ARGS.pseudo > 0:   # refit the no-POC models with pseudo-labelled test rows (needs the stage-B posterior)
        for m in MODELS:
            oof["nopoc"][m].pop(); tst["nopoc"][m].pop()
        run_task("nopoc", frames, seed, oof, tst)
    run_task("smk", frames, seed, oof, tst)
    run_task("poc", frames, seed, oof, tst)


# ---------------------------------------------------------------- blending (seed-averaged OOF)
avg = lambda L: np.mean(L, axis=0)
O = {t: {m: avg(oof[t][m]) for m in MODELS} for t in TASKS}
Tt = {t: {m: avg(tst[t][m]) for m in MODELS} for t in TASKS}
O["poc"]["bayes"], Tt["poc"]["bayes"] = avg(bay_oof), avg(bay_tst)
FOLD = fold_ids[0]


def ranks(x):
    return rankdata(x) / len(x)


def nnls_rank(P, y):
    w = nnls(P - P.mean(0), y - y.mean())[0]
    return w / w.sum() if w.sum() > 0 else np.ones(P.shape[1]) / P.shape[1]


def nested(fit, P, y, folds):
    out = np.zeros(len(y))
    for k in np.unique(folds):
        a, b = folds != k, folds == k
        out[b] = P[b] @ fit(P[a], y[a])
    return out


# Smoking: rank NNLS vs equal rank average (choose by nested AUC)
names_s = list(MODELS)
Ps = np.column_stack([ranks(O["smk"][m]) for m in names_s])
# test ranks: rank the test predictions within test (the blend is a ranking)
Ts = np.column_stack([ranks(Tt["smk"][m]) for m in names_s])
mean_fit = lambda P, y: np.ones(P.shape[1]) / P.shape[1]
smk_choice = {}
for nm, fn in {"rank_nnls": nnls_rank, "rank_mean": mean_fit}.items():
    smk_choice[nm] = roc_auc_score(y_smk, nested(fn, Ps, y_smk, FOLD))
best_s = max(smk_choice, key=smk_choice.get)
w_s = {"rank_nnls": nnls_rank, "rank_mean": mean_fit}[best_s](Ps, y_smk)
smk_oof, smk_tst = Ps @ w_s, Ts @ w_s
log("Smoking blend nested AUC", {k: round(v, 5) for k, v in smk_choice.items()}, "->", best_s,
    dict(zip(names_s, np.round(w_s, 3))))

# Gamma_GT: NNLS per segment (0 no POC: nopoc models; 1 floor: poc+nopoc models+bayes; 2 normal: poc models+bayes)
seg_members = {0: [("nopoc", m) for m in MODELS],
               1: [("poc", m) for m in O["poc"]] + [("nopoc", m) for m in MODELS],
               2: [("poc", m) for m in O["poc"]]}
ggt_oof, ggt_oof_nested, ggt_tst = np.zeros(n), np.zeros(n), np.zeros(n_te)
nnls_fit = lambda P, y: nnls(P, y)[0]
for s, mem in seg_members.items():
    a, b = SEG[:n] == s, SEG[n:] == s
    P = np.column_stack([O[t][m] for t, m in mem])[a]
    T = np.column_stack([Tt[t][m] for t, m in mem])[b]
    w = nnls_fit(P, y_log[a])
    ggt_oof[a], ggt_tst[b] = P @ w, T @ w
    ggt_oof_nested[a] = nested(nnls_fit, P, y_log[a], FOLD[a])
    log(f"GGT seg {s} ({a.sum()} train / {b.sum()} test) RMSE in-sample {np.sqrt(np.mean((P @ w - y_log[a]) ** 2)):.5f} "
        f"nested {np.sqrt(np.mean((ggt_oof_nested[a] - y_log[a]) ** 2)):.5f}",
        {f"{t}:{m}": round(x, 3) for (t, m), x in zip(mem, w) if x > 0})

# ---------------------------------------------------------------- report + submission
auc = roc_auc_score(y_smk, smk_oof); auc_n = smk_choice[best_s]
r = rmsle(tr[T_GGT].values, np.expm1(ggt_oof)); r_n = rmsle(tr[T_GGT].values, np.expm1(ggt_oof_nested))
single = comp_score(roc_auc_score(y_smk, O["smk"]["lgb"]),
                    rmsle(tr[T_GGT].values, np.expm1(np.where(SEG[:n] == 0, O["nopoc"]["lgb"], O["poc"]["lgb"]))))
log(f"single LightGBM CV score {single:.5f}")
log(f"BLEND CV score in-sample {comp_score(auc, r):.5f} (AUC {auc:.5f}, RMSLE {r:.5f}) | "
    f"nested {comp_score(auc_n, r_n):.5f} (AUC {auc_n:.5f}, RMSLE {r_n:.5f})  [seeds {SEEDS}, {K} folds, fast={FAST}]")

sub = pd.DataFrame({ID: te[ID].values, T_SMK: smk_tst, T_GGT: np.clip(np.expm1(ggt_tst), 1, 1000)})
assert len(sub) == 6399 and sub[ID].is_unique and (sub[ID].values == ss[ID].values).all()
assert np.isfinite(sub[[T_SMK, T_GGT]].to_numpy()).all() and sub[T_SMK].nunique() > 1
out = ROOT / ARGS.out
out.parent.mkdir(parents=True, exist_ok=True)
sub.to_csv(out, index=False)
np.savez_compressed(out.with_suffix(".oof.npz"), smk_oof=smk_oof, ggt_oof=ggt_oof, smk_tst=smk_tst, ggt_tst=ggt_tst)
log("saved", out, sub.shape)
