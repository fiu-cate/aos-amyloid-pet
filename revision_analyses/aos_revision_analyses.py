"""
AOS revision analyses (Frontiers in Aging Neuroscience, manuscript 2062997)

Runs every new analysis requested by Reviewers 1 and 2, on the ORIGINAL
visual-read labels (Visual_Read_1). It reuses the selection logic of
region_ranker.ipynb (same skewness formula, LinearSVC C=100, in-sample
training accuracy, first-max tie-breaking, smallest network among tied peaks).

Run it on the machine that holds the 1Florida ADRC data. It writes only
aggregate results (no IDs, no participant-level rows) to ./revision_results/.
Send back revision_results/summary.md (and the PNG figures if you want them
redrawn); nothing participant-level needs to leave your machine.

Usage
    python aos_revision_analyses.py            # full run (about 15-40 min)
    python aos_revision_analyses.py --quick    # 1 repeat, no sensitivity runs (smoke test)

Before running, fill in the CONFIG block below. Columns set to None are
skipped and reported as "not run" in the summary.
"""
import argparse
import os
import sys
import time
import warnings

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

warnings.filterwarnings("ignore")

# =====================================================================
# CONFIG  (edit these)
# =====================================================================
# ORIGINAL (pre-audit) files. The "_new" files hold the relabelled (audited) reads and are used
# only to count the relabels. The reproduction check below confirms the right file was used.
MOMENTS_CSV = "2_modular_wide.csv"               # pre-audit moments file
MERGED_CSV = "4_Merged_All_NWSI_Data.csv"        # clinical/biomarker columns are taken from here
AUDIT_MOMENTS_CSV = "2_modular_wide_new.csv"     # audited labels; set to None to skip
MERGE_ON = ["Subject_ID", "PETDate"]             # keys shared by both files
TARGET_COL = "Visual_Read_1"                     # ORIGINAL labels (audit removed)
POSITIVE_LABEL = "Positive"
SUBJECT_COL = "Subject_ID"
PET_DATE_COL = "PETDate"

CENTILOID_COL = "suvr_comb_wc_Centiloid"   # whole-cerebellum global Centiloid
PTAU_COL = "PTAU_217_CONCNTRTN"             # plasma pTau217, pg/mL
CENTILOID_FIXED_CUTOFF = 25.0

# Optional columns (cohort table, atrophy adjustment). None = skip.
AGE_COL = "NACCAGE"
SEX_COL = "SEX"                 # NACC: 1 = male, 2 = female
EDUC_COL = "EDUC"
RACE_COL = "NACCNIHR"           # NACC derived NIH race
HISPANIC_COL = "HISPANIC"       # NACC: 0 = no, 1 = yes
APOE_E4_COL = "COMBINED_NE4S"   # number of e4 alleles, NCRAD + 1FL combined (9 = missing)
DIAGNOSIS_COL = "NACCUDSD"      # NACC: 1 normal, 2 impaired-not-MCI, 3 MCI, 4 dementia
MEAN_THICKNESS_COL = ["aparc_t_lh_MeanThickness_thickness", "aparc_t_rh_MeanThickness_thickness"]  # averaged
HIPPO_VOL_COL = ["hippo_left_Whole_hippocampus", "hippo_right_Whole_hippocampus"]                  # summed
ICV_COL = "eTIV"
BLOOD_DATE_COL = "DRAW_DATE"    # plasma draw date, for the blood-PET interval
SCANNER_COL = "PET_MNFCTR"      # PET manufacturer
SITE_COL = "FL_SITE"            # 1 Mount Sinai, 2 University of Miami, 3 University of Florida
SECOND_READ_COL = None          # Visual_Read_2 is a placeholder for a future second reader; not used
AUDIT_LABEL_COL = None          # filled automatically from AUDIT_MOMENTS_CSV

# The 46-region network reported in the submitted manuscript (region_results.txt)
AOS46 = [7, 8, 1028, 10, 16, 28, 41, 47, 49, 60, 77, 2027, 2028, 2033, 2002, 2026,
         2006, 2007, 2008, 2009, 2012, 2014, 2015, 2018, 2019, 1001, 1002, 1003,
         2024, 1005, 1006, 1007, 1008, 1009, 1010, 1012, 1013, 1014, 1015, 1016,
         1017, 1018, 1019, 1020, 1022, 1023]

MISSINGNESS_TOLERANCE = 0.90
SVM_C = 100
N_FOLDS, N_REPEATS = 5, 3
BOOTSTRAP_REPS = 2000
GRAY_ZONE = (10.0, 30.0)
DOUBLE_CUTOFF = (11.0, 26.0)    # negative < 11, positive > 26 CL (Reviewer 1)
N_JOBS = -1
OUT_DIR = "revision_results"

# FreeSurfer aseg/aparc names for the labels that can appear
FS_NAMES = {
    2: "Left-Cerebral-White-Matter", 3: "Left-Cerebral-Cortex (aseg label)", 29: "Left-undetermined",
    42: "Right-Cerebral-Cortex (aseg label)", 4: "Left-Lateral-Ventricle", 5: "Left-Inf-Lat-Vent",
    7: "Left-Cerebellum-White-Matter", 8: "Left-Cerebellum-Cortex", 10: "Left-Thalamus",
    11: "Left-Caudate", 12: "Left-Putamen", 13: "Left-Pallidum", 14: "3rd-Ventricle",
    15: "4th-Ventricle", 16: "Brain-Stem", 17: "Left-Hippocampus", 18: "Left-Amygdala",
    24: "CSF", 26: "Left-Accumbens", 28: "Left-VentralDC", 30: "Left-vessel",
    31: "Left-choroid-plexus", 41: "Right-Cerebral-White-Matter", 43: "Right-Lateral-Ventricle",
    44: "Right-Inf-Lat-Vent", 46: "Right-Cerebellum-White-Matter", 47: "Right-Cerebellum-Cortex",
    49: "Right-Thalamus", 50: "Right-Caudate", 51: "Right-Putamen", 52: "Right-Pallidum",
    53: "Right-Hippocampus", 54: "Right-Amygdala", 58: "Right-Accumbens", 60: "Right-VentralDC",
    62: "Right-vessel", 63: "Right-choroid-plexus", 72: "5th-Ventricle",
    77: "WM-hypointensities", 80: "non-WM-hypointensities", 85: "Optic-Chiasm",
    251: "CC_Posterior", 252: "CC_Mid_Posterior", 253: "CC_Central", 254: "CC_Mid_Anterior",
    255: "CC_Anterior",
}
_CTX = ["unknown", "bankssts", "caudalanteriorcingulate", "caudalmiddlefrontal", "corpuscallosum",
        "cuneus", "entorhinal", "fusiform", "inferiorparietal", "inferiortemporal",
        "isthmuscingulate", "lateraloccipital", "lateralorbitofrontal", "lingual",
        "medialorbitofrontal", "middletemporal", "parahippocampal", "paracentral",
        "parsopercularis", "parsorbitalis", "parstriangularis", "pericalcarine", "postcentral",
        "posteriorcingulate", "precentral", "precuneus", "rostralanteriorcingulate",
        "rostralmiddlefrontal", "superiorfrontal", "superiorparietal", "superiortemporal",
        "supramarginal", "frontalpole", "temporalpole", "transversetemporal", "insula"]
for _i, _n in enumerate(_CTX):
    FS_NAMES[1000 + _i] = f"ctx-lh-{_n}"
    FS_NAMES[2000 + _i] = f"ctx-rh-{_n}"


def region_class(r):
    if 1000 <= r < 3000 or r in (3, 42):
        return "cortical"
    if r in (2, 41, 7, 46, 77, 251, 252, 253, 254, 255):
        return "white matter"
    if r in (8, 47):
        return "cerebellar cortex"
    if r == 16:
        return "brainstem"
    if r in (4, 5, 14, 15, 24, 29, 43, 44, 72, 30, 31, 62, 63, 85, 80):
        return "CSF/vascular/other"
    return "subcortical grey"


def name(r):
    return FS_NAMES.get(r, f"label-{r}")


# =====================================================================
# Data loading (identical filtering to the notebooks)
# =====================================================================
def filter_dataset_for_pipeline(df):
    if "SPM" in df.columns:
        df = df[~df["SPM"].astype(str).str.contains("SPM", case=False, na=False)].copy()
    elif "Key" in df.columns:
        df = df[~df["Key"].astype(str).str.contains("SPM", case=False, na=False)].copy()
    else:
        df = df.copy()
    df["MRIDate"] = pd.to_datetime(df["MRIDate"])
    df["PETDate"] = pd.to_datetime(df["PETDate"])
    df["_dd"] = (df["PETDate"] - df["MRIDate"]).abs()
    idx = df.groupby([SUBJECT_COL, "PETDate"])["_dd"].idxmin()
    return df.loc[idx].drop(columns=["_dd"])


def _flat(cols):
    out = []
    for c in cols:
        if isinstance(c, (list, tuple)):
            out += list(c)
        elif c:
            out.append(c)
    return out


def load():
    global MEAN_THICKNESS_COL, HIPPO_VOL_COL, AUDIT_LABEL_COL
    m = pd.read_csv(MOMENTS_CSV, low_memory=False).dropna(subset=[TARGET_COL])
    m = filter_dataset_for_pipeline(m).reset_index(drop=True)
    extra = []
    for c in _flat([CENTILOID_COL, PTAU_COL, AGE_COL, SEX_COL, EDUC_COL, RACE_COL, HISPANIC_COL,
                    APOE_E4_COL, DIAGNOSIS_COL, MEAN_THICKNESS_COL, HIPPO_VOL_COL, ICV_COL,
                    BLOOD_DATE_COL, SCANNER_COL, SITE_COL, SECOND_READ_COL, "PET_RES_I", "PET_RES_J",
                    "PET_RES_K", "PET_TRACER"]):
        if c and c not in m.columns:
            extra.append(c)
    if extra and MERGED_CSV and os.path.exists(MERGED_CSV):
        g = pd.read_csv(MERGED_CSV, low_memory=False)
        g = g[[c for c in MERGE_ON + extra if c in g.columns]].copy()
        if PET_DATE_COL in g.columns:
            g[PET_DATE_COL] = pd.to_datetime(g[PET_DATE_COL])
        g = g.drop_duplicates(subset=MERGE_ON)
        m = m.merge(g, on=MERGE_ON, how="left")
    # derived covariates
    if isinstance(MEAN_THICKNESS_COL, (list, tuple)) and all(c in m for c in MEAN_THICKNESS_COL):
        m["_mean_thickness"] = m[list(MEAN_THICKNESS_COL)].apply(pd.to_numeric, errors="coerce").mean(axis=1)
        MEAN_THICKNESS_COL = "_mean_thickness"
    if isinstance(HIPPO_VOL_COL, (list, tuple)) and all(c in m for c in HIPPO_VOL_COL):
        m["_hippo_total"] = m[list(HIPPO_VOL_COL)].apply(pd.to_numeric, errors="coerce").sum(axis=1, min_count=2)
        HIPPO_VOL_COL = "_hippo_total"
    if EDUC_COL in m:
        m[EDUC_COL] = pd.to_numeric(m[EDUC_COL], errors="coerce").where(lambda v: v < 90)
    # audited labels from the _new file, only to count relabels
    if AUDIT_MOMENTS_CSV and os.path.exists(AUDIT_MOMENTS_CSV):
        a = pd.read_csv(AUDIT_MOMENTS_CSV, low_memory=False, usecols=lambda c: c in set(MERGE_ON + [TARGET_COL, "Key", "SPM", "MRIDate"]))
        a = filter_dataset_for_pipeline(a.dropna(subset=[TARGET_COL]))[MERGE_ON + [TARGET_COL]]
        a = a.rename(columns={TARGET_COL: "_audit_label"}).drop_duplicates(subset=MERGE_ON)
        m = m.merge(a, on=MERGE_ON, how="left")
        AUDIT_LABEL_COL = "_audit_label"
    return m


def build_moments(df):
    """Same region set and SAME ITERATION ORDER as region_ranker.ipynb (set of ints)."""
    ids = set()
    for col in df.columns:
        if col.startswith("Reg_") and col.endswith("_S0"):
            ids.add(int(col.split("_")[1]))
    n = len(df)
    thr = int(n * MISSINGNESS_TOLERANCE)
    valid, failed = [], []
    S = {k: {} for k in range(4)}
    for r in ids:  # set iteration order, as in the original code
        s0 = df.get(f"Reg_{r}_S0", pd.Series(0, index=df.index)).fillna(0).values
        present = int(np.sum(s0 > 0))
        if present >= thr:
            valid.append(r)
            for k in range(4):
                S[k][r] = df.get(f"Reg_{r}_S{k}", pd.Series(0, index=df.index)).fillna(0).values.astype(np.float64)
        else:
            failed.append((r, present))
    return valid, failed, S, thr


def stack(S, regions):
    return [np.vstack([S[k][r] for r in regions]) for k in range(4)]  # each (R, n)


def skew_from_sums(s0, s1, s2, s3):
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(s0 > 0, s1 / s0, 0)
        var = np.maximum(np.where(s0 > 0, s2 / s0 - mean ** 2, 0), 0)
        std = np.sqrt(var)
        sk = (s3 / s0 - 3 * mean * (s2 / s0) + 2 * mean ** 3) / std ** 3
    sk[~(std > 1e-6)] = np.nan
    return sk


def skew_of(S, regions, idx=None):
    a = [np.sum(np.vstack([S[k][r] for r in regions]), axis=0) for k in range(4)]
    sk = skew_from_sums(*a)
    return sk if idx is None else sk[idx]


# =====================================================================
# Greedy backward elimination (faithful to region_ranker.ipynb)
# =====================================================================
def _acc_1d(x, y, C=SVM_C, cw=None):
    ok = ~np.isnan(x)
    if ok.sum() < 20 or len(np.unique(y[ok])) < 2:
        return 0.0
    X = StandardScaler().fit_transform(x[ok].reshape(-1, 1))
    clf = LinearSVC(C=C, dual=False, random_state=42, class_weight=cw).fit(X, y[ok])
    return float(np.mean(clf.predict(X) == y[ok]))


def greedy_select(S, regions, y, idx, C=SVM_C, cw=None, order=None, return_history=False):
    """Backward elimination on rows `idx`. Ties: first candidate in list order (as original)."""
    cur = list(regions if order is None else order)
    M = [np.vstack([S[k][r][idx] for r in cur]) for k in range(4)]
    tot = [m.sum(axis=0) for m in M]
    yy = y[idx]
    base = _acc_1d(skew_from_sums(*tot), yy, C, cw)
    hist, ties = [], 0
    alive = np.ones(len(cur), bool)
    while alive.sum() > 1:
        cand = np.where(alive)[0]
        accs = np.empty(len(cand))
        for j, c in enumerate(cand):
            sk = skew_from_sums(*[tot[k] - M[k][c] for k in range(4)])
            accs[j] = _acc_1d(sk, yy, C, cw)
        best = accs.max()
        ties += int(np.sum(accs == best) > 1)
        c = cand[int(np.argmax(accs))]  # first max, like Python max() in the original
        alive[c] = False
        tot = [tot[k] - M[k][c] for k in range(4)]
        hist.append((int(alive.sum()), best, [cur[i] for i in np.where(alive)[0]]))
    mx = max(h[1] for h in hist)
    tied = sorted([h for h in hist if round(h[1], 4) == round(mx, 4)], key=lambda h: h[0])
    out = dict(regions=tied[0][2], acc=tied[0][1], size=tied[0][0], baseline=base,
               n_tie_steps=ties)
    if return_history:
        out["history"] = hist
    return out


# =====================================================================
# Statistics helpers
# =====================================================================
def _midrank(x):
    J = np.argsort(x)
    Z = x[J]
    N = len(x)
    T = np.zeros(N)
    i = 0
    while i < N:
        j = i
        while j < N and Z[j] == Z[i]:
            j += 1
        T[i:j] = 0.5 * (i + j - 1) + 1
        i = j
    out = np.empty(N)
    out[J] = T
    return out


def delong(y, scores_list):
    """Fast DeLong (Sun & Xu 2014). Returns AUCs and covariance matrix."""
    y = np.asarray(y).astype(int)
    pos, neg = y == 1, y == 0
    m, n = pos.sum(), neg.sum()
    k = len(scores_list)
    aucs, V10, V01 = np.zeros(k), np.zeros((k, m)), np.zeros((k, n))
    for i, s in enumerate(scores_list):
        s = np.asarray(s, float)
        tx, ty, tz = _midrank(s[pos]), _midrank(s[neg]), _midrank(s)
        aucs[i] = (tz[pos].sum() - m * (m + 1) / 2) / (m * n)
        V10[i] = (tz[pos] - tx) / n
        V01[i] = 1.0 - (tz[neg] - ty) / m
    cov = np.cov(V10) / m + np.cov(V01) / n
    return aucs, np.atleast_2d(cov)


def auc_ci(y, s):
    a, c = delong(y, [s])
    se = np.sqrt(c[0, 0])
    return a[0], a[0] - 1.96 * se, a[0] + 1.96 * se


def delong_diff(y, s1, s2):
    a, c = delong(y, [s1, s2])
    d = a[0] - a[1]
    se = np.sqrt(max(c[0, 0] + c[1, 1] - 2 * c[0, 1], 1e-12))
    p = 2 * stats.norm.sf(abs(d / se))
    return d, d - 1.96 * se, d + 1.96 * se, p


def basic_metrics(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = np.sum((pred == 1) & (y == 1)); tn = np.sum((pred == 0) & (y == 0))
    fp = np.sum((pred == 1) & (y == 0)); fn = np.sum((pred == 0) & (y == 1))
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1)
    return dict(acc=(tp + tn) / len(y), sens=sens, spec=spec, bacc=(sens + spec) / 2,
                tp=int(tp), tn=int(tn), fp=int(fp), fn=int(fn))


def mcnemar_exact(y, pa, pb):
    ca, cb = pa == y, pb == y
    b = int(np.sum(ca & ~cb)); c = int(np.sum(~ca & cb))
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, p


def nadeau_bengio(diffs, n_train, n_test):
    d = np.asarray(diffs, float)
    J = len(d)
    var = np.var(d, ddof=1)
    if var == 0:
        return d.mean(), np.nan, 1.0
    t = d.mean() / np.sqrt((1 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), J - 1)
    return d.mean(), t, p


def cluster_boot_diff(correct_a, correct_b, groups, reps=BOOTSTRAP_REPS, seed=0):
    rng = np.random.default_rng(seed)
    d = correct_a - correct_b
    ug = np.unique(groups)
    pos = {g: np.where(groups == g)[0] for g in ug}
    est = d.mean()
    bs = np.empty(reps)
    for b in range(reps):
        pick = rng.choice(ug, len(ug), replace=True)
        ii = np.concatenate([pos[g] for g in pick])
        bs[b] = d[ii].mean()
    return est, np.percentile(bs, 2.5), np.percentile(bs, 97.5)


def logit_fit_ll(X, y):
    try:
        lr = LogisticRegression(penalty=None, max_iter=5000)
    except TypeError:
        lr = LogisticRegression(penalty="none", max_iter=5000)
    lr.fit(X, y)
    p = np.clip(lr.predict_proba(X)[:, 1], 1e-12, 1 - 1e-12)
    return float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p))), lr


def lrt(X0, X1, y):
    l0, _ = logit_fit_ll(X0, y)
    l1, m1 = logit_fit_ll(X1, y)
    df = X1.shape[1] - X0.shape[1]
    stat = 2 * (l1 - l0)
    return stat, df, stats.chi2.sf(stat, df), m1


def calib(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    lp = np.log(p / (1 - p)).reshape(-1, 1)
    _, m = logit_fit_ll(lp, y)
    return dict(brier=float(np.mean((p - y) ** 2)), slope=float(m.coef_[0, 0]),
                intercept=float(m.intercept_[0]))


def fmt(x, pct=True, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "NA"
    return f"{100 * x:.{d}f}%" if pct else f"{x:.{d}f}"


# =====================================================================
# Nested cross-validation
# =====================================================================
def fit_predict_svm(Xtr, ytr, Xte, C=SVM_C, cw=None):
    Xtr = np.asarray(Xtr, float).reshape(len(ytr), -1)
    Xte = np.asarray(Xte, float).reshape(Xte.shape[0] if np.ndim(Xte) > 1 else len(Xte), -1)
    med = np.nanmedian(Xtr, axis=0)
    Xtr = np.where(np.isnan(Xtr), med, Xtr); Xte = np.where(np.isnan(Xte), med, Xte)
    sc = StandardScaler().fit(Xtr)
    clf = LinearSVC(C=C, dual=False, random_state=42, class_weight=cw).fit(sc.transform(Xtr), ytr)
    return clf.decision_function(sc.transform(Xte)), clf.predict(sc.transform(Xte))


def fit_predict_lr(Xtr, ytr, Xte):
    Xtr = np.asarray(Xtr, float).reshape(len(ytr), -1)
    Xte = np.asarray(Xte, float).reshape(Xte.shape[0] if np.ndim(Xte) > 1 else len(Xte), -1)
    sc = StandardScaler().fit(Xtr)
    _, m = logit_fit_ll(sc.transform(Xtr), ytr)
    return m.predict_proba(sc.transform(Xte))[:, 1]


def run_fold(rep, fold, tr, te, ctx):
    S, regs, y, cl, pt, cort, cfg = (ctx[k] for k in ("S", "regs", "y", "cl", "pt", "cort", "cfg"))
    cand = cfg["candidates"]
    sel = greedy_select(S, cand, y, tr, C=cfg["C"], cw=cfg["cw"])
    r = dict(rep=rep, fold=fold, te=te, n_tr=len(tr), size=sel["size"], regions=sel["regions"])
    aos = skew_of(S, sel["regions"])
    r["aos_pf"] = fit_predict_svm(aos[tr], y[tr], aos[te], cfg["C"], cfg["cw"])
    if not cfg.get("light"):
        a46 = skew_of(S, [g for g in AOS46 if g in regs])
        r["aos46"] = fit_predict_svm(a46[tr], y[tr], a46[te])
        whole = skew_of(S, regs); cx = skew_of(S, cort)
        r["whole"] = fit_predict_svm(whole[tr], y[tr], whole[te])
        r["cortex"] = fit_predict_svm(cx[tr], y[tr], cx[te])
        r["p_aos_lr"] = fit_predict_lr(aos[tr], y[tr], aos[te])
    if cl is not None:
        ok_tr = tr[~np.isnan(cl[tr])]
        r["cl_svm"] = fit_predict_svm(cl[ok_tr], y[ok_tr], cl[te])
        if not cfg.get("light"):
            r["p_cl_lr"] = fit_predict_lr(cl[ok_tr], y[ok_tr], cl[te])
            Xtr = np.column_stack([cl[ok_tr], aos[ok_tr]]); Xte = np.column_stack([cl[te], aos[te]])
            r["p_cl_aos_lr"] = fit_predict_lr(Xtr, y[ok_tr], Xte)
            if pt is not None:
                m_tr = tr[~np.isnan(pt[tr]) & ~np.isnan(cl[tr])]
                m_te = te[~np.isnan(pt[te]) & ~np.isnan(cl[te])]
                r["mm_te"] = m_te
                if len(m_te) and len(np.unique(y[m_tr])) == 2:
                    r["mm_aos"] = fit_predict_svm(aos[m_tr], y[m_tr], aos[m_te])
                    r["mm_cl"] = fit_predict_svm(cl[m_tr], y[m_tr], cl[m_te])
                    r["mm_pt"] = fit_predict_svm(pt[m_tr], y[m_tr], pt[m_te])
                    r["mm_aos_pt"] = fit_predict_svm(np.column_stack([aos[m_tr], pt[m_tr]]), y[m_tr],
                                                     np.column_stack([aos[m_te], pt[m_te]]))
                    r["mm_cl_pt"] = fit_predict_svm(np.column_stack([cl[m_tr], pt[m_tr]]), y[m_tr],
                                                    np.column_stack([cl[m_te], pt[m_te]]))
    return r


def nested_cv(ctx, idx_all, n_repeats=N_REPEATS):
    y, groups = ctx["y"], ctx["groups"]
    jobs = []
    for rep in range(n_repeats):
        sgkf = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=rep)
        for f, (a, b) in enumerate(sgkf.split(idx_all, y[idx_all], groups[idx_all])):
            jobs.append((rep, f, idx_all[a], idx_all[b]))
    return Parallel(n_jobs=N_JOBS)(delayed(run_fold)(rep, f, tr, te, ctx) for rep, f, tr, te in jobs)


def collect(res, key, n, n_repeats, te_key="te"):
    """Matrix (n_repeats, n) of OOF scores and predictions (NaN where not predicted)."""
    sc = np.full((n_repeats, n), np.nan); pr = np.full((n_repeats, n), np.nan)
    folds = []
    for r in res:
        if key not in r:
            continue
        te = r[te_key]
        sc[r["rep"], te] = r[key][0] if isinstance(r[key], tuple) else r[key]
        if isinstance(r[key], tuple):
            pr[r["rep"], te] = r[key][1]
        folds.append((r["rep"], r["fold"], te, r["n_tr"]))
    return sc, pr, folds


def summarize_method(y, sc, pr, rows):
    per_rep = []
    for k in range(sc.shape[0]):
        ok = rows[~np.isnan(pr[k, rows])] if not np.all(np.isnan(pr)) else rows
        m = basic_metrics(y[ok], pr[k, ok].astype(int)) if not np.all(np.isnan(pr)) else {}
        m["auc"] = roc_auc_score(y[ok], sc[k, ok]) if len(np.unique(y[ok])) == 2 else np.nan
        per_rep.append(m)
    out = {k: float(np.mean([p[k] for p in per_rep])) for k in per_rep[0]}
    out["acc_min"] = min(p.get("acc", np.nan) for p in per_rep)
    out["acc_max"] = max(p.get("acc", np.nan) for p in per_rep)
    return out


def fold_acc(y, pr, res, key, te_key="te"):
    out = {}
    for r in res:
        if key in r:
            te = r[te_key]
            p = pr[r["rep"], te]
            out[(r["rep"], r["fold"])] = (np.mean(p == y[te]), len(te), r["n_tr"])
    return out


def compare(y, groups, A, B, resA, resB, keyA, keyB, rows, te_keyA="te", te_keyB="te"):
    scA, prA, _ = A; scB, prB, _ = B
    nrep = prA.shape[0]
    rows = rows[~np.isnan(prA[0, rows]) & ~np.isnan(prB[0, rows])]
    ca = np.nanmean(prA[:, rows] == y[rows], axis=0)
    cb = np.nanmean(prB[:, rows] == y[rows], axis=0)
    est, lo, hi = cluster_boot_diff(ca, cb, groups[rows])
    fa = fold_acc(y, prA, resA, keyA, te_keyA); fb = fold_acc(y, prB, resB, keyB, te_keyB)
    common = sorted(set(fa) & set(fb))
    diffs = [fa[k][0] - fb[k][0] for k in common]
    n_te = np.mean([fa[k][1] for k in common]); n_tr = np.mean([fa[k][2] for k in common])
    nb_mean, nb_t, nb_p = nadeau_bengio(diffs, n_tr, n_te)
    maj = lambda P: (np.nanmean(P[:, rows], axis=0) >= 0.5).astype(int)
    b, c, mcp = mcnemar_exact(y[rows], maj(prA), maj(prB))
    sa = np.nanmean(scA[:, rows], axis=0); sb = np.nanmean(scB[:, rows], axis=0)
    dd, dlo, dhi, dp = delong_diff(y[rows], sa, sb)
    return dict(n=len(rows), dacc=est, dacc_lo=lo, dacc_hi=hi, nb_t=nb_t, nb_p=nb_p,
                mc_b=b, mc_c=c, mc_p=mcp, dauc=dd, dauc_lo=dlo, dauc_hi=dhi, dauc_p=dp)


# =====================================================================
# Skewness decomposition (Reviewer 1, M4)
# =====================================================================
def decompose(S, regions):
    n = np.vstack([S[0][r] for r in regions]); s1 = np.vstack([S[1][r] for r in regions])
    s2 = np.vstack([S[2][r] for r in regions]); s3 = np.vstack([S[3][r] for r in regions])
    N = n.sum(0)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = np.where(n > 0, n / N, 0)
        mu_k = np.where(n > 0, s1 / n, 0); e2 = np.where(n > 0, s2 / n, 0); e3 = np.where(n > 0, s3 / n, 0)
    var_k = np.maximum(e2 - mu_k ** 2, 0)
    m3_k = e3 - 3 * mu_k * e2 + 2 * mu_k ** 3
    mu = (w * mu_k).sum(0)
    dlt = mu_k - mu
    var_w = (w * var_k).sum(0); var_b = (w * dlt ** 2).sum(0)
    sig3 = (var_w + var_b) ** 1.5
    within = (w * m3_k).sum(0) / sig3
    cross = 3 * (w * var_k * dlt).sum(0) / sig3
    between = (w * dlt ** 3).sum(0) / sig3
    contrib_between = (w * dlt ** 3) / sig3  # (R, n) per-region share of the between term
    return dict(within=within, cross=cross, between=between, total=within + cross + between,
                var_share_between=var_b / (var_w + var_b), contrib_between=contrib_between)


# =====================================================================
# Main
# =====================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    n_repeats = 1 if a.quick else N_REPEATS
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    L = []  # summary lines (markdown)
    P = lambda *s: (L.append(" ".join(str(x) for x in s)), print(*s))

    if CENTILOID_COL is None or PTAU_COL is None:
        print("Set CENTILOID_COL and PTAU_COL in the CONFIG block first.")
        sys.exit(1)

    df = load()
    global MEAN_THICKNESS_COL, HIPPO_VOL_COL
    if isinstance(MEAN_THICKNESS_COL, (list, tuple)):
        MEAN_THICKNESS_COL = None
    if isinstance(HIPPO_VOL_COL, (list, tuple)):
        HIPPO_VOL_COL = None
    y = (df[TARGET_COL].astype(str).str.strip().str.lower() == POSITIVE_LABEL.lower()).astype(int).values
    groups = df[SUBJECT_COL].astype(str).values
    regs, failed, S, thr = build_moments(df)
    cort = [r for r in regs if 1000 <= r < 3000]
    cl = pd.to_numeric(df[CENTILOID_COL], errors="coerce").values if CENTILOID_COL in df else None
    pt = pd.to_numeric(df[PTAU_COL], errors="coerce").values if PTAU_COL in df else None
    n = len(df); idx_all = np.arange(n)

    P("# AOS revision analyses: results summary")
    P(f"\nRun date: {time.strftime('%Y-%m-%d %H:%M')}; labels: {TARGET_COL} (original); "
      f"nested CV {N_FOLDS} folds x {n_repeats} repeats, subject-grouped, stratified.")
    P(f"\nScans: {n}; participants: {len(np.unique(groups))}; Abeta+ {y.sum()}, Abeta- {n - y.sum()}")

    # ---------- Minor 1: regions failing completeness ----------
    P("\n## R1 minor 1: regions failing the 90% completeness threshold")
    P(f"Threshold: present (voxel count > 0) in >= {thr} of {n} scans. Passing: {len(regs)}.")
    for r, c in sorted(failed):
        P(f"- {r} {name(r)} ({region_class(r)}): present in {c} scans")

    # ---------- Reproduction check ----------
    P("\n## Reproduction check (full-data selection, original code path)")
    full = greedy_select(S, regs, y, idx_all, return_history=True)
    P(f"Selected size {full['size']}, in-sample accuracy {fmt(full['acc'])}, baseline {fmt(full['baseline'])}. "
      f"Expected from the paper: 46 regions, 89.38%, baseline 85.49%. "
      f"Same set as AOS46: {sorted(full['regions']) == sorted(AOS46)}")
    P(f"Elimination steps with tied best accuracy: {full['n_tie_steps']} of {len(regs) - 1}")
    if not (full["size"] == 46 and abs(full["acc"] - 0.8938) < 0.0005):
        P("\n**WARNING: the reproduction check does not match the submitted paper (46 regions, 89.38%). "
          "Check that MOMENTS_CSV is the original, pre-audit file before using any result below.** "
          "(The audited file gives 32 regions at 90.93%.)")

    if SECOND_READ_COL and SECOND_READ_COL in df:
        r2 = df[SECOND_READ_COL].astype(str).str.strip().str.lower()
        ok2 = df[SECOND_READ_COL].notna() & r2.isin(["positive", "negative"])
        P(f"\n## R1 M8: {TARGET_COL} vs {SECOND_READ_COL}")
        if ok2.sum():
            y2r = (r2[ok2] == "positive").astype(int).values; y1r = y[ok2.values]
            po = np.mean(y1r == y2r); pe = y1r.mean() * y2r.mean() + (1 - y1r.mean()) * (1 - y2r.mean())
            P(f"Scans with both: {int(ok2.sum())}; agreement {100*po:.1f}%; Cohen's kappa {(po-pe)/(1-pe):.3f}; "
              f"{SECOND_READ_COL} values seen: {sorted(df[SECOND_READ_COL].dropna().astype(str).unique())[:6]}")
            P(pd.crosstab(pd.Series(y1r, name=TARGET_COL), pd.Series(y2r, name=SECOND_READ_COL)).to_string())
        else:
            P(f"{SECOND_READ_COL} has no positive/negative values; values seen: "
              f"{sorted(df[SECOND_READ_COL].dropna().astype(str).unique())[:6]}")

    P("\n## R2 #6: PET metadata in the data")
    for c in ("PET_TRACER", "PET_MNFCTR"):
        if c in df:
            P(f"- {c}: " + "; ".join(f"{k} ({v})" for k, v in df[c].fillna("missing").astype(str).value_counts().items()))
    if all(c in df for c in ("PET_RES_I", "PET_RES_J", "PET_RES_K")):
        _r = df[["PET_RES_I", "PET_RES_J", "PET_RES_K"]].apply(pd.to_numeric, errors="coerce").round(2)
        vs = pd.Series([("missing" if any(pd.isna(v) for v in row) else " x ".join(f"{float(v):g}" for v in row))
                        for row in _r.itertuples(index=False, name=None)], index=df.index)
        P("- Voxel size (mm): " + "; ".join(f"{k} ({v})" for k, v in vs.value_counts().items()))

    # ---------- Minor 2: tie-breaking sensitivity ----------
    if not a.quick:
        P("\n## R1 minor 2: tie-breaking sensitivity (20 random tie orders, full data, in-sample)")
        rng = np.random.default_rng(1)
        outs = Parallel(n_jobs=N_JOBS)(delayed(greedy_select)(S, regs, y, idx_all, order=list(rng.permutation(regs)))
                                       for _ in range(20))
        sizes = [o["size"] for o in outs]; accs = [o["acc"] for o in outs]
        jac = [len(set(o["regions"]) & set(AOS46)) / len(set(o["regions"]) | set(AOS46)) for o in outs]
        P(f"Network size: median {np.median(sizes):.0f} (range {min(sizes)}-{max(sizes)}); peak accuracy range "
          f"{fmt(min(accs))}-{fmt(max(accs))}; Jaccard overlap with AOS46 median {np.median(jac):.2f} "
          f"(range {min(jac):.2f}-{max(jac):.2f})")

    # ---------- Cohort table ----------
    P("\n## R1 M8 / R2 #5: cohort characteristics (by visual read)")

    def describe(rows, label):
        P(f"\n**{label}** (n = {len(rows)} scans, {len(np.unique(groups[rows]))} participants)")
        P("| Variable | Abeta- | Abeta+ | p |\n|---|---|---|---|")
        neg, pos = rows[y[rows] == 0], rows[y[rows] == 1]

        def cont(col, lab):
            if not col or col not in df:
                P(f"| {lab} | not run (column not set) | | |"); return
            v = pd.to_numeric(df[col], errors="coerce").values
            a_, b_ = v[neg][~np.isnan(v[neg])], v[pos][~np.isnan(v[pos])]
            p = stats.mannwhitneyu(a_, b_).pvalue if len(a_) and len(b_) else np.nan
            P(f"| {lab}, median (IQR) | {np.median(a_):.1f} ({np.percentile(a_,25):.1f}-{np.percentile(a_,75):.1f}) "
              f"| {np.median(b_):.1f} ({np.percentile(b_,25):.1f}-{np.percentile(b_,75):.1f}) | {p:.3g} |")

        def cat(col, lab, mapping=None, missing=(9, -4, 99, 999)):
            if not col or col not in df:
                P(f"| {lab} | not run (column not set) | | |"); return
            v = df[col].copy()
            v = v.where(~v.isin(missing))
            num = pd.to_numeric(v, errors="coerce")
            if num.notna().sum() == v.notna().sum():
                v = num.astype("Int64")
            if mapping:
                v = v.map(lambda x: mapping.get(x, x) if pd.notna(x) else x)
            tab = pd.crosstab(v.iloc[rows], y[rows])
            p = stats.chi2_contingency(tab)[1] if tab.shape[0] > 1 else np.nan
            for lev in tab.index:
                cn = tab.loc[lev].get(0, 0); cp = tab.loc[lev].get(1, 0)
                P(f"| {lab}: {lev}, n (%) | {cn} ({100*cn/max(len(neg),1):.0f}%) | {cp} ({100*cp/max(len(pos),1):.0f}%) | "
                  f"{'' if lev != tab.index[0] else f'{p:.3g}'} |")
            nm = int(v.iloc[rows].isna().sum())
            if nm:
                P(f"| {lab}: missing | {int(v.iloc[neg].isna().sum())} | {int(v.iloc[pos].isna().sum())} | |")

        cont(AGE_COL, "Age, years"); cat(SEX_COL, "Sex", {1: "Male", 2: "Female"})
        cont(EDUC_COL, "Education, years")
        cat(RACE_COL, "Race", {1: "White", 2: "Black/African American", 3: "American Indian/Alaska Native",
                               4: "Native Hawaiian/Pacific Islander", 5: "Asian", 6: "Multiracial"})
        cat(HISPANIC_COL, "Hispanic/Latino", {0: "No", 1: "Yes"})
        cat(APOE_E4_COL, "APOE e4 alleles")
        cat(DIAGNOSIS_COL, "Clinical diagnosis", {1: "Normal cognition", 2: "Impaired, not MCI", 3: "MCI", 4: "Dementia"})
        cont(CENTILOID_COL, "Centiloid (WC)")
        cont(PTAU_COL, "Plasma pTau217")
        if SCANNER_COL and SCANNER_COL in df:
            cat(SCANNER_COL, "Scanner")
        if SITE_COL and SITE_COL in df:
            cat(SITE_COL, "Site", {1: "Mount Sinai Medical Center", 2: "University of Miami", 3: "University of Florida"})
        if BLOOD_DATE_COL and BLOOD_DATE_COL in df:
            gap = (pd.to_datetime(df[BLOOD_DATE_COL]) - df[PET_DATE_COL]).dt.days.abs().values[rows]
            gap = gap[~np.isnan(gap)]
            if len(gap):
                P(f"| Blood-PET interval, days, median (IQR) | {np.median(gap):.0f} ({np.percentile(gap,25):.0f}-"
                  f"{np.percentile(gap,75):.0f}) all | | |")
        mri_gap = (df[PET_DATE_COL] - df["MRIDate"]).dt.days.abs().values[rows]
        P(f"| MRI-PET interval, days, median (IQR) | {np.median(mri_gap):.0f} ({np.percentile(mri_gap,25):.0f}-"
          f"{np.percentile(mri_gap,75):.0f}) all | | |")

    describe(idx_all, "Full cohort")
    mm_rows = idx_all[~np.isnan(pt) & ~np.isnan(cl)] if (pt is not None and cl is not None) else np.array([], int)
    if len(mm_rows):
        describe(mm_rows, "pTau217 subset (complete AOS, Centiloid, pTau217)")

    if AUDIT_LABEL_COL and AUDIT_LABEL_COL in df:
        has2 = df[AUDIT_LABEL_COL].notna().values
        y2 = (df[AUDIT_LABEL_COL].astype(str).str.strip().str.lower() == POSITIVE_LABEL.lower()).astype(int).values
        ch = np.where((y2 != y) & has2)[0]
        P(f"(Scans matched in the audited file: {int(has2.sum())} of {len(y)})")
        P(f"\n## R1 3.2: relabelled scans in the audit (full cohort): {len(ch)}")
        P(f"Positive to negative: {int(np.sum((y == 1) & (y2 == 0) & has2))}; negative to positive: "
          f"{int(np.sum((y == 0) & (y2 == 1) & has2))}")
        if cl is not None and len(ch):
            P("Centiloid of relabelled scans: " + ", ".join(f"{v:.1f}" for v in sorted(cl[ch])))

    # ---------- Figure 3 statistics ----------
    P("\n## R1 minor 6: Figure 3 regional skewness by visual read (bilateral, fused)")
    P("| Region | Abeta- mean (SD) [95% CI] | Abeta+ mean (SD) [95% CI] | Mann-Whitney p | AUC |\n|---|---|---|---|---|")
    fig3 = {"Putamen": [12, 51], "Amygdala": [18, 54], "Entorhinal": [1006, 2006],
            "Rostral middle frontal": [1027, 2027]}
    f3rows = []
    for lab, rr in fig3.items():
        rr = [r for r in rr if r in regs]
        if not rr:
            P(f"| {lab} | region not available | | | |"); continue
        sk = skew_of(S, rr)
        a_, b_ = sk[y == 0], sk[y == 1]
        a_, b_ = a_[~np.isnan(a_)], b_[~np.isnan(b_)]
        ci = lambda v: 1.96 * v.std(ddof=1) / np.sqrt(len(v))
        p = stats.mannwhitneyu(a_, b_).pvalue
        au = roc_auc_score(np.r_[np.zeros(len(a_)), np.ones(len(b_))], -np.r_[a_, b_])
        P(f"| {lab} | {a_.mean():.3f} ({a_.std(ddof=1):.3f}) [{a_.mean()-ci(a_):.3f}, {a_.mean()+ci(a_):.3f}] | "
          f"{b_.mean():.3f} ({b_.std(ddof=1):.3f}) [{b_.mean()-ci(b_):.3f}, {b_.mean()+ci(b_):.3f}] | {p:.2g} | {au:.3f} |")
        f3rows.append((lab, a_.mean(), ci(a_), b_.mean(), ci(b_), p, len(a_), len(b_)))

    # ---------- Correlations (M4, minor 7) ----------
    aos46 = skew_of(S, [r for r in AOS46 if r in regs])
    cortex_sk = skew_of(S, cort); whole_sk = skew_of(S, regs)
    P("\n## R1 M4 / minor 7: AOS (46-region network) vs Centiloid")
    ok = ~np.isnan(aos46) & ~np.isnan(cl)
    rs, ps = stats.spearmanr(aos46[ok], cl[ok]); rp, pp = stats.pearsonr(aos46[ok], cl[ok])
    sl, ic, *_ = stats.linregress(aos46[ok], cl[ok])
    P(f"All scans (n={ok.sum()}): Spearman rho = {rs:.3f} (p = {ps:.2g}); Pearson r = {rp:.3f}; "
      f"OLS: Centiloid = {ic:.1f} + {sl:.1f} x AOS")
    for k, lab in ((0, "Abeta-"), (1, "Abeta+")):
        o = ok & (y == k)
        r_, p_ = stats.spearmanr(aos46[o], cl[o])
        P(f"{lab} only (n={o.sum()}): Spearman rho = {r_:.3f} (p = {p_:.2g})")
    for lab, v in (("A priori all-cortex skewness", cortex_sk), ("Whole-brain (111-region) skewness", whole_sk)):
        o = ~np.isnan(v) & ~np.isnan(cl)
        P(f"{lab} vs Centiloid: Spearman rho = {stats.spearmanr(v[o], cl[o])[0]:.3f}")

    # ---------- Incremental value over Centiloid (M4) ----------
    P("\n## R1 M4: incremental information over Centiloid (in-sample likelihood-ratio tests)")
    P("Note: the 46-region network was selected with these labels, so its LRT is optimistic. "
      "The all-cortex and whole-brain skewness involve no label-based selection.")
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)
    for lab, v in (("AOS46 (optimistic)", aos46), ("All-cortex skewness (a priori)", cortex_sk),
                   ("Whole-brain skewness (a priori)", whole_sk)):
        o = ~np.isnan(v) & ~np.isnan(cl)
        st, d_, p_, m1 = lrt(z(cl[o]).reshape(-1, 1), np.column_stack([z(cl[o]), z(v[o])]), y[o])
        P(f"- Visual read ~ Centiloid + {lab}: LR chi2 = {st:.2f}, df = {d_}, p = {p_:.3g}; "
          f"OR per SD of skewness = {np.exp(m1.coef_[0, 1]):.2f}")
    if pt is not None:
        P("\npTau217 ~ Centiloid + AOS (log pTau217, OLS, pTau subset):")
        for lab, v in (("AOS46", aos46), ("All-cortex skewness", cortex_sk)):
            o = ~np.isnan(v) & ~np.isnan(cl) & ~np.isnan(pt) & (pt > 0)
            Y = np.log(pt[o]); X0 = np.column_stack([np.ones(o.sum()), z(cl[o])]); X1 = np.column_stack([X0, z(v[o])])
            r0 = np.sum((Y - X0 @ np.linalg.lstsq(X0, Y, rcond=None)[0]) ** 2)
            b1 = np.linalg.lstsq(X1, Y, rcond=None)[0]; r1 = np.sum((Y - X1 @ b1) ** 2)
            F = (r0 - r1) / (r1 / (o.sum() - 3)); pF = stats.f.sf(F, 1, o.sum() - 3)
            P(f"- {lab}: partial R2 = {(r0 - r1) / r0:.3f}, F(1,{o.sum()-3}) = {F:.2f}, p = {pF:.3g}, "
              f"beta = {b1[2]:.3f} per SD (n = {o.sum()})")

    # ---------- Decomposition (M4) ----------
    P("\n## R1 M4: decomposition of pooled skewness into within-, cross- and between-region terms")
    P("Pooled skewness = within (sum w_k m3_k) + cross (3 sum w_k var_k d_k) + between (sum w_k d_k^3), all / sigma^3.")
    for lab, rr in (("AOS46", [r for r in AOS46 if r in regs]), ("All-cortex", cort)):
        D = decompose(S, rr)
        chk = np.nanmax(np.abs(D["total"] - skew_of(S, rr)))
        P(f"\n**{lab}** (identity check, max |sum - pooled skewness| = {chk:.2e})")
        P("| Term | Abeta- mean (SD) | Abeta+ mean (SD) | AUC vs read | Spearman with Centiloid |\n|---|---|---|---|---|")
        for t in ("within", "cross", "between", "total"):
            v = D[t]; o = ~np.isnan(v)
            au = roc_auc_score(y[o], -v[o]); o2 = o & ~np.isnan(cl)
            P(f"| {t} | {np.nanmean(v[y==0]):.3f} ({np.nanstd(v[y==0]):.3f}) | {np.nanmean(v[y==1]):.3f} "
              f"({np.nanstd(v[y==1]):.3f}) | {max(au, 1-au):.3f} | {stats.spearmanr(v[o2], cl[o2])[0]:.3f} |")
        vb = D["var_share_between"]
        P(f"Share of pooled variance that is between-region: Abeta- {np.nanmean(vb[y==0]):.2f}, Abeta+ {np.nanmean(vb[y==1]):.2f}")
        cb = D["contrib_between"]
        cls = {}
        for i, r in enumerate(rr):
            cls.setdefault(region_class(r), []).append(i)
        P("Between-term contribution by region class, mean difference Abeta+ minus Abeta-:")
        for c, ii in sorted(cls.items()):
            s = cb[ii].sum(0)
            P(f"- {c} ({len(ii)} regions): {np.nanmean(s[y==1]) - np.nanmean(s[y==0]):+.3f}")

    # ---------- Atrophy adjustment (M5) ----------
    P("\n## R1 M5: adjustment for atrophy and clinical stage (in-sample logistic regression)")
    covs = [c for c in (MEAN_THICKNESS_COL, HIPPO_VOL_COL) if c and c in df]
    if not covs and not (DIAGNOSIS_COL and DIAGNOSIS_COL in df):
        P("Not run: set MEAN_THICKNESS_COL / HIPPO_VOL_COL / ICV_COL / DIAGNOSIS_COL.")
    else:
        C_ = pd.DataFrame(index=df.index)
        for c in covs:
            v = pd.to_numeric(df[c], errors="coerce")
            if c == HIPPO_VOL_COL and ICV_COL and ICV_COL in df:
                v = v / pd.to_numeric(df[ICV_COL], errors="coerce")
            C_[c] = v
        if DIAGNOSIS_COL and DIAGNOSIS_COL in df:
            dx = pd.to_numeric(df[DIAGNOSIS_COL], errors="coerce")
            for lev in (2, 3, 4):
                C_[f"dx{lev}"] = (dx == lev).astype(float).where(dx.notna())
        for lab, v in (("AOS46 (optimistic)", aos46), ("All-cortex skewness", cortex_sk), ("Centiloid", cl)):
            o = ~np.isnan(v) & C_.notna().all(1).values
            Xc = C_.values[o].astype(float); Xc = (Xc - Xc.mean(0)) / np.where(Xc.std(0) > 0, Xc.std(0), 1)
            st, d_, p_, m1 = lrt(Xc, np.column_stack([Xc, z(v[o])]), y[o])
            P(f"- {lab} added to [{', '.join(C_.columns)}]: LR chi2 = {st:.2f}, p = {p_:.3g}, "
              f"OR per SD = {np.exp(m1.coef_[0, -1]):.2f} (n = {o.sum()})")
        if MEAN_THICKNESS_COL and MEAN_THICKNESS_COL in df:
            th = pd.to_numeric(df[MEAN_THICKNESS_COL], errors="coerce").values
            for k, lab in ((0, "Abeta-"), (1, "Abeta+")):
                o = (y == k) & ~np.isnan(th) & ~np.isnan(aos46)
                P(f"- Spearman AOS46 vs mean thickness, {lab}: {stats.spearmanr(aos46[o], th[o])[0]:.3f} (n = {o.sum()})")

    # ---------- Nested CV: main run ----------
    P("\n## Nested cross-validation (main analysis, original labels)")
    ctx = dict(S=S, regs=regs, y=y, groups=groups, cl=cl, pt=pt, cort=cort,
               cfg=dict(candidates=regs, C=SVM_C, cw=None))
    t1 = time.time()
    res = nested_cv(ctx, idx_all, n_repeats)
    P(f"Run time {time.time() - t1:.0f} s; {len(res)} outer folds.")
    sizes = [r["size"] for r in res]
    P(f"Per-fold network size: {', '.join(str(s) for s in sizes)} (median {np.median(sizes):.0f})")

    def M(key, te_key="te"):
        return collect(res, key, n, n_repeats, te_key)

    meths = {"AOS, per-fold selection": ("aos_pf", "te"),
             "AOS, fixed 46-region network (optimistic: selected on all labels)": ("aos46", "te"),
             "All-cortex skewness (a priori)": ("cortex", "te"),
             "Whole-brain skewness (a priori)": ("whole", "te"),
             "Centiloid, SVM boundary": ("cl_svm", "te")}
    mats = {k: M(*v) for k, v in meths.items()}
    # fixed CL25 rule
    cl25_sc = np.tile(cl, (n_repeats, 1)); cl25_pr = np.tile((cl >= CENTILOID_FIXED_CUTOFF).astype(float), (n_repeats, 1))
    cl25_pr[:, np.isnan(cl)] = np.nan
    mats[f"Centiloid, fixed CL={CENTILOID_FIXED_CUTOFF:g}"] = (cl25_sc, cl25_pr, [])
    P("\n| Method | Accuracy (range over repeats) | Balanced acc. | Sensitivity | Specificity | AUC |\n|---|---|---|---|---|---|")
    for k, (sc, pr, _) in mats.items():
        s = summarize_method(y, sc, pr, idx_all[~np.isnan(pr[0])])
        P(f"| {k} | {fmt(s['acc'])} ({fmt(s['acc_min'])}-{fmt(s['acc_max'])}) | {fmt(s['bacc'])} | "
          f"{fmt(s['sens'])} | {fmt(s['spec'])} | {s['auc']:.3f} |")
    P("\nAUC with 95% DeLong CI (OOF scores averaged over repeats, one score per scan):")
    for k, (sc, pr, _) in mats.items():
        rows = idx_all[~np.isnan(sc[0])]
        a_, lo, hi = auc_ci(y[rows], np.nanmean(sc[:, rows], axis=0))
        P(f"- {k}: {a_:.3f} [{lo:.3f}, {hi:.3f}]")

    # fake res entries for CL25 fold accuracies
    res_cl25 = []
    for r in res:
        res_cl25.append(dict(rep=r["rep"], fold=r["fold"], te=r["te"], n_tr=r["n_tr"], cl25=(cl[r["te"]], (cl[r["te"]] >= CENTILOID_FIXED_CUTOFF).astype(int))))
    P("\n### Paired comparisons vs Centiloid (same scans, same folds)")
    P("dAcc: difference in accuracy, A minus B, with subject-cluster bootstrap 95% CI on per-scan mean correctness; "
      "NB p: Nadeau-Bengio corrected resampled t-test over the outer folds; McNemar: exact test on one majority-vote "
      "prediction per scan; dAUC: paired DeLong on repeat-averaged OOF scores.")
    P("\n| A vs B | n | dAcc [95% CI] | NB p | McNemar b/c, p | dAUC [95% CI], p |\n|---|---|---|---|---|---|")
    pairs = [("AOS, per-fold selection", "aos_pf", "Centiloid, SVM boundary", "cl_svm"),
             ("AOS, per-fold selection", "aos_pf", f"Centiloid, fixed CL={CENTILOID_FIXED_CUTOFF:g}", "cl25"),
             ("All-cortex skewness (a priori)", "cortex", "Centiloid, SVM boundary", "cl_svm"),
             ("AOS, fixed 46-region network (optimistic: selected on all labels)", "aos46", "Centiloid, SVM boundary", "cl_svm")]
    for an, ak, bn, bk in pairs:
        A = mats[an]; B = mats[bn]
        resB = res_cl25 if bk == "cl25" else res
        c = compare(y, groups, A, B, res, resB, ak, bk, idx_all[~np.isnan(cl)])
        P(f"| {an.split(' (')[0]} vs {bn} | {c['n']} | {100*c['dacc']:+.2f} pp [{100*c['dacc_lo']:+.2f}, {100*c['dacc_hi']:+.2f}] | "
          f"{c['nb_p']:.3f} | {c['mc_b']}/{c['mc_c']}, {c['mc_p']:.3f} | {c['dauc']:+.3f} [{c['dauc_lo']:+.3f}, {c['dauc_hi']:+.3f}], {c['dauc_p']:.3f} |")

    # incremental OOF: CL vs CL + AOS (logistic)
    P("\n### R1 M4: out-of-fold incremental value (logistic regression, per-fold AOS)")
    scA = collect(res, "p_cl_aos_lr", n, n_repeats)[0]; scB = collect(res, "p_cl_lr", n, n_repeats)[0]
    rows = idx_all[~np.isnan(scA[0])]
    d, lo, hi, p = delong_diff(y[rows], np.nanmean(scA[:, rows], 0), np.nanmean(scB[:, rows], 0))
    P(f"AUC(Centiloid + AOS) minus AUC(Centiloid) = {d:+.3f} [{lo:+.3f}, {hi:+.3f}], DeLong p = {p:.3f} (n = {len(rows)})")

    # calibration
    P("\n### R1 M8: calibration of out-of-fold logistic models (Brier, calibration intercept and slope)")
    for lab, key in (("AOS (per-fold), logistic", "p_aos_lr"), ("Centiloid, logistic", "p_cl_lr"),
                     ("Centiloid + AOS, logistic", "p_cl_aos_lr")):
        sc = collect(res, key, n, n_repeats)[0]
        rows = idx_all[~np.isnan(sc[0])]
        c = calib(y[rows], np.nanmean(sc[:, rows], 0))
        P(f"- {lab}: Brier {c['brier']:.3f}, intercept {c['intercept']:+.2f}, slope {c['slope']:.2f}")

    # ---------- Multimodal pre-specified (M7, R2 #10) ----------
    if len(mm_rows):
        P("\n## R1 M7 / R2 #10: pre-specified multimodal comparison (same scans, same folds)")
        mm = {k: collect(res, key, n, n_repeats, "mm_te") for k, key in
              (("AOS", "mm_aos"), ("Centiloid", "mm_cl"), ("pTau217", "mm_pt"),
               ("AOS + pTau217", "mm_aos_pt"), ("Centiloid + pTau217", "mm_cl_pt"))}
        rows_mm = idx_all[~np.isnan(mm["AOS"][1][0])]
        P(f"Scans with AOS, Centiloid and pTau217: {len(rows_mm)}")
        P("\n| Model | Accuracy | Balanced acc. | Sensitivity | Specificity | AUC [95% CI] |\n|---|---|---|---|---|---|")
        for k, (sc, pr, _) in mm.items():
            s = summarize_method(y, sc, pr, rows_mm)
            a_, lo, hi = auc_ci(y[rows_mm], np.nanmean(sc[:, rows_mm], 0))
            P(f"| {k} | {fmt(s['acc'])} | {fmt(s['bacc'])} | {fmt(s['sens'])} | {fmt(s['spec'])} | {a_:.3f} [{lo:.3f}, {hi:.3f}] |")
        P("\n| A vs B | dAcc [95% CI] | NB p | McNemar b/c, p | dAUC [95% CI], p |\n|---|---|---|---|---|")
        keymap = {"AOS": "mm_aos", "Centiloid": "mm_cl", "pTau217": "mm_pt", "AOS + pTau217": "mm_aos_pt",
                  "Centiloid + pTau217": "mm_cl_pt"}
        for an, bn in (("AOS + pTau217", "AOS"), ("Centiloid + pTau217", "Centiloid"),
                       ("AOS + pTau217", "Centiloid + pTau217"), ("AOS", "Centiloid")):
            c = compare(y, groups, mm[an], mm[bn], res, res, keymap[an], keymap[bn], rows_mm, "mm_te", "mm_te")
            P(f"| {an} vs {bn} | {100*c['dacc']:+.2f} pp [{100*c['dacc_lo']:+.2f}, {100*c['dacc_hi']:+.2f}] | {c['nb_p']:.3f} | "
              f"{c['mc_b']}/{c['mc_c']}, {c['mc_p']:.3f} | {c['dauc']:+.3f} [{c['dauc_lo']:+.3f}, {c['dauc_hi']:+.3f}], {c['dauc_p']:.3f} |")

    # ---------- Region selection frequency (M6) ----------
    P("\n## R1 M6: region selection frequency across outer folds (for Supplementary Table S1)")
    freq = {}
    for r in res:
        for g in r["regions"]:
            freq[g] = freq.get(g, 0) + 1
    tab = pd.DataFrame([dict(label=r, region=name(r), cls=region_class(r), in_AOS46=r in AOS46,
                             selected_in_folds=freq.get(r, 0), of_folds=len(res)) for r in regs])
    tab = tab.sort_values(["selected_in_folds", "label"], ascending=[False, True])
    tab.to_csv(os.path.join(OUT_DIR, "TableS1_region_selection.csv"), index=False)
    P(f"Written to {OUT_DIR}/TableS1_region_selection.csv. Regions selected in >= 50% of folds:")
    for _, t in tab[tab.selected_in_folds >= len(res) / 2].iterrows():
        P(f"- {t['label']} {t['region']} ({t['cls']}): {t['selected_in_folds']}/{len(res)}{' [in AOS46]' if t['in_AOS46'] else ''}")
    P("\nAOS46 composition by region class: " + ", ".join(
        f"{c}: {sum(region_class(r) == c for r in AOS46)}" for c in sorted({region_class(r) for r in AOS46})))

    # ---------- Gray zone OOF (M9) ----------
    P(f"\n## R1 M9 / R2 #12: gray zone (Centiloid {GRAY_ZONE[0]:g}-{GRAY_ZONE[1]:g}), out-of-fold")
    gz = idx_all[(cl >= GRAY_ZONE[0]) & (cl <= GRAY_ZONE[1])]
    P(f"Gray-zone scans: {len(gz)} (Abeta+ {y[gz].sum()}, Abeta- {len(gz) - y[gz].sum()})")
    maj = lambda key: (np.nanmean(M(key)[1][:, gz], 0) >= 0.5).astype(int)
    rules = {"Trivial: call all negative": np.zeros(len(gz), int),
             f"Centiloid fixed CL={CENTILOID_FIXED_CUTOFF:g}": (cl[gz] >= CENTILOID_FIXED_CUTOFF).astype(int),
             "Centiloid SVM boundary (OOF)": maj("cl_svm"),
             "Whole-brain skewness (OOF)": maj("whole"), "All-cortex skewness (OOF)": maj("cortex"),
             "AOS per-fold selection (OOF)": maj("aos_pf"),
             "AOS fixed 46 network (optimistic)": maj("aos46")}
    P("| Rule | Correct / n | Abeta+ correct | Abeta- correct |\n|---|---|---|---|")
    for k, pr in rules.items():
        P(f"| {k} | {int(np.sum(pr == y[gz]))}/{len(gz)} | {int(np.sum((pr == 1) & (y[gz] == 1)))}/{int(y[gz].sum())} | "
          f"{int(np.sum((pr == 0) & (y[gz] == 0)))}/{int(len(gz) - y[gz].sum())} |")
    lo_, hi_ = DOUBLE_CUTOFF
    neg = cl[gz] < lo_; pos = cl[gz] > hi_; ind = ~neg & ~pos
    P(f"| Double cut-off (<{lo_:g} neg, >{hi_:g} pos) | {int(np.sum(neg & (y[gz] == 0)) + np.sum(pos & (y[gz] == 1)))}/"
      f"{int(np.sum(~ind))} decided; {int(ind.sum())} indeterminate | | |")

    # ---------- Sensitivity runs ----------
    if not a.quick:
        P("\n## Sensitivity analyses (per-fold selection, nested CV, original labels)")
        P("| Variant | Median network size | AOS accuracy | AOS AUC | Centiloid SVM accuracy (same folds) |\n|---|---|---|---|---|")
        no_bs = [r for r in regs if r != 16]
        variants = [("Cortical regions only (no WM, cerebellum, brainstem, subcortical)", dict(candidates=cort), idx_all),
                    ("All regions except brainstem", dict(candidates=no_bs), idx_all),
                    ("C = 1", dict(C=1), idx_all), ("C = 0.01", dict(C=0.01), idx_all),
                    ("Class weight balanced", dict(cw="balanced"), idx_all)]
        first = pd.DataFrame({"g": groups, "d": df[PET_DATE_COL]}).reset_index().sort_values("d").groupby("g").head(1)["index"].values
        variants.append(("One scan per participant (earliest)", dict(), np.sort(first)))
        for lab, over, rows in variants:
            cfg = dict(candidates=regs, C=SVM_C, cw=None, light=True); cfg.update(over)
            c2 = dict(ctx); c2["cfg"] = cfg
            rr_ = nested_cv(c2, rows, n_repeats)
            sc, pr, _ = collect(rr_, "aos_pf", n, n_repeats)
            s = summarize_method(y, sc, pr, rows)
            sc2, pr2, _ = collect(rr_, "cl_svm", n, n_repeats)
            s2 = summarize_method(y, sc2, pr2, rows[~np.isnan(cl[rows])])
            P(f"| {lab} | {np.median([r['size'] for r in rr_]):.0f} | {fmt(s['acc'])} | {s['auc']:.3f} | {fmt(s2['acc'])} |")

    # ---------- Figures ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.rcParams.update({"font.size": 8, "font.family": "DejaVu Sans", "axes.linewidth": 0.8})
        # Figure 3 revised
        fig, ax = plt.subplots(figsize=(85 / 25.4, 60 / 25.4))
        xs = np.arange(len(f3rows))
        ax.bar(xs - 0.2, [r[1] for r in f3rows], 0.38, yerr=[r[2] for r in f3rows], capsize=2,
               color="#4a86a8", label=f"Aβ− (n = {f3rows[0][6] if f3rows else ''})")
        ax.bar(xs + 0.2, [r[3] for r in f3rows], 0.38, yerr=[r[4] for r in f3rows], capsize=2,
               color="#d98c3f", label=f"Aβ+ (n = {f3rows[0][7] if f3rows else ''})")
        lo_all = min([min(r[1] - r[2], r[3] - r[4], 0) for r in f3rows] or [0])
        hi_all = max([max(r[1] + r[2], r[3] + r[4], 0) for r in f3rows] or [0])
        span = max(hi_all - lo_all, 1e-3)
        for i, r in enumerate(f3rows):
            top = max(r[1] + r[2], r[3] + r[4], 0) + 0.04 * span
            ax.text(i, top, "p < 0.001" if r[5] < 0.001 else f"p = {r[5]:.2g}", ha="center", va="bottom", fontsize=7)
        ax.set_ylim(lo_all - 0.08 * span, hi_all + 0.35 * span)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xticks(xs); ax.set_xticklabels([r[0].replace(" ", "\n", 1) for r in f3rows])
        ax.set_ylabel("Mean regional skewness (95% CI)")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.legend(frameon=False, fontsize=7, loc="upper right", ncol=2)
        fig.tight_layout(pad=0.4); fig.savefig(os.path.join(OUT_DIR, "Figure3.png"), dpi=600)
        from PIL import Image as _Im
        _Im.open(os.path.join(OUT_DIR, "Figure3.png")).convert("RGB").save(os.path.join(OUT_DIR, "Figure3.tif"), dpi=(600, 600), compression="tiff_lzw")
        plt.close(fig)
        # Figure 5 revised (scatter + OLS + rho)
        fig, ax = plt.subplots(figsize=(85 / 25.4, 70 / 25.4))
        ok = ~np.isnan(aos46) & ~np.isnan(cl)
        ax.scatter(aos46[ok & (y == 0)], cl[ok & (y == 0)], s=5, c="#4a86a8", label="Aβ−", lw=0)
        ax.scatter(aos46[ok & (y == 1)], cl[ok & (y == 1)], s=5, c="#d98c3f", label="Aβ+", lw=0)
        xx = np.linspace(np.nanmin(aos46[ok]), np.nanmax(aos46[ok]), 50)
        ax.plot(xx, ic + sl * xx, "k-", lw=1, label=f"OLS fit (Spearman ρ = {rs:.2f})")
        ax.set_xlabel("AOS (46-region network)"); ax.set_ylabel("Centiloid (whole cerebellum)")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
        ax.legend(frameon=False, fontsize=7)
        fig.tight_layout(pad=0.4); fig.savefig(os.path.join(OUT_DIR, "Figure7.png"), dpi=600)
        from PIL import Image as _Im
        _Im.open(os.path.join(OUT_DIR, "Figure7.png")).convert("RGB").save(os.path.join(OUT_DIR, "Figure7.tif"), dpi=(600, 600), compression="tiff_lzw")
        plt.close(fig)
        P(f"\nFigures written: {OUT_DIR}/Figure3.tif (revised Figure 3) and {OUT_DIR}/Figure7.tif (AOS vs Centiloid, now Figure 7)")
    except Exception as e:  # figures are optional
        P(f"\nFigures not drawn: {e}")

    P(f"\nTotal run time: {(time.time() - t0) / 60:.1f} min")
    with open(os.path.join(OUT_DIR, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"\nWrote {OUT_DIR}/summary.md")


if __name__ == "__main__":
    main()
