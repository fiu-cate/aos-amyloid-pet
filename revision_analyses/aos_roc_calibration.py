"""
AOS revision: out-of-fold ROC curves and calibration plot.

Put this file in the same folder as aos_revision_analyses.py and the data files, then run:
    python aos_roc_calibration.py

It imports the CONFIG and functions from aos_revision_analyses.py, so it uses the same
files, the same original visual reads and the same folds (5 folds x 3 repeats, grouped
by participant, seeds 0-2). Every curve uses held-out predictions only.

Writes to revision_results/:
    Figure8.tif / .png   ROC curves (A: all scans; B: plasma pTau217 subset)
    Figure9.tif / .png   Calibration plot of the out-of-fold logistic models
    roc_calibration_summary.md   numbers for the text (AUCs, Brier, calibration)
"""
import argparse
import os
import time

import numpy as np
from sklearn.metrics import roc_curve

import aos_revision_analyses as A

BLUE, ORANGE, GREY, GREEN, PURPLE = "#4a86a8", "#d98c3f", "#8c8c8c", "#5b9a5b", "#8a6bb0"


def oof(res, key, n, n_rep, te_key="te"):
    sc, pr, _ = A.collect(res, key, n, n_rep, te_key)
    return sc, pr


def avg_rows(sc):
    rows = np.where(~np.all(np.isnan(sc), axis=0))[0]
    return rows, np.nanmean(sc[:, rows], axis=0)


def to_tif(png):
    from PIL import Image
    Image.open(png).convert("RGB").save(png[:-4] + ".tif", dpi=(600, 600), compression="tiff_lzw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="1 repeat only (for a fast test)")
    args = ap.parse_args()
    n_rep = 1 if args.quick else A.N_REPEATS
    t0 = time.time()
    os.makedirs(A.OUT_DIR, exist_ok=True)
    L = []
    P = lambda *s: (L.append(" ".join(str(x) for x in s)), print(*s))

    df = A.load()
    y = (df[A.TARGET_COL].astype(str).str.strip().str.lower() == A.POSITIVE_LABEL.lower()).astype(int).values
    groups = df[A.SUBJECT_COL].astype(str).values
    regs, _, S, _ = A.build_moments(df)
    cort = [r for r in regs if 1000 <= r < 3000]
    cl = A.pd.to_numeric(df[A.CENTILOID_COL], errors="coerce").values
    pt = A.pd.to_numeric(df[A.PTAU_COL], errors="coerce").values if A.PTAU_COL in df else None
    n = len(df)
    idx_all = np.arange(n)

    P("# Out-of-fold ROC curves and calibration (original labels)")
    P(f"Run date {time.strftime('%Y-%m-%d %H:%M')}; {n} scans, {len(np.unique(groups))} participants; "
      f"Abeta+ {y.sum()}, Abeta- {n - y.sum()}; {A.N_FOLDS} folds x {n_rep} repeats, grouped by participant.")

    ctx = dict(S=S, regs=regs, y=y, groups=groups, cl=cl, pt=pt, cort=cort,
               cfg=dict(candidates=regs, C=A.SVM_C, cw=None))
    res = A.nested_cv(ctx, idx_all, n_rep)
    P(f"Nested CV run time {time.time() - t0:.0f} s; per-fold network sizes: "
      + ", ".join(str(r["size"]) for r in res))

    # ---------- ROC ----------
    full = [("AOS (per-fold selection)", "aos_pf", "te", BLUE, "-"),
            ("All-cortex skewness", "cortex", "te", GREY, "--"),
            ("Centiloid", "cl_svm", "te", ORANGE, "-")]
    sub = [("AOS", "mm_aos", BLUE, "-"), ("Centiloid", "mm_cl", ORANGE, "-"),
           ("pTau217", "mm_pt", GREEN, "-"), ("AOS + pTau217", "mm_aos_pt", BLUE, ":"),
           ("Centiloid + pTau217", "mm_cl_pt", ORANGE, ":")]

    P("\n## ROC (repeat-averaged out-of-fold scores, one score per scan; AUC with 95% DeLong CI)")
    curves_a, curves_b = [], []
    rows_cl = idx_all[~np.isnan(cl)]
    for lab, key, te, col, ls in full:
        sc, _ = oof(res, key, n, n_rep, te)
        rows, s = avg_rows(sc)
        keep = np.isin(rows, rows_cl)          # same scans for every curve in panel A
        rows, s = rows[keep], s[keep]
        a, lo, hi = A.auc_ci(y[rows], s)
        fpr, tpr, _ = roc_curve(y[rows], s)
        curves_a.append((lab, fpr, tpr, a, lo, hi, col, ls))
        P(f"- All scans, {lab}: AUC {a:.3f} [{lo:.3f}, {hi:.3f}] (n = {len(rows)})")
    rows_mm = None
    if pt is not None:
        for lab, key, col, ls in sub:
            sc, _ = oof(res, key, n, n_rep, "mm_te")
            rows, s = avg_rows(sc)
            if not len(rows):
                continue
            rows_mm = rows
            a, lo, hi = A.auc_ci(y[rows], s)
            fpr, tpr, _ = roc_curve(y[rows], s)
            curves_b.append((lab, fpr, tpr, a, lo, hi, col, ls))
            P(f"- pTau217 subset, {lab}: AUC {a:.3f} [{lo:.3f}, {hi:.3f}] (n = {len(rows)})")

    # ---------- Calibration ----------
    P("\n## Calibration of out-of-fold logistic models (repeat-averaged predicted probabilities)")
    P("Brier score (lower is better); calibration intercept (ideal 0) and slope (ideal 1) from logistic "
      "recalibration of the logit of the predicted probability; Spiegelhalter's z-test (p > 0.05: no evidence of miscalibration).")
    cal = []
    for lab, key, col, ls in (("AOS (per-fold selection)", "p_aos_lr", BLUE, "-"),
                              ("Centiloid", "p_cl_lr", ORANGE, "-"),
                              ("Centiloid + AOS", "p_cl_aos_lr", PURPLE, "--")):
        sc, _ = oof(res, key, n, n_rep)
        rows, p = avg_rows(sc)
        keep = np.isin(rows, rows_cl)
        rows, p = rows[keep], np.clip(p[keep], 1e-6, 1 - 1e-6)
        c = A.calib(y[rows], p)
        yy = y[rows]
        z = np.sum((yy - p) * (1 - 2 * p)) / np.sqrt(np.sum((1 - 2 * p) ** 2 * p * (1 - p)))
        pz = 2 * A.stats.norm.sf(abs(z))
        # deciles of predicted risk
        q = np.quantile(p, np.linspace(0, 1, 11)); q[-1] += 1e-9
        b = np.clip(np.digitize(p, q[1:-1]), 0, 9)
        mp = np.array([p[b == k].mean() for k in range(10) if np.any(b == k)])
        ob = np.array([yy[b == k].mean() for k in range(10) if np.any(b == k)])
        nk = np.array([np.sum(b == k) for k in range(10) if np.any(b == k)])
        se = np.sqrt(np.maximum(ob * (1 - ob), 1e-9) / nk)
        cal.append((lab, p, yy, mp, ob, se, c, col, ls))
        P(f"- {lab}: Brier {c['brier']:.3f}, intercept {c['intercept']:+.2f}, slope {c['slope']:.2f}, "
          f"Spiegelhalter z = {z:+.2f} (p = {pz:.2f}) (n = {len(rows)})")
        P("  deciles (mean predicted / observed fraction Abeta+ / n): "
          + "; ".join(f"{m:.2f}/{o:.2f}/{k}" for m, o, k in zip(mp, ob, nk)))

    # ---------- Figures ----------
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})

    ncol = 2 if curves_b else 1
    fig, axes = plt.subplots(1, ncol, figsize=(174 / 25.4 if ncol == 2 else 85 / 25.4, 82 / 25.4))
    axes = np.atleast_1d(axes)
    for ax, curves, title in ((axes[0], curves_a, f"A  All scans (n = {len(rows_cl)})"),
                              (axes[-1] if curves_b else None, curves_b,
                               f"B  Plasma pTau217 subset (n = {len(rows_mm) if rows_mm is not None else 0})")):
        if ax is None:
            continue
        ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.6)
        for lab, fpr, tpr, a, lo, hi, col, ls in curves:
            ax.plot(fpr, tpr, color=col, ls=ls, lw=1.2, label=f"{lab}: {a:.3f} [{lo:.3f}–{hi:.3f}]")
        ax.set_xlim(0, 1); ax.set_ylim(0, 1.01); ax.set_aspect("equal")
        ax.set_xlabel("1 − specificity"); ax.set_ylabel("Sensitivity")
        ax.set_title(title, loc="left", fontsize=8, fontweight="bold")
        ax.legend(title="AUC [95% CI]", frameon=False, fontsize=6.3, title_fontsize=6.5, loc="lower right")
        for s_ in ("top", "right"):
            ax.spines[s_].set_visible(False)
    fig.tight_layout(pad=0.5)
    png = os.path.join(A.OUT_DIR, "Figure8.png"); fig.savefig(png, dpi=600); to_tif(png); plt.close(fig)

    fig = plt.figure(figsize=(85 / 25.4, 100 / 25.4))
    gs = fig.add_gridspec(2, 1, height_ratios=[3.2, 1], hspace=0.08)
    ax = fig.add_subplot(gs[0]); axh = fig.add_subplot(gs[1], sharex=ax)
    ax.plot([0, 1], [0, 1], color="#bbbbbb", lw=0.6, label="Perfect calibration")
    bins = np.linspace(0, 1, 21)
    for lab, p, yy, mp, ob, se, c, col, ls in cal:
        ax.errorbar(mp, ob, yerr=1.96 * se, color=col, ls=ls, lw=1, marker="o", ms=2.5, capsize=1.5, elinewidth=0.6,
                    label=f"{lab}: Brier {c['brier']:.3f}, slope {c['slope']:.2f}")
        axh.hist(p, bins=bins, histtype="step", color=col, ls=ls, lw=0.9)
    ax.set_xlim(0, 1); ax.set_ylim(-0.03, 1.03)
    ax.set_ylabel("Observed fraction Aβ+ (95% CI)")
    ax.legend(frameon=False, fontsize=6.2, loc="upper left")
    plt.setp(ax.get_xticklabels(), visible=False)
    axh.set_xlabel("Predicted probability of Aβ+ (out of fold)"); axh.set_ylabel("Scans")
    for a_ in (ax, axh):
        for s_ in ("top", "right"):
            a_.spines[s_].set_visible(False)
    fig.subplots_adjust(left=0.16, right=0.97, top=0.98, bottom=0.11)
    png = os.path.join(A.OUT_DIR, "Figure9.png"); fig.savefig(png, dpi=600); to_tif(png); plt.close(fig)

    P(f"\nFigures written: {A.OUT_DIR}/Figure8.tif (ROC) and {A.OUT_DIR}/Figure9.tif (calibration)")
    P(f"Total run time {(time.time() - t0) / 60:.1f} min")
    with open(os.path.join(A.OUT_DIR, "roc_calibration_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"Wrote {A.OUT_DIR}/roc_calibration_summary.md")


if __name__ == "__main__":
    main()
