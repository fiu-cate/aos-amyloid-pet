"""
AOS revision: supplementary held-out results.

Put this file in the same folder as aos_revision_analyses.py and the data files, then run:
    python aos_supplementary_results.py

It imports the CONFIG and functions from aos_revision_analyses.py, so it uses the same
files, the original visual reads and the same folds (5 folds x 3 repeats, grouped by
participant, seeds 0-2). Classification results use held-out predictions only.

Writes to revision_results/:
    FigureS1.tif / .png   Centiloid gray zone: Centiloid vs held-out AOS score, by visual read
    FigureS2.tif / .png   Region selection frequency across the 15 outer folds
    FigureS3.tif / .png   Skewness decomposition (within / cross / between) and region-class shares
    TableS2_confusion.csv Held-out confusion matrices with sensitivity, specificity, PPV, NPV
    supplementary_summary.md  numbers for the text
"""
import argparse
import os
import time

import numpy as np

import aos_revision_analyses as A

BLUE, ORANGE, GREY = "#4a86a8", "#d98c3f", "#8c8c8c"
CLASS_COL = {"cortical": "#4a86a8", "subcortical grey": "#d98c3f", "cerebellar cortex": "#5b9a5b",
             "brainstem": "#8a6bb0", "white matter": "#c9a227", "CSF/vascular/other": "#b0b0b0"}


def to_tif(png):
    from PIL import Image
    Image.open(png).convert("RGB").save(png[:-4] + ".tif", dpi=(600, 600), compression="tiff_lzw")


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z ** 2 / n
    c = (p + z ** 2 / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z ** 2 / (4 * n ** 2)) / d
    return c - h, c + h


def majority(pr, rows):
    """One prediction per scan: majority vote over repeats (ties count as positive)."""
    return (np.nanmean(pr[:, rows], axis=0) >= 0.5).astype(int)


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

    P("# Supplementary held-out results (original labels)")
    P(f"Run date {time.strftime('%Y-%m-%d %H:%M')}; {n} scans, {len(np.unique(groups))} participants; "
      f"Abeta+ {y.sum()}, Abeta- {n - y.sum()}; {A.N_FOLDS} folds x {n_rep} repeats, grouped by participant.")

    ctx = dict(S=S, regs=regs, y=y, groups=groups, cl=cl, pt=pt, cort=cort,
               cfg=dict(candidates=regs, C=A.SVM_C, cw=None))
    res = A.nested_cv(ctx, idx_all, n_rep)
    sizes = [r["size"] for r in res]
    P(f"Nested CV run time {time.time() - t0:.0f} s; per-fold network sizes: {', '.join(map(str, sizes))}")
    M = lambda key, te="te": A.collect(res, key, n, n_rep, te)

    # =========================================================
    # Table S2: confusion matrices (majority vote over repeats)
    # =========================================================
    P("\n## Table S2: held-out confusion matrices (one prediction per scan: majority vote over the repeats)")
    rows_cl = idx_all[~np.isnan(cl)]
    cl25 = np.tile((cl >= A.CENTILOID_FIXED_CUTOFF).astype(float), (n_rep, 1))
    sets = [("All scans", rows_cl, [("AOS, per-fold selection", M("aos_pf")[1]),
                                    ("All-cortex skewness", M("cortex")[1]),
                                    ("Centiloid, SVM boundary", M("cl_svm")[1]),
                                    (f"Centiloid, fixed {A.CENTILOID_FIXED_CUTOFF:g} CL", cl25)])]
    if pt is not None:
        mm = {lab: M(key, "mm_te")[1] for lab, key in (("AOS", "mm_aos"), ("Centiloid", "mm_cl"),
                                                       ("pTau217", "mm_pt"), ("AOS + pTau217", "mm_aos_pt"),
                                                       ("Centiloid + pTau217", "mm_cl_pt"))}
        rows_mm = idx_all[~np.isnan(mm["AOS"][0])]
        if len(rows_mm):
            sets.append(("pTau217 subset", rows_mm, list(mm.items())))
    out = []
    P("| Set | Method | n | TP | FN | TN | FP | Sensitivity [95% CI] | Specificity [95% CI] | PPV [95% CI] | NPV [95% CI] | Accuracy |")
    P("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for setname, rows, methods in sets:
        for lab, pr in methods:
            ok = rows[~np.isnan(pr[0, rows])]
            yp = majority(pr, ok); yt = y[ok]
            tp = int(np.sum((yp == 1) & (yt == 1))); fn = int(np.sum((yp == 0) & (yt == 1)))
            tn = int(np.sum((yp == 0) & (yt == 0))); fp = int(np.sum((yp == 1) & (yt == 0)))
            def m(k, d):
                lo, hi = wilson(k, d)
                return (k / d if d else np.nan), lo, hi
            se, sp, ppv, npv = m(tp, tp + fn), m(tn, tn + fp), m(tp, tp + fp), m(tn, tn + fn)
            acc = (tp + tn) / len(ok)
            f = lambda t: f"{100*t[0]:.1f}% [{100*t[1]:.1f}, {100*t[2]:.1f}]"
            P(f"| {setname} | {lab} | {len(ok)} | {tp} | {fn} | {tn} | {fp} | {f(se)} | {f(sp)} | {f(ppv)} | {f(npv)} | {100*acc:.1f}% |")
            out.append(dict(set=setname, method=lab, n=len(ok), TP=tp, FN=fn, TN=tn, FP=fp,
                            sensitivity=se[0], sens_lo=se[1], sens_hi=se[2], specificity=sp[0], spec_lo=sp[1],
                            spec_hi=sp[2], PPV=ppv[0], PPV_lo=ppv[1], PPV_hi=ppv[2], NPV=npv[0], NPV_lo=npv[1],
                            NPV_hi=npv[2], accuracy=acc))
    A.pd.DataFrame(out).to_csv(os.path.join(A.OUT_DIR, "TableS2_confusion.csv"), index=False)

    # =========================================================
    # Figure S1: gray zone
    # =========================================================
    lo_, hi_ = A.GRAY_ZONE
    gz = idx_all[(cl >= lo_) & (cl <= hi_)]
    sc_aos, pr_aos, _ = M("aos_pf")
    _, pr_cl, _ = M("cl_svm")
    s_gz = np.nanmean(sc_aos[:, gz], axis=0)
    yp_aos = majority(pr_aos, gz); yp_cl = majority(pr_cl, gz)
    ok_aos = yp_aos == y[gz]; ok_cl = yp_cl == y[gz]
    P(f"\n## Figure S1: Centiloid gray zone ({lo_:g}-{hi_:g} CL), majority vote over repeats")
    P(f"Scans {len(gz)} (Abeta+ {int(y[gz].sum())}); AOS correct {int(ok_aos.sum())}; Centiloid SVM correct "
      f"{int(ok_cl.sum())}; both correct {int(np.sum(ok_aos & ok_cl))}; AOS only {int(np.sum(ok_aos & ~ok_cl))}; "
      f"Centiloid only {int(np.sum(~ok_aos & ok_cl))}; neither {int(np.sum(~ok_aos & ~ok_cl))}")
    P(f"Among gray-zone Abeta+ scans: AOS correct {int(np.sum(ok_aos & (y[gz] == 1)))} of {int(y[gz].sum())}; "
      f"Centiloid correct {int(np.sum(ok_cl & (y[gz] == 1)))}")
    P("(The paper's Table 7 averages over repeats; small differences from these majority-vote counts are expected.)")

    # =========================================================
    # Figure S2: selection frequency
    # =========================================================
    freq = {}
    for r in res:
        for g in r["regions"]:
            freq[g] = freq.get(g, 0) + 1
    nf = len(res)
    items = sorted(freq.items(), key=lambda kv: (-kv[1], A.name(kv[0])))
    aos46 = set(A.AOS46)
    P(f"\n## Figure S2: region selection frequency over {nf} outer folds")
    P(f"Regions selected at least once: {len(items)} of {len(regs)}; in >= 80% of folds: "
      f"{sum(1 for _, c in items if c >= 0.8 * nf)}; in all folds: {sum(1 for _, c in items if c == nf)}")
    P("Selected in >= 2/3 of folds: " + "; ".join(f"{A.name(g)} ({c}/{nf})" for g, c in items if c >= 2 * nf / 3))
    hi_freq = [g for g, c in items if c >= nf / 2]
    P(f"Of the {len(hi_freq)} regions selected in at least half the folds, {sum(g in aos46 for g in hi_freq)} are in the 46-region network.")

    # =========================================================
    # Figure S3: decomposition (46-region network, descriptive)
    # =========================================================
    rr = [g for g in A.AOS46 if g in regs]
    D = A.decompose(S, rr)
    P("\n## Figure S3: decomposition of AOS (46-region network; descriptive, network selected on all scans)")
    terms = ("within", "cross", "between")
    diff = {t: np.nanmean(D[t][y == 1]) - np.nanmean(D[t][y == 0]) for t in terms}
    tot = np.nanmean(D["total"][y == 1]) - np.nanmean(D["total"][y == 0])
    for t in terms:
        P(f"- {t}: Abeta- {np.nanmean(D[t][y == 0]):.3f}, Abeta+ {np.nanmean(D[t][y == 1]):.3f}, "
          f"difference {diff[t]:+.3f} ({100 * diff[t] / tot:.0f}% of the total difference {tot:+.3f})")
    cb = D["contrib_between"]
    cls = {}
    for i, g in enumerate(rr):
        cls.setdefault(A.region_class(g), []).append(i)
    cls_diff = {c: np.nanmean(cb[ii].sum(0)[y == 1]) - np.nanmean(cb[ii].sum(0)[y == 0]) for c, ii in cls.items()}
    P("Between-term difference (Abeta+ minus Abeta-) by region class: "
      + "; ".join(f"{c} ({len(cls[c])} regions) {v:+.3f}" for c, v in sorted(cls_diff.items(), key=lambda kv: kv[1])))

    # =========================================================
    # Figures
    # =========================================================
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({"font.size": 7, "font.family": "DejaVu Sans"})

    # S1 gray zone
    fig, ax = plt.subplots(figsize=(120 / 25.4, 85 / 25.4))
    for k, col, lab in ((0, BLUE, "Aβ−"), (1, ORANGE, "Aβ+")):
        for good, mk in ((True, "o"), (False, "X")):
            sel = (y[gz] == k) & (ok_aos == good)
            ax.scatter(cl[gz][sel], s_gz[sel], s=22 if good else 30, c=col, marker=mk, lw=0)
        # ring the scans that the Centiloid boundary got wrong
        sel = (y[gz] == k) & ~ok_cl
        ax.scatter(cl[gz][sel], s_gz[sel], s=70, facecolor="none", edgecolor=col, lw=0.8)
    ax.axhline(0, color="k", lw=0.6, ls="--")
    ax.axvline(A.CENTILOID_FIXED_CUTOFF, color=GREY, lw=0.6, ls=":")
    ax.text(A.CENTILOID_FIXED_CUTOFF + 0.2, 0.02, f"{A.CENTILOID_FIXED_CUTOFF:g} CL", transform=ax.get_xaxis_transform(),
            va="bottom", fontsize=6, color=GREY)
    ax.set_xlabel("Centiloid (whole cerebellum)")
    ax.set_ylabel("Held-out AOS decision score (mean over repeats)\n> 0: classified Aβ+")
    handles = [Line2D([], [], ls="", marker="o", color=BLUE, label="Aβ− (visual read)"),
               Line2D([], [], ls="", marker="o", color=ORANGE, label="Aβ+ (visual read)"),
               Line2D([], [], ls="", marker="o", color="k", label="AOS correct"),
               Line2D([], [], ls="", marker="X", color="k", label="AOS wrong"),
               Line2D([], [], ls="", marker="o", mfc="none", mec="k", ms=8, label="Centiloid boundary wrong")]
    ax.legend(handles=handles, frameon=False, fontsize=6, loc="best")
    ax.set_title(f"Gray zone {lo_:g}–{hi_:g} CL (n = {len(gz)}): AOS correct {int(ok_aos.sum())}, "
                 f"Centiloid correct {int(ok_cl.sum())}", loc="left", fontsize=7)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(pad=0.4)
    png = os.path.join(A.OUT_DIR, "FigureS1.png"); fig.savefig(png, dpi=600); to_tif(png); plt.close(fig)

    # S2 frequency
    show = items
    fig, ax = plt.subplots(figsize=(174 / 25.4, max(60, 2.6 * len(show)) / 25.4))
    ys = np.arange(len(show))[::-1]
    ax.barh(ys, [c for _, c in show], color=[CLASS_COL.get(A.region_class(g), GREY) for g, _ in show], height=0.75)
    for yy, (g, c) in zip(ys, show):
        if g in aos46:
            ax.text(c + 0.15, yy, "•", va="center", fontsize=7)
    ax.set_yticks(ys); ax.set_yticklabels([A.name(g) for g, _ in show], fontsize=5.5)
    ax.set_xlim(0, nf + 1); ax.set_xticks(range(0, nf + 1, 3))
    ax.set_xlabel(f"Outer folds in which the region was selected (of {nf})")
    used = sorted({A.region_class(g) for g, _ in show})
    handles = [Line2D([], [], ls="", marker="s", color=CLASS_COL.get(c, GREY), label=c) for c in used]
    handles.append(Line2D([], [], ls="", marker="$•$", color="k", label="in the 46-region network"))
    ax.legend(handles=handles, frameon=False, fontsize=6, loc="lower right")
    ax.set_ylim(-0.7, len(show) - 0.3)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
    fig.tight_layout(pad=0.4)
    png = os.path.join(A.OUT_DIR, "FigureS2.png"); fig.savefig(png, dpi=600); to_tif(png); plt.close(fig)

    # S3 decomposition
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(174 / 25.4, 70 / 25.4), gridspec_kw={"width_ratios": [1, 1.2]})
    xs = np.arange(3)
    for k, col, lab, off in ((0, BLUE, "Aβ−", -0.2), (1, ORANGE, "Aβ+", 0.2)):
        mu = [np.nanmean(D[t][y == k]) for t in terms]
        ci = [1.96 * np.nanstd(D[t][y == k]) / np.sqrt(np.sum(y == k)) for t in terms]
        a1.bar(xs + off, mu, 0.38, yerr=ci, capsize=2, color=col, label=f"{lab} (n = {int(np.sum(y == k))})")
    a1.axhline(0, color="k", lw=0.6)
    a1.set_xticks(xs); a1.set_xticklabels(["Within-region", "Cross", "Between-region"])
    a1.set_ylabel("Contribution to pooled skewness (mean, 95% CI)")
    a1.set_title("A  Terms of the pooled skewness", loc="left", fontsize=8, fontweight="bold")
    a1.legend(frameon=False, fontsize=6)
    order = sorted(cls_diff, key=lambda c: cls_diff[c])
    a2.barh(range(len(order)), [cls_diff[c] for c in order], color=[CLASS_COL.get(c, GREY) for c in order])
    a2.set_yticks(range(len(order))); a2.set_yticklabels([f"{c} ({len(cls[c])})" for c in order])
    a2.axvline(0, color="k", lw=0.6)
    a2.set_xlabel("Between-region term, Aβ+ minus Aβ−")
    a2.set_title("B  Between-region term by region class", loc="left", fontsize=8, fontweight="bold")
    for a_ in (a1, a2):
        for s_ in ("top", "right"):
            a_.spines[s_].set_visible(False)
    fig.tight_layout(pad=0.5)
    png = os.path.join(A.OUT_DIR, "FigureS3.png"); fig.savefig(png, dpi=600); to_tif(png); plt.close(fig)

    P(f"\nWritten: FigureS1.tif (gray zone), FigureS2.tif (selection frequency), FigureS3.tif (decomposition), "
      f"TableS2_confusion.csv in {A.OUT_DIR}/")
    P(f"Total run time {(time.time() - t0) / 60:.1f} min")
    with open(os.path.join(A.OUT_DIR, "supplementary_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"Wrote {A.OUT_DIR}/supplementary_summary.md")


if __name__ == "__main__":
    main()
