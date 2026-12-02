"""Redraw Figure 7 (LINCS gene-mean removal) with ONE consistent estimand across all panels.

Why this file exists
--------------------
The Figure 7 that shipped in the submission package mixed two different estimands:

  * the DepMap row compared the *interaction*  I = (CC - CH) - (HC - HH)
  * the LINCS rows compared the *single-arm delta*  delta = p(beta2020) - p(dcic2021)

and reported each as a "share of the raw gap left" percentage (81%, 241%, -1%).
A single-arm delta is not the interaction: it is one term of it, it has an arbitrary
sign, and its ratio to the raw value is not a meaningful fraction -- dcic-trained even
"grew" to 241% purely because its raw denominator was near zero. The figure head also
labelled the DepMap result "fully explained" from a CI that contains zero.

This script rebuilds the figure so every panel reports the interaction:

  LINCS   I: 0.2785 [0.2646, 0.2889]  ->  0.1969 [0.1849, 0.2073]   (70.7% retained)
  DepMap  I: 0.0563 [0.0559, 0.0570]  -> -0.0005 [-0.0047, 0.0046]  (95% CI includes 0)

The retention percentage is drawn only as a secondary annotation. The primary claim is
the interaction estimate with its bootstrap CI, because the ratio of two noisy
difference-of-differences estimates inherits both noises and can exceed 100% or go
negative for no substantive reason. No error bar is attached to the percentage itself.

Inputs (all read from the submission package's own supplementary/ tables):
  S24_lincs_perdrug_raw_vs_residualized.csv  per-drug Pearson, 2 arms x 2 refs x 2 analyses
  S23_lincs_crossed_bootstrap.csv            archive-level bootstrap CIs (drug x cell)
  S6_depmap_interaction_bootstrap_summary.csv DepMap interaction CIs
  S4_depmap_train_gene_mean_baseline.csv     gene-mean baseline scores
"""
from pathlib import Path
import numpy as np
import pandas as pd
def _find_zenodo(start):
    """Locate the zenodo/ directory from the script's own location."""
    for p in [start] + list(start.parents):
        z = p / "zenodo"
        if (z / "source_data").is_dir() and (z / "figures").is_dir():
            return z
    raise SystemExit("cannot locate zenodo/; run the script from inside the repository")


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import gaussian_kde

R = _find_zenodo(Path(__file__).resolve().parent)
S, O = R / "source_data", R / "supplementary"
F = R / "figures"

# Submission package is the authority for supplementary tables. Fall back to the
# in-repo copy only if the package is not mounted, and say which one was used.
_PKG = R / "supplementary"
O_SRC = _PKG
print("reading supplementary tables from:", O_SRC)

W_MM = 170 / 25.4
import matplotlib.font_manager as _fm
for _f in (r"C:\Windows\Fontsrial.ttf", r"C:\Windows\Fontsrialbd.ttf"):
    try: _fm.fontManager.addfont(_f)
    except Exception: pass
plt.rcParams.update({"font.family": "Arial", "font.size": 8, "axes.titlesize": 9,
                     "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
                     "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600})
BLUE, ORANGE, GRAY, GREEN = "#216A94", "#C65C27", "#687681", "#337F66"
LIGHT, DARK = "#9FC3D8", "#172A38"

# All in-panel text is black with a white outline. The panels sit on white, so
# the outline is invisible there, but it keeps every label legible where a
# caption, a legend or an axis line passes underneath it, and stops thin
# numerals from being eaten by a bar edge.
import matplotlib.patheffects as _pe
OUTLINE = [_pe.withStroke(linewidth=2.2, foreground="white")]


def ink(size=7.0, bold=False, italic=False):
    """Black text with a white outline, for labels that may overlap artwork."""
    return dict(color="black", fontsize=size, weight="bold" if bold else "normal",
                style="italic" if italic else "normal", path_effects=OUTLINE)

plotdata = []


def rec(panel, series, value, **kw):
    plotdata.append(dict(figure=7, panel=panel, series=series, value=value, **kw))


S24 = pd.read_csv(O_SRC / "S24_lincs_perdrug_raw_vs_residualized.csv")
S23 = pd.read_csv(O_SRC / "S23_lincs_crossed_bootstrap.csv")
S6 = pd.read_csv(O_SRC / "S6_depmap_interaction_bootstrap_summary.csv")
# S4 is DepMap-only; not used by this figure (kept out to avoid mixing datasets).

cm = S24[S24.predictor == "controlled_model"]


def arm_table(analysis):
    """drug x (arm, reference) pivot for one analysis, restricted to shared drugs."""
    d = cm[cm.analysis == analysis]
    p = d.pivot_table(index="drug", columns=["arm", "reference"], values="pearson").dropna()
    return p


def interaction(p):
    """I = (CC - CH) - (HC - HH) evaluated per drug; CC = beta-tr/beta2020 etc."""
    return ((p[("beta-trained", "beta2020")] - p[("beta-trained", "dcic2021")])
            - (p[("dcic-trained", "beta2020")] - p[("dcic-trained", "dcic2021")]))


P_raw, P_res = arm_table("raw"), arm_table("residualized")
I_raw, I_res = interaction(P_raw), interaction(P_res)
delta_raw = {a: (P_raw[(a, "beta2020")] - P_raw[(a, "dcic2021")]) for a in
             ["beta-trained", "dcic-trained"]}
delta_res = {a: (P_res[(a, "beta2020")] - P_res[(a, "dcic2021")]) for a in
             ["beta-trained", "dcic-trained"]}

# Archive CIs (drug x cell bootstrap) for the interaction itself
Q, N = S23["quantity"], S23["analysis"]
_ci = {}
for an, key in [("raw", "raw"), ("removed", "residualized")]:
    r = S23[Q.str.startswith("interaction I") & (N == an)].iloc[0]
    _ci[key] = (r.point_estimate, r.ci_low, r.ci_high, int(r.rounds))
dm_raw = S6[S6.analysis == "raw"].iloc[0]
dm_res = S6[S6.analysis == "residualized"].iloc[0]

lincs_raw_pt, lincs_raw_lo, lincs_raw_hi, lincs_rounds = _ci["raw"]
lincs_res_pt, lincs_res_lo, lincs_res_hi, _ = _ci["residualized"]
lincs_keep = 100 * lincs_res_pt / lincs_raw_pt
depmap_raw_pt, depmap_raw_lo, depmap_raw_hi = dm_raw.estimate, dm_raw.ci_low, dm_raw.ci_high
depmap_res_pt, depmap_res_lo, depmap_res_hi = dm_res.estimate, dm_res.ci_low, dm_res.ci_high

print(f"  LINCS  I raw      {lincs_raw_pt:.4f} [{lincs_raw_lo:.4f}, {lincs_raw_hi:.4f}]")
print(f"  LINCS  I removed  {lincs_res_pt:.4f} [{lincs_res_lo:.4f}, {lincs_res_hi:.4f}]"
      f"  ({lincs_keep:.1f}% retained)")
print(f"  DepMap I raw      {depmap_raw_pt:.4f} [{depmap_raw_lo:.4f}, {depmap_raw_hi:.4f}]")
print(f"  DepMap I removed  {depmap_res_pt:.4f} [{depmap_res_lo:.4f}, {depmap_res_hi:.4f}]")
for tag, I, dl in [("raw", I_raw, delta_raw), ("residualized", I_res, delta_res)]:
    rec("A", f"interaction per-drug mean ({tag})", float(I.mean()), n=int(len(I)))
    for a in ["beta-trained", "dcic-trained"]:
        rec("A", f"{a} delta mean ({tag})", float(dl[a].mean()), n=int(len(dl[a])))
rec("A", "interaction bootstrap CI (raw)", lincs_raw_pt, ci_low=lincs_raw_lo,
    ci_high=lincs_raw_hi, n=lincs_rounds)
rec("A", "interaction bootstrap CI (residualized)", lincs_res_pt, ci_low=lincs_res_lo,
    ci_high=lincs_res_hi, n=lincs_rounds)

# ------------------------------------------------------------------ figure
fig = plt.figure(figsize=(W_MM, 196 / 25.4))
gs = fig.add_gridspec(2, 2, hspace=0.72, wspace=0.30,
                      left=0.135, right=0.965, top=0.885, bottom=0.215)

fig.text(0.020, 0.975, "Gene-mean removal in LINCS:\nthe training \u00d7 reference interaction is only partly removed",
         fontsize=10, weight="bold", va="top", linespacing=1.35)
# Header carries the title only. The "removed =" definition, the interaction
# algebra and the LINCS/DepMap summary all moved to the caption, where the reader
# looks for method text; in-panel they read as a second caption and crowd the
# figure. The numbers were already restated in the footnote under panel D.

# ---- A: per-drug interaction distribution, raw vs removed
ax = fig.add_subplot(gs[0, 0])
for I, y0, color, key in [(I_raw, 1, BLUE, "raw"), (I_res, 0, ORANGE, "residualized")]:
    v = I.values[np.isfinite(I.values)]
    kde = gaussian_kde(v)
    xs = np.linspace(v.min(), v.max(), 300)
    ys = kde(xs)
    ys = ys / ys.max() * 0.34
    ax.fill_between(xs, y0, y0 + ys, color=color, alpha=0.55, lw=0)
    ax.plot(xs, y0 + ys, color=color, lw=1.3)
    ax.plot([v.mean()], [y0], "o", color=color, ms=6)
    pt, lo, hi, _r = _ci[key]
    ax.text(0.985, y0 + 0.17, f"mean {v.mean():.3f}\n95% CI {lo:.3f}\u2013{hi:.3f}",
            transform=ax.get_yaxis_transform(), ha="right", va="center", **ink(7.5))
ax.axvline(0, color=GRAY, ls="--", lw=1.1)
ax.set_yticks([0, 1])
ax.set_yticklabels(["gene-mean\nremoved", "raw"])
ax.set_ylim(-0.22, 1.62)
ax.set(xlabel="Per-drug interaction  (BB − BD) − (DB − DD)", ylabel="")
ax.set_title("A  Interaction per drug", loc="left",
             weight="bold", fontsize=9, pad=8, path_effects=OUTLINE)

# ---- B: 2x2 means with bootstrap CI
ax = fig.add_subplot(gs[0, 1])
labels = ["beta-tr.\n\u00d7 beta", "beta-tr.\n\u00d7 dcic", "dcic-tr.\n\u00d7 beta", "dcic-tr.\n\u00d7 dcic"]
keys = [("beta-trained", "beta2020"), ("beta-trained", "dcic2021"),
        ("dcic-trained", "beta2020"), ("dcic-trained", "dcic2021")]
means_raw = [S23[(S23.quantity == "score") & (S23.arm == a) & (S23.reference == r) & (N == "raw")].point_estimate.iloc[0]
             for a, r in keys]
means_res = [S23[(S23.quantity == "score") & (S23.arm == a) & (S23.reference == r) & (N == "removed")].point_estimate.iloc[0]
             for a, r in keys]
x = np.arange(4)
ax.bar(x - 0.19, means_raw, 0.36, color=BLUE, label="raw")
ax.bar(x + 0.19, means_res, 0.36, color=ORANGE, label="after gene-mean removal")
for xi, (a, b) in enumerate(zip(means_raw, means_res)):
    # When the two bars are nearly the same height the labels would run into each
    # other horizontally, so the lower one is dropped below its own bar top.
    if abs(a - b) < 0.022:
        ax.text(xi - 0.19, a + 0.006, f"{a:.3f}", ha="center", **ink(6.8, bold=True))
        ax.text(xi + 0.19, max(a, b) + 0.040, f"{b:.3f}", ha="center", **ink(6.8, bold=True))
    else:
        ax.text(xi - 0.19, a + 0.006, f"{a:.3f}", ha="center", **ink(6.8, bold=True))
        ax.text(xi + 0.19, b + 0.006, f"{b:.3f}", ha="center", **ink(6.8, bold=True))
ax.set_xticks(x)
ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel("Drug-equal-weight\nmean Pearson")
ax.set_ylim(0, max(means_raw) * 1.34)
ax.legend(frameon=False, loc="upper right", fontsize=7.5)
ax.set_title("B  Training state \u00d7 reference", loc="left", weight="bold", fontsize=9, pad=8, path_effects=OUTLINE)

# ---- C: gene-level background
# The controlled-model scores come from S23 (`score` rows, already drug-equal-weight
# means with bootstrap CIs); the gene-mean baseline comes from S24 (same drugs, same
# metric), so the two bars are directly comparable. S4 is DepMap-only and is NOT used here.
ax = fig.add_subplot(gs[1, 0])
refs = ["beta2020", "dcic2021"]
cm_mean = [S23[(S23.quantity == "score") & (S23.arm == "beta-trained") & (S23.reference == r) & (N == "raw")].point_estimate.iloc[0]
           for r in refs]
gb_mean = [float(S24[(S24.predictor == "gene_mean_baseline") & (S24.analysis == "raw")
                     & (S24.reference == r)].pearson.mean()) for r in refs]
x = np.arange(len(refs))
w = 0.34
for i, r in enumerate(refs):
    ax.bar(i - w / 2, cm_mean[i], w, color=BLUE, label="controlled model" if i == 0 else None)
    ax.bar(i + w / 2, gb_mean[i], w, color=LIGHT, label="gene-mean baseline" if i == 0 else None)
    ax.text(i - w / 2, cm_mean[i] + 0.008, f"{cm_mean[i]:.3f}", ha="center", **ink(6.8, bold=True))
    ax.text(i + w / 2, gb_mean[i] + 0.008, f"{gb_mean[i]:.3f}", ha="center", **ink(6.8))
    # A ratio of two correlations is not a share of explained variance, so no
    # percentage is drawn. The two absolute scores are the whole content of this
    # panel; the ratio is left to the caption, which is where estimand wording
    # belongs. The value is still recorded in the source-data CSV for reference.
    rec("C", f"controlled model mean ({r})", cm_mean[i])
    rec("C", f"gene-mean baseline mean ({r})", gb_mean[i],
        baseline_pct_of_model=(100 * gb_mean[i] / cm_mean[i]) if cm_mean[i] else np.nan)
ax.set_xticks(x)
ax.set_xticklabels(refs)
ax.set_ylabel("Drug-equal-weight\nmean Pearson")
ax.set_ylim(0, max(max(cm_mean), max(gb_mean)) * 1.30)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0.0, 1.005),
          fontsize=7.5, ncol=2, borderaxespad=0.0, columnspacing=1.2)
ax.set_title("C  Model vs gene-mean baseline (Pearson)", loc="left",
             weight="bold", fontsize=9, pad=20, path_effects=OUTLINE)

# ---- D: the interaction, both datasets, one estimand
ax = fig.add_subplot(gs[1, 1])
rows = ["DepMap\n2 neural nets", "LINCS\nmodel"]
raw_pts = [depmap_raw_pt, lincs_raw_pt]
res_pts = [depmap_res_pt, lincs_res_pt]
raw_err = [[depmap_raw_pt - depmap_raw_lo, depmap_raw_hi - depmap_raw_pt],
           [lincs_raw_pt - lincs_raw_lo, lincs_raw_hi - lincs_raw_pt]]
res_err = [[depmap_res_pt - depmap_res_lo, depmap_res_hi - depmap_res_pt],
           [lincs_res_pt - lincs_res_lo, lincs_res_hi - lincs_res_pt]]
y = np.arange(2)[::-1].astype(float)
bh = 0.30
_x0 = -0.150
_x1 = 0.560
ax.barh(y + bh / 2, raw_pts, bh, color=BLUE, label="raw")
ax.barh(y - bh / 2, res_pts, bh, color=ORANGE, label="gene-mean removed")

# Error bars drawn with explicit errorbar() rather than barh(xerr=...).
# Two reasons:
#   1. xerr= takes SYMMETRIC half-widths. Every interval here is asymmetric --
#      DepMap residualized is [0.004707, 0.004621] below/above the point -- so
#      xerr= would silently misstate it.
#   2. The LINCS intervals (+/-0.012 on a 0.4-wide axis) are too short to read as
#      whiskers; they need a cap and a visible line to be legible at print size.
# The values below are the authoritative ones (S23 for LINCS, S6 for DepMap).
_LIN = [('lincs', lincs_raw_pt, lincs_raw_lo, lincs_raw_hi, BLUE, +1),
        ('lincs', lincs_res_pt, lincs_res_lo, lincs_res_hi, ORANGE, -1),
        ('depmap', depmap_raw_pt, depmap_raw_lo, depmap_raw_hi, BLUE, +1),
        ('depmap', depmap_res_pt, depmap_res_lo, depmap_res_hi, ORANGE, -1)]
# No per-bar value text. Four blocks of "estimate + 95% CI" inside a 4.5-inch
# panel either collide with the bars or need columns so wide the bars vanish;
# three earlier layouts all did one or the other. The numbers are already in the
# panel footnote below the figure, so the panel itself keeps only the geometry
# (bar length, whisker, zero line) and reads at a glance.
for _ds, pt, lo, hi, col, side in _LIN:
    yv = (y[1] if _ds == 'lincs' else y[0]) + side * bh / 2
    ax.errorbar([pt], [yv],
                xerr=[[pt - lo], [hi - pt]],
                fmt='none', ecolor=col, elinewidth=1.2, capsize=3.2, capthick=1.2,
                zorder=3)

ax.axvline(0, color=DARK, lw=1.1, zorder=1.5)
ax.set_yticks(y)
ax.set_yticklabels(rows, fontsize=7.5)
ax.set_xlim(-0.022, 0.318)
ax.set_ylim(-0.55, 1.62)
ax.set_xlabel("Training \u00d7 reference interaction  I")
ax.legend(frameon=False, loc="upper right", fontsize=7.5)
ax.set_title("D  Interaction I, two datasets", loc="left", weight="bold", fontsize=9, pad=8, path_effects=OUTLINE)

rec("D", "DepMap interaction (raw)", depmap_raw_pt, ci_low=depmap_raw_lo, ci_high=depmap_raw_hi)
rec("D", "DepMap interaction (residualized)", depmap_res_pt, ci_low=depmap_res_lo, ci_high=depmap_res_hi)
rec("D", "LINCS interaction (raw)", lincs_raw_pt, ci_low=lincs_raw_lo, ci_high=lincs_raw_hi,
    n=lincs_rounds)
rec("D", "LINCS interaction (residualized)", lincs_res_pt, ci_low=lincs_res_lo, ci_high=lincs_res_hi,
    n=lincs_rounds)
rec("D", "LINCS share of raw interaction retained (%)", lincs_keep)
rec("D", "DepMap residualized CI contains zero", int(depmap_res_lo <= 0 <= depmap_res_hi))

fig.text(0.020, 0.130,
         f'D, interaction I (estimate, 95% CI):  LINCS before {lincs_raw_pt:+.4f} '
         f'[{lincs_raw_lo:.4f}, {lincs_raw_hi:.4f}];  after {lincs_res_pt:+.4f} '
         f'[{lincs_res_lo:.4f}, {lincs_res_hi:.4f}].\n'
         f'DepMap before {depmap_raw_pt:+.5f} [{depmap_raw_lo:.5f}, {depmap_raw_hi:.5f}];  '
         f'after {depmap_res_pt:+.5f} [{depmap_res_lo:.5f}, {depmap_res_hi:.5f}];  '
         f'the 95% CI includes zero.\nThe retained percentage is for orientation only: a ratio of '
         f'two difference-of-differences estimates inherits the noise of\nboth, so no interval is '
         f'attached to it.',
         fontsize=7.0, color=GRAY, va="top", linespacing=1.5)

fig.savefig(F / "fig4.pdf")
fig.savefig(F / "fig4.png", dpi=600)
plt.close(fig)
print("  wrote fig4")

pd.DataFrame(plotdata).to_csv(O / "Figure_summary_values_fig4.csv", index=False)
print("  wrote Figure_summary_values_fig4.csv")
