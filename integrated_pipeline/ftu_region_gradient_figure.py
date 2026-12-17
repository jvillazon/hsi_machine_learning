"""Corticomedullary variation of biomarkers within one FTU and its CODEX clusters (prototype).

For each feature in FEATURES, three panels side by side:
  A  region violins   : the FTU's ROIs (wide) and its clusters' cells (narrow) in each region, OC -> IM. With
                        CLUSTER_REGIONS_ONLY, regions without any of the clusters are dropped from every panel;
                        a cluster absent from a kept region is marked "n.d.". Brackets = significant adjacent-region steps of the FTU (none drawn for n.s.), stars =
                        q_BY bin from Region_FTU (significant: q_BY < 0.05 and |delta| > 0.147); A_ANNOTATION switches to labels.
  B  binned trend     : like the explorer's Tissue gradient tab. Within each region, the FTU's ROIs are ordered along
                        spatial_cm_coordinate and split into SUB_BINS equal-count bins; median +/- IQR per bin, one line per
                        kidney. Same brackets as A; same regions as A.
  C  vs other FTUs    : every FTU's pooled median +/- IQR in every region it occupies; the focal FTU only in the regions
                        where its clusters exist. Above the focal FTU: stars + arrow + the nearest EARLIER region (cortex ->
                        medulla) it is significantly higher (up) or lower (down) than, from Region_FTU. Text: gradient-screen rho per kidney, delta-rho vs other FTUs, q.
No new statistics: stars and rho come from the input tables; B and C only summarise the values (median, IQR).
"""
import os, math
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

# =============================== SETTINGS ===============================
UP = Path(os.environ.get("FTU_UPLOADS", r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\FTU_DATA"))
FTU_ROIS = UP / os.environ.get("F_ROIS", "enriched_FTU_rois-k5_processed_12_09_26.parquet")
CELLS = UP / os.environ.get("F_CELLS", "enriched_cells_rois-k5_processed_12_09_26.parquet")
REGION_FTU = UP / os.environ.get("F_REGION_FTU", "Region_FTU_dunns_posthoc_fdr_by_cliffs_delta.parquet")        # regions within FTU
REGION_CL = UP / os.environ.get("F_REGION_CL", "Region_Label-cells-dunns_posthoc_fdr_by_cliffs_delta.parquet")   # regions within cluster
FTU_REGION = UP / os.environ.get("F_FTU_REGION", "FTU_Region_dunns_posthoc_fdr_by_cliffs_delta.parquet")        # FTUs within region
TRAJ = UP / os.environ.get("F_TRAJ", "all_ftus_vs_others_trajectory_screen_12_09_26.parquet")                  # gradient screen

FOCAL, FOCAL_SHORT, CLUSTERS = "TAL", "TAL", [8, 9, 10]
FEATURES = [("Lipid_Unsaturation", "Lipid unsaturation", "scaled, IQR"),
            ("Collagen_Thickness", "Collagen thickness", "scaled, IQR")]
REGIONS = [("outer cortex", "OC"), ("inner cortex", "IC"), ("outer stripe", "OS"), ("inner stripe", "IS"), ("inner medulla", "IM")]
KIDNEYS = {"S21-K21_198_3": ("S21", "#2f6fc0"), "S24-K21_273_3": ("S24", "#e0812f")}   # colours as in the explorer tab
SUB_BINS = 4
MIN_N = 5               # fewer values than this in a region/bin: not drawn
CLUSTER_REGIONS_ONLY = True   # keep only regions where at least one of CLUSTERS has >= MIN_N cells (all panels, all stars)
SIG_DELTA = 0.147
A_ANNOTATION = "brackets"   # panel A: "brackets" (adjacent-region steps, as in B) or "nearest" (labels as in C, both directions)

# ---- output ----
SAVE_COMBINED = True        # one figure with all panels (preview)
SAVE_SPLIT = True           # every panel x feature as its own file, for arranging in another program
SPLIT_FORMAT = "png"        # "png", "svg" or "pdf"
SPLIT_DPI = 300             # png only
SPLIT_TITLES = True         # keep the "A  ..." panel titles in the split files
SPLIT_LEGENDS = True        # draw the violin / kidney legend under each split A and B panel
SPLIT_YLABEL = True         # y-axis label on every split panel (the combined figure only labels A)
SPLIT_AX = {"A": (3.4, 2.2), "B": (2.4, 2.2), "C": (3.3, 2.2)}   # plot-area size in inches (width, height); fixed, whatever the font size
OUT = Path(f"{FOCAL_SHORT}_region_gradient_prototype.png")             # combined figure
OUT_DIR = Path(f"{FOCAL_SHORT}_region_panels")                         # split files

# ---- fonts ----
FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]    # first one installed is used; edit freely
SVG_EDITABLE_TEXT = True                               # svg/pdf keep live text (editable in Illustrator / Inkscape / Affinity)
FONT = dict(base=8, small=7.5, tick=7)                 # pt: base = titles, axis labels; small = legends; tick = ticks, stars, notes
PANEL_FONT = {"A": None, "B": None, "C": None}         # split files only: e.g. {"A": dict(base=9, small=8.5, tick=8)}; None = use FONT
FTU_COLORS = {"Glom": "#eb2d13", "PT": "#0a8416", "TAL": "#840a62", "DCT": "#ebd613", "CD": "#0e52b7"}
FTU_DISPLAY = {"Glom": "GL"}
CLUSTER_COLORS = {8: "#840a62", 9: "#f47ad2", 10: "#ffaaff"}
CLUSTER_PROTEINS = {8: "NaK/UMOD", 9: "UMOD (i)", 10: "UMOD (ii)"}
# ========================================================================

RN = [r for r, _ in REGIONS]; RA = dict(REGIONS)
RN_ALL, RA_ALL = list(RN), dict(RA)   # every region (panel C x-axis: other FTUs keep all their regions)
feats = [f for f, _, _ in FEATURES]
R = pd.read_parquet(FTU_ROIS, columns=["Label", "Region", "Sample_ID", "spatial_cm_coordinate"] + feats)
C = pd.read_parquet(CELLS, columns=["Label", "Region", "Sample_ID"] + feats)
C = C[C.Label.isin([f"Cluster{c}" for c in CLUSTERS])]
if CLUSTER_REGIONS_ONLY:
    _cnt = C.groupby(["Region", "Label"]).size()
    REGIONS = [(r, a) for r, a in REGIONS if any(_cnt.get((r, f"Cluster{c}"), 0) >= MIN_N for c in CLUSTERS)]
    RN = [r for r, _ in REGIONS]; RA = dict(REGIONS)
cols = ["item", "Label", "A", "B", "cliffs_delta", "q_fdr_by"]
RF = pd.read_parquet(REGION_FTU, columns=cols)
FR = pd.read_parquet(FTU_REGION, columns=["item", "Region", "A", "B", "cliffs_delta", "q_fdr_by"])
TJ = pd.read_parquet(TRAJ)


def qfmt(q):
    return next((f"≤ {b:g}" for b in (1e-4, 1e-3, 1e-2, 0.05) if q <= b), f"{q:.2f}")


def stars(q):
    return "" if q is None or not np.isfinite(q) else "****" if q <= 1e-4 else "***" if q <= 1e-3 else "**" if q <= 1e-2 else "*" if q < 0.05 else ""


def region_step(item, a, b):
    """delta (b vs a, > 0 = higher in b) and q for the FTU between regions a and b, from Region_FTU."""
    z = RF[(RF["item"] == item) & (RF.Label == FOCAL) & (((RF.A == a) & (RF.B == b)) | ((RF.A == b) & (RF.B == a)))]
    if z.empty: return None
    r = z.iloc[0]; d = r.cliffs_delta if r.B == a else -r.cliffs_delta
    return d, r.q_fdr_by, (r.q_fdr_by < 0.05) and abs(d) > SIG_DELTA


def nearest_sig(item, r):
    """For region r: the nearest shown region (by position along the axis) that r is significantly higher than, and the
    nearest one it is significantly lower than. Returns labels like '****↑IC'."""
    have = [x for x in RN if R[(R.Label == FOCAL) & (R.Region == x)][item].notna().sum() >= MIN_N]
    if r not in have: return []
    out = {}
    for o in sorted((x for x in have if x != r), key=lambda x: (abs(RN.index(x) - RN.index(r)), RN.index(x))):
        st = region_step(item, o, r)                  # delta > 0: r higher than o
        if not st or not st[2]: continue
        k = "up" if st[0] > 0 else "down"
        out.setdefault(k, (f"{stars(st[1])}{'↑' if k == 'up' else '↓'}{RA[o]}", o, st[0], st[1]))
    return [out[k] for k in ("up", "down") if k in out]


def adjacent_steps(item):
    """Steps between neighbouring shown regions that both hold the FTU: (a, b, delta b vs a, q, significant)."""
    have = [r for r in RN if R[(R.Label == FOCAL) & (R.Region == r)][item].notna().sum() >= MIN_N]
    out = []
    for a, b in zip(have[:-1], have[1:]):
        st = region_step(item, a, b)
        if st: out.append((a, b) + st)
    return out


def nearest_previous(item, r):
    """For region r: the nearest region BEFORE it (cortex -> medulla, among the shown FTU regions) that r is significantly
    higher than, and the nearest earlier one it is significantly lower than."""
    have = [x for x in RN if R[(R.Label == FOCAL) & (R.Region == x)][item].notna().sum() >= MIN_N]
    if r not in have: return []
    out = {}
    for o in reversed(have[:have.index(r)]):          # nearest earlier region first
        st = region_step(item, o, r)
        if not st or not st[2]: continue
        k = "up" if st[0] > 0 else "down"
        out.setdefault(k, (f"{stars(st[1])}{'↑' if k == 'up' else '↓'}{RA_ALL[o]}", o, st[0], st[1]))
    return [out[k] for k in ("up", "down") if k in out]

plotted, labels = [], []


def bracket(ax, x0, x1, y, h, st, F):
    ax.plot([x0, x0, x1, x1], [y - h, y, y, y - h], color="0.25", lw=0.7)
    ax.text((x0 + x1) / 2, y, st, ha="center", va="bottom", fontsize=F["tick"], fontweight="bold")


def rc_for(F):
    return {"font.family": "sans-serif", "font.sans-serif": FONT_FAMILY,
            "svg.fonttype": "none" if SVG_EDITABLE_TEXT else "path", "pdf.fonttype": 42 if SVG_EDITABLE_TEXT else 3,
            "font.size": F["base"], "axes.labelsize": F["base"], "xtick.labelsize": F["tick"], "ytick.labelsize": F["tick"],
            "legend.fontsize": F["small"], "axes.spines.top": False, "axes.spines.right": False,
            "xtick.major.size": 2.5, "ytick.major.size": 2.5}


def draw_brackets(ax, item, xpos, hi, span, F):
    shown = [s_ for s_ in adjacent_steps(item) if s_[4]]          # non-significant steps get no bracket
    for i, (a, b_, d, q, sig) in enumerate(shown):
        bracket(ax, xpos[a], xpos[b_], hi + span * (0.08 + 0.13 * (i % 2)), span * 0.03, stars(q), F)


def label_regions(ax, item, xpos, F, finder=None, color="#222222", two_line=False):
    """Nearest-significant labels above each region (axes-fraction height, so they never touch the data)."""
    for r in RN:
        for j, (t, o, d, q) in enumerate((finder or nearest_sig)(item, r)):
            shown = t.replace("↑", "\n↑").replace("↓", "\n↓") if two_line else t   # stars above, arrow + region below
            ax.text(xpos[r], 1.01 + (0.16 if two_line else 0.08) * j, shown, linespacing=1.0, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=F["tick"], fontweight="bold", color=color, clip_on=False)
            labels.append(dict(feature=item, region=r, vs=o, delta=d, q_fdr_by=q, label=t))


def legend_A():
    h = [plt.Rectangle((0, 0), 1, 1, fc=FTU_COLORS[FOCAL], ec="0.3", lw=0.4, label=f"{FOCAL_SHORT} (ROIs)")]
    return h + [plt.Rectangle((0, 0), 1, 1, fc=CLUSTER_COLORS[c], ec="0.3", lw=0.4, label=CLUSTER_PROTEINS[c]) for c in CLUSTERS]


def legend_B():
    return [Line2D([0], [0], color=kc, marker="o", ms=2.5, lw=1.0, label=kn) for kn, kc in KIDNEYS.values()]


def draw_A(ax, f, title, unit, F, with_title, pad):
    groups = [("F", FOCAL)] + [("C", c) for c in CLUSTERS]
    gw = 0.95; offs = np.linspace(-0.3, 0.3, len(groups))
    allv, xf = [], {}
    for ri, r in enumerate(RN):
        for (typ, key), dx in zip(groups, offs):
            xp = ri * 1.0 + dx * gw
            v = (R[(R.Label == key) & (R.Region == r)][f] if typ == "F" else C[(C.Label == f"Cluster{key}") & (C.Region == r)][f]).dropna().values
            if typ == "F": xf[r] = xp
            if len(v) < MIN_N:
                ax.text(xp, 0, "n.d.", ha="center", va="center", fontsize=F["tick"], color="0.55", rotation=90); continue
            q1, q3 = np.percentile(v, [25, 75]); iqr = q3 - q1
            vt = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
            colr = FTU_COLORS[FOCAL] if typ == "F" else CLUSTER_COLORS[key]
            b = ax.violinplot([vt], positions=[xp], widths=0.2 if typ == "F" else 0.14, showextrema=False)["bodies"][0]
            b.set_facecolor(colr); b.set_alpha(1); b.set_edgecolor("0.3"); b.set_linewidth(0.4)
            ax.hlines(np.median(v), xp - 0.08, xp + 0.08, color="k", lw=1.0, zorder=4)
            allv.append(vt)
            plotted.append(dict(feature=f, panel="A", group=key, region=r, n=len(v), median=np.median(v), q25=q1, q75=q3))
    lo = min(a.min() for a in allv); hi = max(a.max() for a in allv); span = hi - lo
    if A_ANNOTATION == "nearest":
        label_regions(ax, f, xf, F); ax.set_ylim(lo - span * 0.05, hi + span * 0.05)
    else:
        draw_brackets(ax, f, xf, hi, span, F); ax.set_ylim(lo - span * 0.05, hi + span * 0.42)
    ax.set_xticks(range(len(RN))); ax.set_xticklabels([RA[r] for r in RN])
    for ri in range(1, len(RN)): ax.axvline(ri - 0.5, color="0.9", lw=0.5, zorder=0)
    if with_title: ax.set_title(f"A  {FOCAL_SHORT} ROIs and clusters by region", loc="left", fontsize=F["base"], pad=pad)


def draw_B(ax, f, title, unit, F, with_title, pad):
    yv = []
    for sid, (kn, kc) in KIDNEYS.items():
        xs, med, q1s, q3s = [], [], [], []
        for ri, r in enumerate(RN):
            d = R[(R.Label == FOCAL) & (R.Region == r) & (R.Sample_ID == sid)][[f, "spatial_cm_coordinate"]].dropna()
            if len(d) < MIN_N * SUB_BINS:
                if len(d) >= MIN_N:        # too few for sub-bins: one point for the region
                    xs.append(ri); med.append(d[f].median()); q1s.append(d[f].quantile(.25)); q3s.append(d[f].quantile(.75))
                    plotted.append(dict(feature=f, panel="B", group=kn, region=r, bin=0, n=len(d), median=med[-1], q25=q1s[-1], q75=q3s[-1]))
                continue
            d = d.sort_values("spatial_cm_coordinate")
            for k, part in enumerate(np.array_split(d[f].values, SUB_BINS)):
                xs.append(ri - 0.5 + (k + 0.5) / SUB_BINS); med.append(np.median(part))
                q1s.append(np.percentile(part, 25)); q3s.append(np.percentile(part, 75))
                plotted.append(dict(feature=f, panel="B", group=kn, region=r, bin=k + 1, n=len(part), median=med[-1], q25=q1s[-1], q75=q3s[-1]))
        ax.fill_between(xs, q1s, q3s, color=kc, alpha=0.15, lw=0)
        ax.plot(xs, med, "-o", color=kc, ms=2.5, lw=1.0, label=kn)
        yv += q1s + q3s
    lo, hi = min(yv), max(yv); span = hi - lo
    draw_brackets(ax, f, {r: i for i, r in enumerate(RN)}, hi, span, F)
    ax.set_ylim(lo - span * 0.05, hi + span * 0.42)
    for ri in range(1, len(RN)): ax.axvline(ri - 0.5, color="0.9", lw=0.5, zorder=0)
    ax.set_xticks(range(len(RN))); ax.set_xticklabels([RA[r] for r in RN]); ax.set_xlim(-0.6, len(RN) - 0.4)
    if with_title: ax.set_title(f"B  {FOCAL_SHORT} ROIs: median ± IQR along the axis", loc="left", fontsize=F["base"], pad=pad)


def draw_C(ax, f, title, unit, F, with_title, pad):
    yv, ends = [], []
    for ftu in ["Glom", "PT", "DCT", "CD", FOCAL] if FOCAL not in ["Glom", "PT", "DCT", "CD"] else ["Glom", "PT", "TAL", "DCT", "CD"]:
        xs, med, q1s, q3s = [], [], [], []
        for ri, r in enumerate(RN_ALL):
            if ftu == FOCAL and r not in RN: continue     # focal FTU only where its clusters exist
            v = R[(R.Label == ftu) & (R.Region == r)][f].dropna()
            if len(v) < MIN_N: continue
            xs.append(ri); med.append(v.median()); q1s.append(v.quantile(.25)); q3s.append(v.quantile(.75))
            plotted.append(dict(feature=f, panel="C", group=ftu, region=r, n=len(v), median=med[-1], q25=q1s[-1], q75=q3s[-1]))
        on = ftu == FOCAL
        col = FTU_COLORS[ftu] if on else "0.6"
        if on: ax.fill_between(xs, q1s, q3s, color=col, alpha=0.15, lw=0)
        ax.plot(xs, med, "-o", color=col, ms=3 if on else 2, lw=1.4 if on else 0.8, zorder=3 if on else 2)
        if xs: ends.append([xs[-1] + 0.12, med[-1], FTU_DISPLAY.get(ftu, ftu), col if on else "0.4", on])
        yv += (q1s + q3s) if on else med
    lo, hi = min(yv), max(yv); span = hi - lo
    ends.sort(key=lambda e: (e[0], e[1]))           # end-of-line labels, nudged apart when they would overlap
    for i in range(1, len(ends)):
        if abs(ends[i][0] - ends[i - 1][0]) < 0.5 and ends[i][1] - ends[i - 1][1] < span * 0.09:
            ends[i][1] = ends[i - 1][1] + span * 0.09
    for x_, y_, lab, c_, on in ends:
        ax.text(x_, y_, lab, va="center", fontsize=F["tick"], color=c_, fontweight="bold" if on else "normal")
    # focal FTU: stars + arrow + the nearest EARLIER region (toward the cortex) it is significantly higher / lower than
    label_regions(ax, f, {r: RN_ALL.index(r) for r in RN}, F, finder=nearest_previous, color=FTU_COLORS[FOCAL], two_line=True)
    t = TJ[(TJ.feature == f) & (TJ.target == FOCAL)]
    if not t.empty:
        t = t.iloc[0]
        rk = ", ".join(f"{KIDNEYS[s][0]} {t[f'rho_{s}']:+.2f}" for s in KIDNEYS if f"rho_{s}" in t)
        ax.text(0.02, 0.98, f"ρ {rk}; meta q_BY {qfmt(t.meta_q_fdr_by)}\nΔρ vs other FTUs {t.median_delta_rho:+.2f}; "
                f"q_spec {qfmt(t.meta_q_fdr_specificity)}", transform=ax.transAxes, va="top", fontsize=F["tick"], color="#444444")
    ax.set_ylim(lo - span * 0.05, hi + span * 0.45)
    ax.set_xticks(range(len(RN_ALL))); ax.set_xticklabels([RA_ALL[r] for r in RN_ALL]); ax.set_xlim(-0.4, len(RN_ALL) - 0.1)
    if with_title: ax.set_title(f"C  {FOCAL_SHORT} vs other FTUs (median per region)", loc="left", fontsize=F["base"], pad=pad)


DRAW = {"A": draw_A, "B": draw_B, "C": draw_C}

# ---------------- combined figure ----------------
if SAVE_COMBINED:
    with plt.rc_context(rc_for(FONT)):
        fig, axes = plt.subplots(len(FEATURES), 3, figsize=(4.0 + 1.6 * len(RN), 2.9 * len(FEATURES)), gridspec_kw=dict(width_ratios=[1.45, 1, 1]))
        axes = np.atleast_2d(axes)
        for fi, (f, title, unit) in enumerate(FEATURES):
            for pi, pn in enumerate("ABC"):
                DRAW[pn](axes[fi, pi], f, title, unit, FONT, fi == 0, 24)
            axes[fi, 0].set_ylabel(f"{title}\n({unit})")
        for ax in axes[-1]: ax.set_xlabel("region (cortex → medulla)")
        axes[-1, 0].legend(handles=legend_A(), loc="upper left", ncol=4, frameon=False, fontsize=FONT["tick"], handlelength=1, columnspacing=0.8, bbox_to_anchor=(0, -0.3))
        axes[-1, 1].legend(handles=legend_B(), loc="upper left", ncol=2, frameon=False, fontsize=FONT["tick"], handlelength=1.2, bbox_to_anchor=(0, -0.3))
        fig.tight_layout(w_pad=1.5, h_pad=1.2)
        fig.savefig(OUT, dpi=300, bbox_inches="tight")
        plt.close(fig)

# ---------------- split files: one panel x feature each, fixed plot-area size ----------------
if SAVE_SPLIT:
    OUT_DIR.mkdir(exist_ok=True)
    for f, title, unit in FEATURES:
        for pn in "ABC":
            F = PANEL_FONT.get(pn) or FONT
            w, h = SPLIT_AX[pn]
            with plt.rc_context(rc_for(F)):
                fig = plt.figure(figsize=(w + 1.0, h + 1.2))
                ax = fig.add_axes([0.8 / (w + 1.0), 0.6 / (h + 1.2), w / (w + 1.0), h / (h + 1.2)])   # fixed plot area in inches
                DRAW[pn](ax, f, title, unit, F, SPLIT_TITLES, 24 if pn == "C" else 8)
                ax.set_xlabel("region (cortex → medulla)")
                if SPLIT_YLABEL: ax.set_ylabel(f"{title}\n({unit})")
                if SPLIT_LEGENDS and pn in "AB":
                    ax.legend(handles=legend_A() if pn == "A" else legend_B(), loc="upper left", ncol=4 if pn == "A" else 2, frameon=False,
                              fontsize=F["tick"], handlelength=1.1, columnspacing=0.8, bbox_to_anchor=(0, -0.62 / h))
                fig.savefig(OUT_DIR / f"{FOCAL_SHORT}_{pn}_{f}.{SPLIT_FORMAT}", dpi=SPLIT_DPI, bbox_inches="tight")
                plt.close(fig)

pd.DataFrame(plotted).drop_duplicates().to_csv(OUT.with_suffix(".csv"), index=False)
pd.DataFrame(labels).drop_duplicates().to_csv(OUT.with_name(OUT.stem + "_labels.csv"), index=False)   # every region label with its delta and q
