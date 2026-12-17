"""FTU state figure: altered vs reference state, for the FTU as a whole and within each overlapping CODEX cluster.

Companion to ftu_marker_figure.py (same marker rows, fonts, colours and fixed-size panel saving). Nothing is re-tested: every delta,
confidence interval and q comes from the existing Dunn post hoc tables grouped by Visium lineage (lineage_top1):
  FTU level     lineage_top1_FTU_dunns_posthoc_fdr_cliffs_delta.parquet        (ROIs; facet Label=<FTU>)
  cluster level lineage_top1_Label-cell-dunns_posthoc_fdr_cliffs_delta_1.parquet (cells; facet Label=Cluster<n>)
Use the "_1" cell table (12_09_26): it matches enriched_cells_..._12_09_26 (the un-suffixed one is the older 12_05 run, its n differ).

A "pair" is one reference lineage and one altered lineage of the same segment, e.g. PT-S3 -> dPT-S3 / aPT-S3 / frPT-S3
(d = degenerative, a = adaptive, fr = failed repair). Cycling lineages are not used. delta = altered vs reference (> 0: higher in the altered state).
A cluster appears under a pair only if it holds >= MIN_N cells of BOTH lineages.

Panels, each saved as its own file in "<FIGURE>_state_panels/" at a fixed size in inches:
  a  dot plot       : rows = marker features (same as the marker figure); columns = for every pair, the FTU and its clusters;
                      dot colour = delta, size = q_BY bin, black outline = significant (q_BY < 0.05 and |delta| > 0.147)
  b  split violins  : per feature; left half = reference (darker), right half = altered; FTU ROIs first, then each cluster.
                      A lane on top of every violin panel (same x positions) shows Cliff's delta (altered vs reference) with the post hoc
                      table's 95 % CI, so the effect is readable even when the medians look alike; black outline = significant (q_BY < 0.05 and |delta| > 0.147), no outline = not;
                      stars above the lane = q_BY bin (significant only)
Violin files are separated by segment: one file per feature and reference lineage (e.g. PT-S1 and PT-S3 each get their own file).
A unit with fewer than MIN_N cells/ROIs in either lineage is simply left out of that violin panel (no "n.d." placeholder).
Set VIOLIN_LAYOUT = "per_pair" (one file per feature and altered lineage) or "all" (every pair in one file) to change this.
Before plotting, the n in the post hoc tables is compared with the n in the data files (CHECK_N) so a table from another run is flagged.
Choose the FTU with the FIGURE setting or the STATE_FIGURE environment variable: PT, TAL, DCT or CD.
"""
import math
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

# =============================== SETTINGS ===============================
DATA = Path(os.environ.get("FTU_DATA", r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\FTU_DATA"))
FTU_ROIS = DATA / os.environ.get("F_ROIS", "enriched_FTU_rois-k5_processed_12_09_26.parquet")
CELLS = DATA / os.environ.get("F_CELLS", "enriched_cells_rois-k5_processed_12_09_26.parquet")
FTU_STATE_STATS = DATA / os.environ.get("F_FTU_STATS", "lineage_top1_FTU_dunns_posthoc_fdr_by_cliffs_delta.parquet")
CLUSTER_STATE_STATS = DATA / os.environ.get("F_CL_STATS", "lineage_top1_Label-cell-dunns_posthoc_fdr_by_cliffs_delta.parquet")
ANNOTATIONS_DIR = Path(os.environ.get("FTU_ANN", r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\MALDI\annotations"))

FIGURE = os.environ.get("STATE_FIGURE", "PT")     # "PT", "TAL", "DCT" or "CD"
# FOCAL = FTU label in the ROI table; PAIRS = (reference lineage, altered lineage) exactly as in lineage_top1.
PRESETS = {
    "PT":  dict(FOCAL="PT", FOCAL_SHORT="PT", CLUSTERS=[2, 3, 4, 5],
                PAIRS=[("PT-S1", "dPT-S1"), ("PT-S1", "aPT-S1/S2"), ("PT-S1", "frPT-S1/S2"),
                       ("PT-S3", "dPT-S3"), ("PT-S3", "aPT-S3"), ("PT-S3", "frPT-S3")]),
    # TAL: only degenerative pairs have a segment-matched reference; aTAL1/aTAL2/frTAL have no matched reference lineage, so they are not paired
    # (add e.g. ("M-TAL", "aTAL1") yourself if you want that comparison).
    "TAL": dict(FOCAL="TAL", FOCAL_SHORT="TAL", CLUSTERS=[8, 9, 10],
                PAIRS=[("M-TAL", "dM-TAL"), ("C-TAL-A", "dC-TAL"), ("C-TAL-B", "dC-TAL")]),
    "DCT": dict(FOCAL="DCT", FOCAL_SHORT="DCT", CLUSTERS=[11],
                PAIRS=[("DCT1", "dDCT"), ("DCT1", "aDCT"), ("DCT1", "frDCT")]),
    "CD":  dict(FOCAL="CD", FOCAL_SHORT="DN", CLUSTERS=[16, 17, 12, 15, 13, 14],      # DN clusters in spatial order (cortical -> medullary)
                PAIRS=[("CCD-IC-A", "dCCD-IC-A"), ("OMCD-PC", "dOMCD-PC"), ("OMCD-IC-A", "dOMCD-IC-A"), ("IMCD", "dIMCD")]),
}
_P = PRESETS[FIGURE]
FOCAL, FOCAL_SHORT, CLUSTERS, PAIRS = _P["FOCAL"], _P["FOCAL_SHORT"], _P["CLUSTERS"], _P["PAIRS"]
MIN_N = 10                    # a unit (FTU or cluster) is shown for a pair only if it has >= MIN_N cells/ROIs of BOTH lineages
POINTS_BELOW = 15             # violin halves with fewer values are drawn as individual points
TRIM_OUTLIERS_IQR = 1.5       # Tukey fence for violin bodies (None to disable); the median still uses all data
STAR_REQUIRES_DELTA = True    # stars only where q_BY < 0.05 AND |delta| > SIG_DELTA
SIG_DELTA = 0.147
DELTA_YLIM = (-1, 1)          # y-range of the delta lane (Cliff's delta spans -1..1)
USE_MZ_LABELS = True          # dot-plot row labels as "(-) / (+) m/z <value>" from the annotation CSVs
SORT_BY_MZ = True
ION_RENAMES = {               # feature name exactly as in the data -> name to show (dot-plot rows and violin titles)
    # "PE 16:0_18:4 (-H)": "PE 34:4 (-H)",
}
COLOR_BY = "cluster"          # "cluster": each cluster in its palette colour; "ftu": every unit in the FTU colour
REF_DARKEN = 0.5              # reference = the unit colour darkened by this fraction (a dark unit colour is lightened for the altered half instead)

# ---- output ----
SAVE_SPLIT = True             # every panel as its own file in "<FIGURE>_state_panels/"
SAVE_COMBINED = False         # one very tall preview figure (dot plot + all violins as subplots); the panels are saved separately by default
SPLIT_FORMAT = "png"          # "png", "svg" or "pdf" (svg/pdf keep editable text, see SVG_EDITABLE_TEXT)
SPLIT_DPI = 300
VIOLIN_LAYOUT = "per_segment" # "per_segment": one file per feature and reference lineage (PT-S1, PT-S3, ...); "per_pair": one file per feature and altered lineage; "all": every pair in one file
SPLIT_VIOLIN_XTICKS = True
SPLIT_VIOLIN_HEADERS = True
SPLIT_LEGEND = True           # reference/altered key under each split violin file
SHOW_DELTA_LANE = True        # delta (altered vs reference) + 95 % CI lane on top of each violin panel
CHECK_N = "all"               # compare table n with data n for "all" plotted rows, only the violin features ("dist"), or None
N_TOL = (3, 0.02)             # a table n differing from the data n by more than max(3, 2 %) is reported

# ---- fonts and sizes (same behaviour as ftu_marker_figure.py) ----
FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]   # first one installed is used; match this in your editing software
SVG_EDITABLE_TEXT = True                              # svg/pdf keep live text
FONT = dict(base=8, small=7.5, tick=7)                # pt: titles/axis labels, legend/annotations, tick labels
DOT_FONT = FONT                                       # font sizes for the dot-plot file
VIOLIN_FONT = FONT                                    # font sizes for the violin files
DOT_COL_W, DOT_ROW_H = 0.25, 0.22                     # dot plot: inches per column and per row
VIOLIN_SLOT_W = 0.32                                  # violin/strip: inches per unit (FTU or cluster) slot
VIOLIN_AX_H = 2.0                                     # violin plot-area height (in)
DELTA_LANE_H = 0.6                                    # height of the delta lane above each violin panel (in)

# ---- PT marker set (manuscript PT section: cluster variance in PUFA PE/PS, PI, PE plasmalogens, CL, collagen) ----
# PE/PS and PI rows were chosen from the post hoc results by the criteria in the text (PUFA, PT elevated vs other FTUs;
# PI higher in PT-THY1+); plasmalogen PEs are the m/z listed in the text, matched to feature names via the annotation CSVs.
PT_GROUP_LABELS = {"PUFA PE": "PUFA PE", "PUFA PS": "PUFA PS", "PUFA PI": "PUFA PI", "PE plasmalogens": "PE plasmalogens",
                   "Cardiolipins": "CL", "Collagen": "SHG"}
PT_MARKER_GROUPS = [
    ("PUFA PE", ["PE 16:0_22:6 (-H) or PE 18:2_20:4 (-H)", "PE 16:1_20:4 and PE 16:0_20:5",
                 "PE 18:0_20:4 (-H) or PE 16:0_22:4 (-H) or PE 18:1_20:3 (-H)", "PE 18:2_18:2 (-H) or PE 16:0_20:4 (-H)",
                 "PE 36:4 (+H)", "PE 38:4 (+H) or PC 35:4 (+H)"]),
    ("PUFA PS", ["PS 16:0_20:4 (-H)", "PS 18:0_20:4 (-H)"]),
    ("PUFA PI", ["PI 16:0_20:4 (-H)", "PI 18:1_20:4 (-H)", "PI 38:6 (-H)", "PI 18:0_22:6 (-H)"]),
    ("PE plasmalogens", ["PE O-16:1_18:2 (-H)", "PE O-16:1_18:1 (-H)", "PE O-34:0 (-H)", "PE O-20:1_15:1 (-H)",
                         "PE O-18:2_18:1 (-H) or PE O-18:1_18:2 (-H)", "PE O-18:0_18:2 (-H) or PE O-18:1_18:1 (-H)",
                         "PE O-17:1_20:4 (-H)", "PE O-18:1_20:5 (-H) or PE O-18:2_20:4 (-H)",
                         "PE O-16:1_22:4 (-H) or PE O-18:1_20:4 (-H)", "PE O-18:1_22:5 (-H) or PE O-18:2_22:4 (-H)",
                         "PE O-20:1_20:4 (-H) or PE O-18:0_22:5 (-H) or PE O-18:1_22:4 (-H) or PE O-16:1_24:4 (-H)",
                         "PE O-24:5_28:7 (-H)"]),
    ("Cardiolipins", ["CL 18:2_18:2_18:2_18:2 (-H)", "CL 72:6 (-H)", "CL 74:9 (-H)"]),
    ("Collagen", ["Collagen_Thickness"]),
]
PT_DIST_FEATURES = [   # (column, y-axis title, unit); a title is overridden by ION_RENAMES when the column is listed there
    ("PE 16:0_22:6 (-H) or PE 18:2_20:4 (-H)", "PE 38:6 (−H)", "scaled, IQR"),
    ("PS 16:0_20:4 (-H)", "PS 36:4 (−H)", "scaled, IQR"),
    ("PI 16:0_20:4 (-H)", "PI 36:4 (−H)", "scaled, IQR"),
    ("PE O-18:1_22:5 (-H) or PE O-18:2_22:4 (-H)", "PE O-40:6 (−H)", "scaled, IQR"),
    ("CL 72:6 (-H)", "CL 72:6 (−H)", "scaled, IQR"),
    ("Collagen_Thickness", "Collagen thickness", "scaled, IQR"),
]

# ---- TAL / CD / DCT marker sets (same rows as ftu_marker_figure.py) ----
TAL_GROUP_LABELS = {"SHexCer 3O": "SHexCer 3O", "SHexCer 2O": "SHexCer 2O", "VLC-PUFA PC/PE": "VLC-PUFA PC/PE",
                    "PE/PI/PS <=6 DB": "PE/PI/PS ≤6 DB", "Optical": "Optical"}
TAL_MARKER_GROUPS = [
    ("SHexCer 3O", ["SHexCer 42:0;3O (-H)", "SHexCer 44:1;3O (-H)", "SHexCer 41:0;3O (-H)", "SHexCer 43:1;3O (-H)", "SHexCer 34:1;3O (-H)",
                    "SHexCer 43:2;3O (-H)", "SHexCer 36:1;3O (-H)", "SHexCer 40:1;3O (-H)", "SHexCer 42:2;3O (-H)"]),
    ("SHexCer 2O", ["SHexCer 26:1;2O (-H)", "SHexCer 41:1;2O (-H)", "SHexCer 40:1;2O (-H)"]),
    ("VLC-PUFA PC/PE", ["PC 46:9 (-CH3)", "PC 48:9 (-CH3)", "PC 48:10 (-CH3)", "PE 21:2_28:7 (-H)", "PE 51:10 (-H)", "PE O-24:5_28:7 (-H)"]),
    ("PE/PI/PS <=6 DB", ["PE 16:0_22:6 (-H) or PE 18:2_20:4 (-H)", "PS 16:0_20:4 (-H)", "PS 18:0_20:4 (-H)", "PI 16:0_20:4 (-H)",
                         "PI 38:6 (-H)", "PI 18:0_22:6 (-H)", "PI 40:4 (-H)", "PI 18:0_20:4 (-H) or PI 18:1_20:3 (-H)"]),
    ("Optical", ["Lipid_Unsaturation", "Collagen_Thickness"]),
]
TAL_DIST_FEATURES = [
    ("SHexCer 42:0;3O (-H)", "SHexCer 42:0;3O (−H)", "scaled, IQR"),
    ("SHexCer 34:1;3O (-H)", "SHexCer 34:1;3O (−H)", "scaled, IQR"),
    ("PC 48:10 (-CH3)", "PC 48:10 (−CH3)", "scaled, IQR"),
    ("PI 38:6 (-H)", "PI 38:6 (−H)", "scaled, IQR"),
    ("Lipid_Unsaturation", "Lipid unsaturation", "scaled, IQR"),
    ("Collagen_Thickness", "Collagen thickness", "scaled, IQR"),
]
CD_GROUP_LABELS = {"PC/PE": "PC/PE", "SM": "SM"}
CD_MARKER_GROUPS = [
    ("PC/PE", ["PC 34:1 (+H)", "PC 35:1 (+H) or PE 38:1 (+H)", "PE 18:0_18:1 (-H)"]),
    ("SM", ["SM 18:1;2O/24:1 (-CH3)", "SM 42:2;2O (+H)", "SM 18:2;2O/22:0 (-CH3) or SM 16:1;2O/24:1 (-CH3)", "SM 36:1;2O (+H)",
            "SM 18:2;2O/24:1 (-CH3)", "SM 34:1;2O (+H)", "SM 18:1;2O/16:0 (-CH3)", "SM 38:1;2O (+H)", "SM 40:0;2O (+Na)", "SM 44:5;2O (+H)"]),
]
CD_DIST_FEATURES = [
    ("PC 34:1 (+H)", "PC 34:1 (+H)", "scaled, IQR"),
    ("PC 35:1 (+H) or PE 38:1 (+H)", "PC 35:1 (+H)", "scaled, IQR"),
    ("PE 18:0_18:1 (-H)", "PE 36:1 (−H)", "scaled, IQR"),
    ("SM 34:1;2O (+H)", "SM 34:1;2O (+H)", "scaled, IQR"),
]
# DCT (manuscript "Distal Convoluted Tubules"): CL 72:6 / 72:8 / 74:9, ORR, C16-C18 LPC/LPE markers (LPS 26:1 lower),
# polyunsaturated lysophospholipids (trend lower), and the thinnest, most isotropic collagen
DCT_GROUP_LABELS = {"Cardiolipins": "CL", "Lysophospholipids": "Lyso-PL", "PUFA lyso": "PUFA lyso", "Optical / SHG": "Optical"}
DCT_MARKER_GROUPS = [
    ("Cardiolipins", ["CL 18:2_18:2_18:2_18:2 (-H)", "CL 72:6 (-H)", "CL 74:9 (-H)"]),
    ("Lysophospholipids", ["LPC 16:0/0:0 (+H)", "LPC 18:0 (+H)", "LPC 18:1 (+H)", "LPE 18:0 (-H)", "LPE 18:1 (-H)", "LPS 26:1 (-H)"]),
    ("PUFA lyso", ["LPC 20:4 (+H)", "LPE 18:2 (-H)", "LPE 20:4 (-H)"]),
    ("Optical / SHG", ["Redox", "Collagen_Thickness", "Collagen_Coherence"]),
]
DCT_DIST_FEATURES = [
    ("CL 72:6 (-H)", "CL 72:6 (−H)", "scaled, IQR"),
    ("Redox", "Optical redox ratio", "scaled, IQR"),
    ("LPC 18:0 (+H)", "LPC 18:0 (+H)", "scaled, IQR"),
    ("LPE 18:1 (-H)", "LPE 18:1 (−H)", "scaled, IQR"),
    ("Collagen_Thickness", "Collagen thickness", "scaled, IQR"),
    ("Collagen_Coherence", "Collagen coherence", "scaled, IQR"),
]

# ---------------- reference: names and colours (shared with ftu_marker_figure.py) ----------------
CLUSTER_PROTEINS = {1: "Podo, CD31", 2: "LRP2", 3: "AQP1, THY1", 4: "THY1", 5: "PROM1/VCAM1", 6: "AQP1, Cyto8 (i)",
                    7: "AQP1, Cyto8 (ii)", 8: "NaK/UMOD", 9: "UMOD (i)", 10: "UMOD (ii)", 11: "SLC12a3",
                    12: "Cyto8 (i)", 13: "Cyto8 (ii)", 14: "Cyto8 (iii)", 15: "Cyto8, Bcat", 16: "Cyto8, Bcat, Ecad",
                    17: "Cyto8, Ecad"}
CLUSTER_COLORS = {1: "#eb2d13", 2: "#0a8416", 3: "#10c922", 4: "#13eb28", 5: "#7af487", 6: "#84530a", 7: "#f4c37a",
                  8: "#840a62", 9: "#f47ad2", 10: "#ffaaff", 11: "#ebd613", 12: "#0a3b84", 13: "#0e52b7", 14: "#0e55ff",
                  15: "#1369eb", 16: "#478af0", 17: "#7aabf4"}
FTU_COLORS = {"PT": "#0a8416", "TAL": "#840a62", "DCT": "#ebd613", "DN": "#0e52b7"}
OPTICAL = {"Redox": "Optical redox ratio", "Lipid_Unsaturation": "Lipid unsaturation",
           "Collagen_Thickness": "Collagen thickness", "Collagen_Coherence": "Collagen coherence"}
Q_BINS = [(1e-4, 46, "\u2264 0.0001"), (1e-3, 30, "\u2264 0.001"), (1e-2, 18, "\u2264 0.01"), (5e-2, 9, "\u2264 0.05")]
STATE_NAME = {"d": "degenerative", "a": "adaptive", "fr": "failed repair"}
_SETS = {"PT": (PT_GROUP_LABELS, PT_MARKER_GROUPS, PT_DIST_FEATURES), "TAL": (TAL_GROUP_LABELS, TAL_MARKER_GROUPS, TAL_DIST_FEATURES),
         "CD": (CD_GROUP_LABELS, CD_MARKER_GROUPS, CD_DIST_FEATURES), "DCT": (DCT_GROUP_LABELS, DCT_MARKER_GROUPS, DCT_DIST_FEATURES)}
GROUP_LABELS, MARKER_GROUPS, DIST_FEATURES = _SETS[FIGURE]
# features added to every FTU's figure (dot-plot row group + violin panel) unless already present; edit or empty this list freely
EXTRA_FEATURES = [("Redox", "Optical redox ratio", "scaled, IQR")]
for _f, _t, _u in EXTRA_FEATURES:
    if _f not in [d[0] for d in DIST_FEATURES]: DIST_FEATURES = list(DIST_FEATURES) + [(_f, _t, _u)]
    if _f not in [i for _, L in MARKER_GROUPS for i in L]:       # join the optical group if there is one (avoids two one-row groups)
        g_opt = next((g for g, L in MARKER_GROUPS if any(i in OPTICAL for i in L)), None)
        if g_opt:
            MARKER_GROUPS = [(g, L + [_f] if g == g_opt else L) for g, L in MARKER_GROUPS]; GROUP_LABELS = {**GROUP_LABELS, g_opt: "Optical"}
        else:
            MARKER_GROUPS = list(MARKER_GROUPS) + [("Optical", [_f])]; GROUP_LABELS = {**GROUP_LABELS, "Optical": "Optical"}
# ========================================================================


def load_mz_lookup(ann_dir):
    lookup = {}
    neg_path, pos_path = ann_dir / "neg_annotations.csv", ann_dir / "pos_annotations.csv"
    if neg_path.exists():
        for _, r in pd.read_csv(neg_path, header=None, names=["name", "mz"]).drop_duplicates(subset="name").iterrows():
            lookup[str(r["name"]).strip()] = ("(-)", float(r["mz"]))
    if pos_path.exists():
        for _, r in pd.read_csv(pos_path).drop_duplicates(subset="name").iterrows():
            lookup[str(r["name"]).strip()] = ("(+)", float(r["mz"]))
    return lookup


MZ_LOOKUP = load_mz_lookup(ANNOTATIONS_DIR)


def short(i):
    if i in OPTICAL: return OPTICAL[i]
    if i == "CL 18:2_18:2_18:2_18:2 (-H)": return "CL 72:8 (18:2)\u2084"
    s = re.sub(r" \((?:[-+][^)]*)\)$", "", i.split(" or ")[0])
    return s + (" \u2026" if " or " in i else "")


def marker_label(i):
    if i in ION_RENAMES: return ION_RENAMES[i]
    if USE_MZ_LABELS and i in MZ_LOOKUP:
        mode, mz = MZ_LOOKUP[i]
        return f"{mode} m/z {mz:.3f}"
    return short(i)


def sig_stars(q):
    if q is None or pd.isna(q): return ""
    return "****" if q <= 1e-4 else "***" if q <= 1e-3 else "**" if q <= 1e-2 else "*" if q < 0.05 else ""


def group_items(L):
    if not SORT_BY_MZ: return L
    return [i for _, i in sorted(enumerate(L), key=lambda p: (0, MZ_LOOKUP[p[1]][1]) if p[1] in MZ_LOOKUP else (1, p[0]))]


def state_of(alt):
    return "fr" if alt.startswith("fr") else "d" if alt.startswith("d") else "a"


# ---------------- statistics: read from the existing post hoc tables ----------------
LABELS = sorted({l for p in PAIRS for l in p})


def read_stats(path):
    d = pd.read_parquet(path, columns=["item", "facet", "A", "B", "N(A)", "N(B)", "cliffs_delta", "delta_95_ci", "q_fdr_by"])
    d = d[d.A.isin(LABELS) & d.B.isin(LABELS)]
    out = {}
    for r in d.itertuples(index=False):
        lo, hi = (float(x) for x in re.findall(r"-?\d+\.?\d*(?:e-?\d+)?", r.delta_95_ci)[:2])
        out[(r.facet, r.item, r.A, r.B)] = (r.cliffs_delta, lo, hi, r.q_fdr_by, int(r[4]), int(r[5]))   # N(A), N(B)
    return out


ST_FTU, ST_CL = read_stats(FTU_STATE_STATS), read_stats(CLUSTER_STATE_STATS)


def stat(unit, item, ref, alt):
    """delta of the altered vs the reference lineage (> 0: higher in altered), its 95 % CI, q_BY, n_ref, n_alt; None if not in the table."""
    typ, key = unit
    tab, facet = (ST_FTU, f"Label={FOCAL}") if typ == "F" else (ST_CL, f"Label=Cluster{key}")
    r = tab.get((facet, item, alt, ref))
    if r is not None:
        d, lo, hi, q, na, nr = r; return dict(d=d, lo=lo, hi=hi, q=q, n_ref=nr, n_alt=na, sig=bool(q < 0.05 and abs(d) > SIG_DELTA))
    r = tab.get((facet, item, ref, alt))
    if r is None: return None
    d, lo, hi, q, nr, na = r; return dict(d=-d, lo=-hi, hi=-lo, q=q, n_ref=nr, n_alt=na, sig=bool(q < 0.05 and abs(d) > SIG_DELTA))


# ---------------- data for the violins and unit availability ----------------
dist_cols = [f for f, _, _ in DIST_FEATURES]
R = pd.read_parquet(FTU_ROIS, columns=["Label", "lineage_top1"] + dist_cols)
R = R[R.Label == FOCAL]
C = pd.read_parquet(CELLS, columns=["Label", "lineage_top1"] + dist_cols)
C = C[C.Label.isin([f"Cluster{c}" for c in CLUSTERS])]
UNITS = [("F", FOCAL)] + [("C", c) for c in CLUSTERS]


def values(unit, lineage, f):
    typ, key = unit
    d = R if typ == "F" else C[C.Label == f"Cluster{key}"]
    return d.loc[d.lineage_top1 == lineage, f].dropna().values


def counts(unit, lineage):
    typ, key = unit
    d = R if typ == "F" else C[C.Label == f"Cluster{key}"]
    return int((d.lineage_top1 == lineage).sum())


def unit_label(unit):
    return f"{FOCAL_SHORT} (ROIs)" if unit[0] == "F" else CLUSTER_PROTEINS[unit[1]]


# columns: every pair, then the units that hold >= MIN_N of both lineages
COLS = [(pi, u) for pi, (ref, alt) in enumerate(PAIRS) for u in UNITS if counts(u, ref) >= MIN_N and counts(u, alt) >= MIN_N]
pair_cols = {pi: [u for p, u in COLS if p == pi] for pi in range(len(PAIRS))}
rows = [(g, i) for g, L in MARKER_GROUPS for i in group_items(L)]
M = [[stat(u, i, *PAIRS[pi]) if True else None for pi, u in COLS] for _, i in rows]
for M_row, (_, i) in zip(M, rows):                       # a column only counts where the tables hold at least MIN_N of both lineages
    for k, cc in enumerate(M_row):
        if cc is not None and (cc["n_ref"] < MIN_N or cc["n_alt"] < MIN_N): M_row[k] = None
missing = [i for (_, i), r_ in zip(rows, M) if all(c is None for c in r_)]
if missing: print("rows with no statistics in the tables:", *missing, sep="\n  ")
print("pairs shown:", {f"{PAIRS[p][0]} vs. {PAIRS[p][1]}": [unit_label(u) for u in us] for p, us in pair_cols.items()})



def check_table_n():
    """Compare the n stored in the post hoc tables with the n in the data files for every plotted comparison, so that a table
    from another run is caught. Writes <FIGURE>_state_n_check.csv for mismatches."""
    import pyarrow.parquet as pq
    feats = sorted({i for _, i in rows} | set(dist_cols)) if CHECK_N == "all" else list(dist_cols)
    have_r, have_c = set(pq.read_schema(FTU_ROIS).names), set(pq.read_schema(CELLS).names)
    feats = [f for f in feats if f in have_r and f in have_c]
    Rr = pd.read_parquet(FTU_ROIS, columns=["Label", "lineage_top1"] + feats); Rr = Rr[Rr.Label == FOCAL]
    Cc = pd.read_parquet(CELLS, columns=["Label", "lineage_top1"] + feats); Cc = Cc[Cc.Label.isin([f"Cluster{c}" for c in CLUSTERS])]
    cr = Rr.groupby("lineage_top1")[feats].count(); cc = Cc.groupby(["Label", "lineage_top1"])[feats].count()
    tot, bad = 0, []
    for pi, u in COLS:
        ref, alt = PAIRS[pi]
        for f in feats:
            s_ = stat(u, f, ref, alt)
            if s_ is None: continue
            for lin, nt in ((ref, s_["n_ref"]), (alt, s_["n_alt"])):
                try: nd_ = int((cr if u[0] == "F" else cc.loc[f"Cluster{u[1]}"]).loc[lin, f])
                except KeyError: nd_ = 0
                tot += 1
                if abs(nt - nd_) > max(N_TOL[0], N_TOL[1] * max(nt, nd_)):
                    bad.append(dict(unit=unit_label(u), lineage=lin, feature=f, n_table=nt, n_data=nd_))
    print(f"n check: {tot} table n compared with the data files, {len(bad)} differ by more than max({N_TOL[0]}, {N_TOL[1]:.0%})")
    if bad:
        pd.DataFrame(bad).to_csv(f"{FIGURE}_state_n_check.csv", index=False)
        print(f"WARNING: these post hoc tables may not come from the same run as the data files; see {FIGURE}_state_n_check.csv")


if CHECK_N: check_table_n()

def pair_colors(base):
    rgb = np.array(mcolors.to_rgb(base)); lum = 0.2126 * rgb[0] + 0.7152 * rgb[1] + 0.0722 * rgb[2]
    if lum > 0.25: return tuple(rgb * (1 - REF_DARKEN)), tuple(rgb)             # reference, altered
    return tuple(rgb), tuple(rgb + (1 - rgb) * 0.5)


def unit_color(unit):
    return FTU_COLORS[FOCAL_SHORT] if (unit[0] == "F" or COLOR_BY == "ftu") else CLUSTER_COLORS[unit[1]]


def rc_for(F):
    return {"font.family": "sans-serif", "font.sans-serif": FONT_FAMILY,
            "svg.fonttype": "none" if SVG_EDITABLE_TEXT else "path", "pdf.fonttype": 42, "ps.fonttype": 42,
            "font.size": F["base"], "axes.labelsize": F["base"], "xtick.labelsize": F["tick"],
            "ytick.labelsize": F["tick"], "legend.fontsize": F["small"], "axes.spines.top": False,
            "axes.spines.right": False, "xtick.major.size": 2.5, "ytick.major.size": 2.5}


cmap, norm = plt.get_cmap("RdBu_r"), TwoSlopeNorm(0, -1, 1)
qsize = lambda q: next((s for b, s, _ in Q_BINS if q <= b), 5)
n, nc = len(rows), len(COLS)


def ax_inches(fig, ax):
    p = ax.get_position(); return p.width * fig.get_figwidth(), p.height * fig.get_figheight()


def pair_title(pi):
    ref, alt = PAIRS[pi]; return f"{ref}\n\u2192 {alt}"


def header(ax, xc, width_in, text, y, F, **kw):
    """Pair header: horizontal when the block is wide enough for it, else rotated."""
    rot = 0 if width_in >= 0.95 else 90
    ax.text(xc, y, text if rot == 0 else text.replace("\n", " "), rotation=rot, ha="center", va="bottom", fontsize=F["base"],
            linespacing=1.0, **kw)


def draw_dotplot(fig, ax, F):
    """Panel a: delta (altered vs reference) per marker feature, for every pair: the FTU and its clusters."""
    for yi, row in enumerate(M):
        for xi, cc in enumerate(row):
            if cc is None:
                ax.text(xi, yi, "\u2013", ha="center", va="center", color="#6B6B6B", fontsize=F["small"]); continue
            col = cmap(norm(np.clip(cc["d"], -1, 1)))
            ax.scatter(xi, yi, s=qsize(cc["q"]), c=[col], edgecolors="black" if cc["sig"] else col,
                       linewidths=0.8 if cc["sig"] else 0.3, zorder=3)      # black outline = significant
    ax.set_xlim(-0.6, nc + 0.55); ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(nc)); ax.set_xticklabels([unit_label(u) for _, u in COLS], rotation=90)
    ax.set_yticks(range(n)); ax.set_yticklabels([marker_label(i) for _, i in rows], fontsize=F["tick"] - 2)
    x0 = 0
    for pi in range(len(PAIRS)):
        k = len(pair_cols[pi])
        if not k: continue
        if x0: ax.axvline(x0 - 0.5, color="0.75", lw=0.6)
        header(ax, x0 + (k - 1) / 2, k * DOT_COL_W, pair_title(pi), -0.85, F)
        x0 += k
    starts, prev = [], None
    for yi, (g, _) in enumerate(rows):
        if g != prev: starts.append((yi, g)); prev = g
    starts.append((n, None))
    for (y0, lab), (y1, _) in zip(starts[:-1], starts[1:]):
        if y0: ax.axhline(y0 - 0.5, xmax=(nc + 0.1) / (nc + 1.15), color="0.85", lw=0.5)
        ax.plot([nc - 0.35] * 2, [y0 - 0.3, y1 - 0.7], color="0.6", lw=0.8)
        ax.text(nc - 0.02, (y0 + y1 - 1) / 2, GROUP_LABELS.get(lab, lab), rotation=-90, ha="center", va="center",
                fontsize=F["small"], color="#6B6B6B")
    ax.spines["bottom"].set_bounds(-0.5, nc - 0.5); ax.tick_params(axis="x", length=0)
    aw, ah = ax_inches(fig, ax)
    lab_in = max(len(unit_label(u)) for _, u in COLS) * F["tick"] / 72 * 0.52 + 0.1
    cy = -(lab_in + 0.35) / ah
    cax = ax.inset_axes([0.0, cy, 1.3 / aw, 0.07 / ah])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
    cb.set_label("Cliff's \u03b4, altered vs reference", fontsize=F["small"]); cb.ax.tick_params(labelsize=F["tick"])
    h = [Line2D([], [], ls="", marker="o", ms=np.sqrt(s), mfc="0.5", mec="0.5", label=l) for _, s, l in Q_BINS]
    h += [Line2D([], [], ls="", marker="o", ms=4, mfc="0.8", mec="black", mew=0.8, label=f"black outline: q$_{{BY}}$ < 0.05 and |\u03b4| > {SIG_DELTA}")]
    ax.legend(handles=h, title="$q_{BY}$", loc="upper left", alignment="left", bbox_to_anchor=(1.55 / aw, cy + 0.2 / ah),
              handletextpad=0.2, labelspacing=0.2, frameon=False, ncol=1, fontsize=F["tick"], title_fontsize=F["small"])


def has_data(u, pi, f):
    """A unit is drawn for a pair and feature only if both lineages hold >= MIN_N values of that feature."""
    ref, alt = PAIRS[pi]
    return len(values(u, ref, f)) >= MIN_N and len(values(u, alt, f)) >= MIN_N


def layout(pair_ids, f=None):
    """x position of every unit slot, block by block. With a feature f, units without data for it are left out (no placeholder)."""
    pos, x, blocks = [], 0.0, []
    for pi in pair_ids:
        us = [u for u in pair_cols[pi] if f is None or has_data(u, pi, f)]
        if not us: continue
        x0 = x
        for u in us: pos.append((pi, u, x)); x += 1.0
        blocks.append((pi, x0, x - 1.0)); x += 0.55
    return pos, blocks, x - 0.55


def n_slots(pair_ids, f=None):
    pos, _, xmax = layout(pair_ids, f); return xmax + 1.1


def half_violin(ax, v, xp, side, color, width):
    if len(v) < POINTS_BELOW:
        if len(v): ax.scatter(xp + (-0.2 if side == "L" else 0.2) + np.random.default_rng(0).uniform(-0.1, 0.1, len(v)), v, s=6, color=color, lw=0, zorder=3)
        return v
    vt = v
    if TRIM_OUTLIERS_IQR is not None:
        q1, q3 = np.percentile(v, [25, 75]); iqr = q3 - q1
        t = v[(v >= q1 - TRIM_OUTLIERS_IQR * iqr) & (v <= q3 + TRIM_OUTLIERS_IQR * iqr)]
        vt = t if len(t) else v
    b = ax.violinplot([vt], positions=[xp], showextrema=False, widths=0.85)["bodies"][0]
    b.set_facecolor(color); b.set_alpha(1); b.set_edgecolor("0.3"); b.set_linewidth(0.4)
    verts = b.get_paths()[0].vertices
    verts[:, 0] = np.minimum(verts[:, 0], xp) if side == "L" else np.maximum(verts[:, 0], xp)    # keep one half
    return vt


def block_headers(fig, ax, blocks, F, level):
    """One header per altered lineage. If all blocks share one reference lineage, only the altered name is written (the key names the reference)."""
    hy = level + (F["tick"] + 4) / 72 / ax_inches(fig, ax)[1]
    single = len({PAIRS[pi][0] for pi, _, _ in blocks}) == 1
    for pi, a, b in blocks:
        txt = PAIRS[pi][1] if single else pair_title(pi)
        need = max(len(t) for t in txt.split("\n")) * F["base"] / 72 * 0.62          # approx. text width in inches
        rot = 0 if need <= (b - a + 1) * VIOLIN_SLOT_W + 0.15 else 90
        ax.text((a + b) / 2, hy, txt if rot == 0 else txt.replace("\n", " "), transform=ax.get_xaxis_transform(), rotation=rot,
                ha="center", va="bottom", fontsize=F["base"], linespacing=1.0, fontweight="bold", color="#333333", clip_on=False)


def draw_violin(fig, ax, k, F, pair_ids, xticks=True, headers=True):
    """Panel b: split violins, reference (left, darker) and altered (right) for the FTU and each cluster."""
    f, title, unit = DIST_FEATURES[k]
    title = ION_RENAMES.get(f, title)
    pos, blocks, xmax = layout(pair_ids, f)
    allv, stars = [], []
    for pi, u, xp in pos:
        ref, alt = PAIRS[pi]
        cr, ca = pair_colors(unit_color(u))
        vr, va = values(u, ref, f), values(u, alt, f)
        allv += [half_violin(ax, vr, xp, "L", cr, 0.85), half_violin(ax, va, xp, "R", ca, 0.85)]
        ax.hlines(np.median(vr), xp - 0.3, xp, color="k", lw=1.1, zorder=4)
        ax.hlines(np.median(va), xp, xp + 0.3, color="k", lw=1.1, zorder=4)
        s = stat(u, f, ref, alt)
        if s and (s["sig"] or not STAR_REQUIRES_DELTA and s["q"] < 0.05): stars.append((xp, sig_stars(s["q"])))
    lo = min(float(np.min(a)) for a in allv); hi = max(float(np.max(a)) for a in allv); span = max(hi - lo, 1e-9)
    ax.set_ylim(lo - span * 0.06, hi + span * 0.06); ax.set_xlim(-0.6, xmax + 0.6)
    for (_, _, b0), (_, a1, _) in zip(blocks[:-1], blocks[1:]): ax.axvline((b0 + a1) / 2, color="0.88", lw=0.5, zorder=0)
    top = 1.015
    if SHOW_DELTA_LANE:
        ah = ax_inches(fig, ax)[1]
        lane = ax.inset_axes([0, 1 + 0.08 / ah, 1, DELTA_LANE_H / ah], sharex=ax)
        draw_lane(lane, f, pos, blocks, F)
        top = 1 + (0.08 + DELTA_LANE_H) / ah + 0.012
    for xp, st in stars:
        ax.text(xp, top, st, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=F["tick"],
                fontweight="bold", color="#222222", clip_on=False)
    ax.set_xticks([p[2] for p in pos])
    ax.set_xticklabels([unit_label(p[1]) for p in pos] if xticks else [], rotation=90)
    if xticks:
        for t, p in zip(ax.get_xticklabels(), pos):
            if p[1][0] == "F": t.set_fontweight("bold")
    else:
        ax.tick_params(axis="x", length=0)
    if xticks: ax.set_xlabel("AF FTU and CODEX cluster", labelpad=2)
    ax.set_ylabel(f"{title}\n({unit})", labelpad=2)
    if headers: block_headers(fig, ax, blocks, F, top)
    return title


def draw_lane(lane, f, pos, blocks, F):
    """Cliff's delta (altered vs reference) with the table's 95 % CI above each split violin."""
    lane.axhline(0, color="0.4", lw=0.6, zorder=1)
    for pi, u, xp in pos:
        s_ = stat(u, f, *PAIRS[pi])
        if s_ is None or s_["n_ref"] < MIN_N or s_["n_alt"] < MIN_N: continue
        lane.plot([xp, xp], [s_["lo"], s_["hi"]], color="0.35", lw=0.9, zorder=2, solid_capstyle="butt")
        col = cmap(norm(np.clip(s_["d"], -1, 1)))
        lane.scatter(xp, s_["d"], s=22, c=[col], edgecolors="black" if s_["sig"] else col, linewidths=0.9 if s_["sig"] else 0.3, zorder=3)
    lane.set_ylim(*DELTA_YLIM)
    for (_, _, b0), (_, a1, _) in zip(blocks[:-1], blocks[1:]): lane.axvline((b0 + a1) / 2, color="0.88", lw=0.5, zorder=0)
    lane.set_yticks([-1, 0, 1]); lane.tick_params(axis="y", labelsize=F["tick"]); lane.tick_params(axis="x", bottom=False, labelbottom=False)
    lane.spines["bottom"].set_visible(False); lane.patch.set_alpha(0)
    lane.set_ylabel("\u03b4 \u00b1 CI", fontsize=F["small"], labelpad=2)


def draw_key(fig, ax, F, below_in, ref_name=None):
    cr, ca = pair_colors("#808080")
    h = [plt.Rectangle((0, 0), 1, 1, fc=cr, ec="0.3", lw=0.4, label=f"reference: {ref_name} (left half)" if ref_name else "reference (left half)"),
         plt.Rectangle((0, 0), 1, 1, fc=ca, ec="0.3", lw=0.4, label="altered: d / a / fr (right half)")]
    if SHOW_DELTA_LANE:
        h += [Line2D([], [], ls="", marker="o", ms=4.5, mfc="0.8", mec="black", mew=0.9, label="\u03b4 \u00b1 95 % CI (black outline: significant)")]
    ax.legend(handles=h, loc="upper left", ncol=3 if ax_inches(fig, ax)[0] >= 4.2 else 1, frameon=False, fontsize=F["tick"], handlelength=1, columnspacing=0.8,
              bbox_to_anchor=(0, -below_in / ax_inches(fig, ax)[1]))


def fixed_figure(ax_w, ax_h, left=3.0, bottom=3.0, right=1.0, top=1.0):
    W, H = left + ax_w + right, bottom + ax_h + top
    fig = plt.figure(figsize=(W, H))
    return fig, fig.add_axes([left / W, bottom / H, ax_w / W, ax_h / H])


def pair_groups():
    """Violin files: (pair ids, file suffix). per_segment groups the altered lineages of one reference lineage."""
    ids = [pi for pi in range(len(PAIRS)) if pair_cols[pi]]
    sl = lambda t: "_" + re.sub(r"[^A-Za-z0-9]+", "-", t).strip("-")
    if VIOLIN_LAYOUT == "all": return [(ids, "")]
    if VIOLIN_LAYOUT == "per_pair": return [([pi], sl(PAIRS[pi][1])) for pi in ids]
    refs = list(dict.fromkeys(PAIRS[pi][0] for pi in ids))
    return [([pi for pi in ids if PAIRS[pi][0] == r], sl(r)) for r in refs]


slug = lambda t: re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_")
saved = []
PANEL_DIR = Path(f"{FIGURE}_state_panels")

if SAVE_COMBINED:
    with plt.rc_context(rc_for(FONT)):
        ids = [pi for pi in range(len(PAIRS)) if pair_cols[pi]]
        vw = max(n_slots(ids, d[0]) for d in DIST_FEATURES) * VIOLIN_SLOT_W; dw = DOT_COL_W * (nc + 1.15)
        nd = len(DIST_FEATURES)
        lane_in = (DELTA_LANE_H + 0.9) if SHOW_DELTA_LANE else 0.5
        fig = plt.figure(figsize=(dw + vw + 4.2, nd * (VIOLIN_AX_H + lane_in) + 3.0))
        gs = GridSpec(nd, 2, figure=fig, width_ratios=[dw, vw], wspace=0.3, hspace=lane_in / VIOLIN_AX_H,
                      left=0.1, right=0.99, top=0.95, bottom=0.05)
        draw_dotplot(fig, fig.add_subplot(gs[:, 0]), FONT)
        for k in range(nd):
            draw_violin(fig, fig.add_subplot(gs[k, 1]), k, FONT, ids, xticks=k == nd - 1, headers=True)
        fig.savefig(Path(f"{FIGURE}_state_figure_preview.png"), dpi=300, bbox_inches="tight"); saved.append(f"{FIGURE}_state_figure_preview.png")
        plt.close(fig)

if SAVE_SPLIT:
    PANEL_DIR.mkdir(exist_ok=True)
    with plt.rc_context(rc_for(DOT_FONT)):
        figd, axd_ = fixed_figure(DOT_COL_W * (nc + 1.15), DOT_ROW_H * n, left=2.0, bottom=4.5, top=1.4)
        draw_dotplot(figd, axd_, DOT_FONT)
        p = PANEL_DIR / f"{FIGURE}_state_a_dotplot.{SPLIT_FORMAT}"; figd.savefig(p, dpi=SPLIT_DPI, bbox_inches="tight"); saved.append(p)
        plt.close(figd)
    with plt.rc_context(rc_for(VIOLIN_FONT)):
        for ids, suffix in pair_groups():
            for k in range(len(DIST_FEATURES)):
                if not layout(ids, DIST_FEATURES[k][0])[0]: continue        # nothing to compare for this feature in this segment
                w = n_slots(ids, DIST_FEATURES[k][0]) * VIOLIN_SLOT_W
                figv, axv = fixed_figure(w, VIOLIN_AX_H, left=1.0, bottom=1.6 if SPLIT_VIOLIN_XTICKS else 0.4, top=1.2 + (DELTA_LANE_H + 0.1 if SHOW_DELTA_LANE else 0))
                t = draw_violin(figv, axv, k, VIOLIN_FONT, ids, xticks=SPLIT_VIOLIN_XTICKS, headers=SPLIT_VIOLIN_HEADERS)
                if SPLIT_LEGEND and SPLIT_VIOLIN_XTICKS:
                    lab_in = max(len(unit_label(u)) for u in UNITS) * VIOLIN_FONT["tick"] / 72 * 0.52 + 0.1
                    draw_key(figv, axv, VIOLIN_FONT, lab_in + 0.35, ref_name=PAIRS[ids[0]][0] if len({PAIRS[i][0] for i in ids}) == 1 else None)
                p = PANEL_DIR / f"{FIGURE}_state_b_{slug(t)}{suffix}.{SPLIT_FORMAT}"
                figv.savefig(p, dpi=SPLIT_DPI, bbox_inches="tight"); saved.append(p); plt.close(figv)

# ---------------- every number in the figures, with its source row ----------------
recs = []
for (g, i), row in zip(rows, M):
    for (pi, u), s in zip(COLS, row):
        if s: recs.append(dict(panel="a", feature=i, group=g, pair=f"{PAIRS[pi][0]} -> {PAIRS[pi][1]}", state=STATE_NAME[state_of(PAIRS[pi][1])],
                               unit=unit_label(u), delta=s["d"], ci_lo=s["lo"], ci_hi=s["hi"], q_fdr_by=s["q"], significant=s["sig"], n_ref=s["n_ref"], n_alt=s["n_alt"]))
for f, _, _ in DIST_FEATURES:
    for pi, u in COLS:
        s = stat(u, f, *PAIRS[pi])
        if s: recs.append(dict(panel="b", feature=f, group="distribution", pair=f"{PAIRS[pi][0]} -> {PAIRS[pi][1]}", state=STATE_NAME[state_of(PAIRS[pi][1])],
                               unit=unit_label(u), delta=s["d"], ci_lo=s["lo"], ci_hi=s["hi"], q_fdr_by=s["q"], significant=s["sig"], n_ref=s["n_ref"], n_alt=s["n_alt"],
                               n_ref_data=len(values(u, PAIRS[pi][0], f)), n_alt_data=len(values(u, PAIRS[pi][1], f))))
pd.DataFrame(recs).to_csv(f"{FIGURE}_state_stats.csv", index=False)
print("saved:", *saved, sep="\n  ")
