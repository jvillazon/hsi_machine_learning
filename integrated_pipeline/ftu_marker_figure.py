"""FTU marker figure
  a    effect-size dot plot for the species named in the manuscript (focal FTU vs other FTUs; focal clusters vs cluster families)
  b-d  distributions: each FTU (ROIs) beside its CODEX clusters (cells); add more panels by adding rows to DIST_FEATURES.

To make the figure for another FTU edit the SETTINGS block only:
  FOCAL / FOCAL_CLUSTERS / FOCAL_CLUSTER_NAME  -> what panel a compares
  FOCAL_BLOCK                                   -> which block in b-d is coloured (all others are grey)
  MARKER_GROUPS                                 -> rows of panel a (feature names exactly as in the data)
  DIST_FEATURES                                 -> one violin panel per entry
The colour scheme (FTU_COLORS, CLUSTER_COLORS) is shared by every figure; set COLOR_ALL_BLOCKS = True to colour every block.
"""
import math
import os
import re
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.colors import TwoSlopeNorm

# =============================== SETTINGS ===============================
DATA = Path(os.environ.get("FTU_DATA", r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\FTU_DATA"))        # folder holding the four parquet files below
FTU_POSTHOC = DATA / "FTU_dunns_posthoc_fdr_by_cliffs_delta.parquet"
CLUSTER_POSTHOC = DATA / "Label-cells-dunns_posthoc_fdr_by_cliffs_delta.parquet"
FTU_ROIS = DATA / "enriched_FTU_rois-k5_processed_12_09_26.parquet"
CELLS = DATA / "enriched_cells_rois-k5_processed_12_09_26.parquet"
ANNOTATIONS_DIR = Path(os.environ.get("FTU_ANN", r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\MALDI\annotations"))

FIGURE = os.environ.get("FTU_FIGURE", "PT")   # "GL", "PT", "DTL", "TAL", "CD" or "DCT": picks the focal settings below (or set FTU_FIGURE in the environment)
PRESETS = {
    "GL": dict(FOCAL="Glom", FOCAL_SHORT="GL", FOCAL_CLUSTERS=[1], FOCAL_CLUSTER_NAME="POD", FOCAL_BLOCK="GL",
               INTRA_CLUSTERS=[], SECTIONS=["FTU", "CL"], OUT="GL_marker_figure_preview.png"),
    # PT: cluster pairs within the focal FTU lead (intra-FTU variation), then PT vs the other FTUs
    "PT": dict(FOCAL="PT", FOCAL_SHORT="PT", FOCAL_CLUSTERS=[2, 3, 4, 5], FOCAL_CLUSTER_NAME="PT clusters", FOCAL_BLOCK="PT",
               INTRA_CLUSTERS=[2, 3, 4, 5], SECTIONS=["PAIR", "FTU"], ROW_H=2.7, OUT="PT_marker_figure_preview.png"),
    # DTL: no AF-segmented FTU exists, so only the cluster pair (DTLi vs DTLii) and the clusters vs the other cluster families
    "DTL": dict(FOCAL=None, FOCAL_SHORT="DTL", FOCAL_CLUSTERS=[6, 7], FOCAL_CLUSTER_NAME="DTL", FOCAL_BLOCK="DTL",
                INTRA_CLUSTERS=[6, 7], SECTIONS=["PAIR", "CL"], ROW_H=2.2, OUT="DTL_marker_figure_preview.png"),
    # TAL: TAL vs the other FTUs and TAL clusters vs the other families (pair brackets stay in the violins)
    "TAL": dict(FOCAL="TAL", FOCAL_SHORT="TAL", FOCAL_CLUSTERS=[8, 9, 10], FOCAL_CLUSTER_NAME="TAL", FOCAL_BLOCK="TAL",
                INTRA_CLUSTERS=[8, 9, 10], SECTIONS=["FTU", "CL"], ROW_H=2.4, OUT="TAL_marker_figure_preview.png"),
    # CD/DN: all 15 DN cluster pairs (clusters ordered by spatial alignment: cortical CNT/CCD -> mixed -> OMCD -> IMCD),
    # then CD vs the other FTUs and DN clusters vs the other families
    "CD": dict(FOCAL="CD", FOCAL_SHORT="DN", FOCAL_CLUSTERS=[12, 13, 14, 15, 16, 17], FOCAL_CLUSTER_NAME="DN", FOCAL_BLOCK="CD",
               INTRA_CLUSTERS=[16, 17, 12, 15, 13, 14], SECTIONS=["PAIR", "FTU", "CL"], ROW_H=3.5, OUT="CD_marker_figure_preview.png"),
    # DCT: laid out like GL (DCT vs the other FTUs, DCT cluster vs the other cluster families)
    "DCT": dict(FOCAL="DCT", FOCAL_SHORT="DCT", FOCAL_CLUSTERS=[11], FOCAL_CLUSTER_NAME="DCT", FOCAL_BLOCK="DCT",
                INTRA_CLUSTERS=[], SECTIONS=["FTU", "CL"], ROW_H=2, OUT="DCT_marker_figure_preview.png"),
}
_P = PRESETS[FIGURE]
# dot-plot sections left to right: "PAIR" = cluster pairs within the focal FTU, "FTU" = focal vs other FTUs,
# "CL" = focal clusters vs other cluster families (set per preset)
SECTIONS = _P["SECTIONS"]
OUT = Path(_P["OUT"])
FOCAL = _P["FOCAL"]                          # FTU label in the ROI table / FTU post hoc (left dot plot)
FOCAL_SHORT = _P["FOCAL_SHORT"]
FOCAL_CLUSTERS = _P["FOCAL_CLUSTERS"]        # CODEX clusters summarised in dot plot, middle section
FOCAL_CLUSTER_NAME = _P["FOCAL_CLUSTER_NAME"]
FOCAL_BLOCK = _P["FOCAL_BLOCK"]              # block header in distribution panels that is drawn in colour
INTRA_CLUSTERS = _P["INTRA_CLUSTERS"]        # clusters compared pairwise with each other (right section); [] = none
# short tags for pair labels; the first-named cluster is the one delta describes (delta > 0 = higher in it)
PAIR_TAGS = {2: "LRP2", 3: "AQP1", 4: "THY1", 5: "PROM1", 6: "DTLi", 7: "DTLii", 8: "NaK+", 9: "UMODi", 10: "UMODii",
             16: "cort. DN i", 17: "cort. DN ii", 12: "mixed i", 15: "mixed ii", 13: "OMCD", 14: "IMCD"}   # DN tags from Visium lineage alignment
FTU_DISPLAY = {"Glom": "GL"}
COLOR_ALL_BLOCKS = False        # True: every block in its own palette colour (for overview figures)
USE_MZ_LABELS = True            # True: show "(-) / (+) m/z <value>" from MALDI annotations CSVs on dot plot y-axis
SORT_BY_MZ = True               # True: sort features within each marker group by ascending m/z
SHOW_FTU_STARS = True           # True: show FDR-BY significance stars vs FOCAL above other FTU violins/points
SHOW_CLUSTER_STARS = False      # True: also show FDR-BY significance stars vs FOCAL_CLUSTERS above clusters
SHOW_BRACKETS = True            # True: brackets + stars between clusters that differ significantly (q_BY < 0.05, |delta| > 0.147)
BRACKET_CLUSTERS = INTRA_CLUSTERS   # clusters compared by brackets (GL has one cluster, so no brackets); e.g. [8, 9, 10] for TAL
TRIM_OUTLIERS_IQR = 1.5        # Tukey IQR fence for violin bodies (None to disable); median still uses all data
DIST_COLS = 2                   # number of columns for the distribution panels (2 -> 2x2 for 4, 2x3 for 6)

GROUP_LABELS = {"Sphingomyelins": "Sphingomyelins", "GM3 gangliosides": "GM3", "Ether PC/PE": "Ether PC/PE",
                "Cardiolipins": "CL", "Optical / SHG": "Optical"}      # rotated class labels, panel a
MARKER_GROUPS = [               # (group, [feature names exactly as in the data])
    ("Sphingomyelins", ["SM 18:1;2O/16:0 (-CH3)", "SM 16:1;2O/16:0 (-CH3)", "SM 18:2;2O/16:0 (-CH3)", "SM 34:2;2O (+H)", "SM 18:2;2O/24:1 (-CH3)", 
    "SM 17:1;2O/16:0 (+H)", "SM 34:1;2O (+H)", "SM 35:1;2O (+H)", "SM 32:1;2O (+H)", "SM 18:1;2O/18:0 (-CH3)", "SM 18:1;2O/24:1 (-CH3)", 
    "SM 18:2;2O/22:0 (-CH3) or SM 16:1;2O/24:1 (-CH3)", "SM(d34:1) (+DMACA)"]),
    ("GM3 gangliosides", ["GM3 34:1;2O (-H)", "GM3 42:1;2O (-H)", "GM3 42:2;2O (-H)"]),
    ("Ether PC/PE", ["PC O-32:0 (+H)", "PC O-34:0 (+H)", "PC O-34:1 (+H) or LPC 34:1 (+H)", "PC O-36:4 (+H)", "PC O-38:4 (+H)",
                     "PC O-38:5 (+H)", "PC O-39:10 (+H)", "PC O-42:3 (+K)", "PE O-16:1_18:2 (-H)",
                     "PE O-18:1_20:5 (-H) or PE O-18:2_20:4 (-H)", "PE O-18:1_22:5 (-H) or PE O-18:2_22:4 (-H)",
                     "PE O-20:1_20:4 (-H) or PE O-18:0_22:5 (-H) or PE O-18:1_22:4 (-H) or PE O-16:1_24:4 (-H)", "PE O-34:0 (-H)"]),
    ("Cardiolipins", ["CL 18:2_18:2_18:2_18:2 (-H)", "CL 72:6 (-H)", "CL 74:9 (-H)", "CL 74:11 (-H)"]),
    ("Optical / SHG", ["Lipid_Unsaturation", "Redox", "Collagen_Thickness", "Collagen_Coherence"]),
]
DIST_FEATURES = [               # (column in the data, y-axis title, unit) -> 2-column grid (2x2 for 4, 2x3 for 6)
    ("SM 34:1;2O (+H)", "SM 34:1;2O (+H)", "scaled, IQR"),
    ("CL 18:2_18:2_18:2_18:2 (-H)", "CL 72:8 (−H)", "scaled, IQR"),
    ("Redox", "Optical redox ratio", "scaled, IQR"),
    ("Lipid_Unsaturation", "Lipid unsaturation", "scaled, IQR"),
]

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
    # ("PE 18:0_20:4 (-H) or PE 16:0_22:4 (-H) or PE 18:1_20:3 (-H)", "PE 38:4 (−H)", "scaled, IQR"),
    # ("PS 18:0_20:4 (-H)", "PS 38:4 (−H)", "scaled, IQR"),
    # ("PI 16:0_20:4 (-H)", "PI 36:4 (−H)", "scaled, IQR"),
    # ("PE O-18:1_22:5 (-H) or PE O-18:2_22:4 (-H)", "PE O-40:6 (−H)", "scaled, IQR"),
    # ("CL 18:2_18:2_18:2_18:2 (-H)", "CL 72:8 (−H)", "scaled, IQR"),
    # ("Collagen_Thickness", "Collagen thickness", "scaled, IQR"),
    ("Redox", "Optical redox ratio", "scaled, IQR"),
    ("Collagen_Coherence", "Collagen coherence", "scaled, IQR")
]

# ---- DTL / TAL / CD marker sets (manuscript sections "Thin Descending and Thick Ascending Limbs", "Connecting Tubule and Collecting Ducts") ----
# Rows were picked from the existing post hoc tables with the criteria in the text (no new statistics): DTL = SHexCer higher and SM lower in
# DTLi (cluster 6) than DTLii (7); TAL = sulfatides, VLC-PUFA PC/PE and PE/PI/PS with <= 6 double bonds, lipid unsaturation, collagen;
# CD = CD-enriched PC 34:1, PC 35:1, PE 36:1 (= PE 18:0_18:1) and CD-depleted SM species.
DTL_GROUP_LABELS = {"SHexCer": "SHexCer", "SM": "SM", "Optical": "Optical"}
DTL_MARKER_GROUPS = [
    ("SHexCer", ["SHexCer 41:0;3O (-H)", "SHexCer 41:1;3O (-H)", "SHexCer 42:0;3O (-H)", "SHexCer 42:1;3O (-H)", "SHexCer 40:1;3O (-H)",
                 "SHexCer 43:1;3O (-H)", "SHexCer 41:1;2O (-H)", "SHexCer 40:1;2O (-H)", "SHexCer 42:2;3O (-H)", "SHexCer 34:1;3O (-H)",
                 "SHexCer 44:0;3O (-H)", "SHexCer 43:2;3O (-H)"]),
    ("SM", ["SM 38:1;2O (+Na) or SM 40:4;2O (+H)", "SM 38:1;2O (+H)", "SM 18:1:2O/16:0 (+Na)", "SM 12:1;2O/24:3 (+H)", "SM 37:1;2O (+H)",
            "SM 44:5;2O (+H)", "SM 22:2;2O/22:2 (+H)", "SM 40:2;2O (+H)", "SM 42:1;2O (+H)", "SM 39:1;2O (+H)"]),
    ("Optical", ["Lipid_Unsaturation", "Collagen_Thickness"]),
]
DTL_DIST_FEATURES = [
    ("SHexCer 41:0;3O (-H)", "SHexCer 41:0;3O (−H)", "scaled, IQR"),
    ("SHexCer 42:1;3O (-H)", "SHexCer 42:1;3O (−H)", "scaled, IQR"),
    ("SM 38:1;2O (+H)", "SM 38:1;2O (+H)", "scaled, IQR"),
    ("SM 42:1;2O (+H)", "SM 42:1;2O (+H)", "scaled, IQR"),
    ("Lipid_Unsaturation", "Lipid unsaturation", "scaled, IQR"),
    ("SHexCer 40:1;2O (-H)", "SHexCer 40:1;2O (−H)", "scaled, IQR"),
]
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
_SETS = {"DCT": (DCT_GROUP_LABELS, DCT_MARKER_GROUPS, DCT_DIST_FEATURES), "PT": (PT_GROUP_LABELS, PT_MARKER_GROUPS, PT_DIST_FEATURES), "DTL": (DTL_GROUP_LABELS, DTL_MARKER_GROUPS, DTL_DIST_FEATURES),
         "TAL": (TAL_GROUP_LABELS, TAL_MARKER_GROUPS, TAL_DIST_FEATURES), "CD": (CD_GROUP_LABELS, CD_MARKER_GROUPS, CD_DIST_FEATURES)}
if FIGURE in _SETS:     # GL uses MARKER_GROUPS / DIST_FEATURES above
    GROUP_LABELS, MARKER_GROUPS, DIST_FEATURES = _SETS[FIGURE]

FIG_W, ROW_H = 13.6, _P.get("ROW_H", 2)   # figure width (in, for a 10-column dot plot) and height of one distribution row (in); rows with brackets need more room
FONT = dict(base=8, small=7.5, tick=7)   # three sizes only (pt): titles/axis labels, legend/annotations, tick labels
# ---- output: separate panels ----
# Every panel is drawn with a FIXED plot area in inches and saved without any rescaling, so text is exactly FONT pt and one
# inch of plot means the same thing in every file. Place the files at 100 % in your layout software to keep that true.
SAVE_SPLIT = True             # save the dot plot and every violin panel as separate files in "<FIGURE>_panels/"
SAVE_COMBINED = True          # also save the combined preview (OUT)
SPLIT_FORMAT = "svg"          # "svg" or "pdf" keep text editable (see SVG_EDITABLE_TEXT); "png" for a bitmap
DOT_FONT = FONT               # font sizes for the dot-plot file (change only if it must differ)
VIOLIN_FONT = FONT            # font sizes for the violin files
DOT_COL_W, DOT_ROW_H = 0.25, 0.22          # dot plot: inches per column and per row (the same in every FTU figure)
VIOLIN_AX_W = 4.4                          # violin plot area width (in)
VIOLIN_AX_H = _P.get("VIOLIN_AX_H", round(0.8 * _P.get("ROW_H", 2), 2))   # violin plot area height (in); taller with brackets
SPLIT_VIOLIN_XTICKS = True    # cluster names under every split violin panel (False: leave them off to stack panels)
SPLIT_VIOLIN_HEADERS = True   # FTU block names above every split violin panel
FONT_FAMILY = ["Arial", "Helvetica", "DejaVu Sans"]   # first one installed is used; match this in your editing software
SVG_EDITABLE_TEXT = True   # when saving .svg/.pdf: keep text as editable text (not outlines) in Illustrator/Inkscape   # three sizes only: titles/axis labels, legend/annotations, tick labels

# ---------------- reference: FTUs, clusters, names, colours ----------------
OTHER_FTUS = ["Glom", "PT", "TAL", "DCT", "CD"]
FAMILIES = [("PT", [2, 3, 4, 5]), ("DTL", [6, 7]), ("TAL", [8, 9, 10]), ("DCT", [11]), ("DN", [12, 13, 14, 15, 16, 17]), ("GL", [1])]
BLOCKS = [("GL", "Glom", [1]), ("PT", "PT", [2, 3, 4, 5]), ("DTL", None, [6, 7]), ("TAL", "TAL", [8, 9, 10]),
          ("DCT", "DCT", [11]), ("CD", "CD", [12, 13, 14, 15, 16, 17])]   # (header, FTU label in ROI table or None, clusters)
CLUSTER_PROTEINS = {1: "Podo, CD31", 2: "LRP2", 3: "AQP1, THY1", 4: "THY1", 5: "PROM1/VCAM1", 6: "AQP1, Cyto8 (i)",
                    7: "AQP1, Cyto8 (ii)", 8: "NaK/UMOD", 9: "UMOD (i)", 10: "UMOD (ii)", 11: "SLC12a3",
                    12: "Cyto8 (i)", 13: "Cyto8 (ii)", 14: "Cyto8 (iii)", 15: "Cyto8, Bcat", 16: "Cyto8, Bcat, Ecad",
                    17: "Cyto8, Ecad"}   # (i)-(iii) on clusters 12-14 only separate identical names
# shared palette: an FTU takes the darkest member of its cluster family so that clusters are lighter shades of the same hue
CLUSTER_COLORS = {1: "#eb2d13", 2: "#0a8416", 3: "#10c922", 4: "#13eb28", 5: "#7af487", 6: "#84530a", 7: "#f4c37a",
                  8: "#840a62", 9: "#f47ad2", 10: "#ffaaff", 11: "#ebd613", 12: "#0a3b84", 13: "#0e52b7", 14: "#0e55ff",
                  15: "#1369eb", 16: "#478af0", 17: "#7aabf4", 18: "#0a8484", 19: "#10c9c9", 20: "#35eeee", 21: "#aaffff",
                  22: "#aa5500", 23: "#ff5500", 24: "#ffaa00", 25: "#ffaa7f", 26: "#9913eb"}
FTU_COLORS = {"GL": "#eb2d13", "PT": "#0a8416", "DTL": "#84530a", "TAL": "#840a62", "DCT": "#ebd613", "CD": "#0e52b7",
              "Vascular": "#0a8484", "Immune": "#ff5500", "Interstitial": "#9913eb"}
FTU_GREY, CLUSTER_GREY = "0.55", "0.84"
OPTICAL = {"Redox": "Optical redox ratio", "Lipid_Unsaturation": "Lipid unsaturation",
           "Collagen_Thickness": "Collagen thickness", "Collagen_Coherence": "Collagen coherence"}
Q_BINS = [(1e-4, 46, "≤ 0.0001"), (1e-3, 30, "≤ 0.001"), (1e-2, 18, "≤ 0.01"), (5e-2, 9, "≤ 0.05")]
SIG_DELTA = 0.147
# Manual ion names. Key = feature name exactly as in the data, value = the name to show (dot-plot row label and violin y-axis title).
# A renamed ion keeps its new name even when USE_MZ_LABELS is True; leave an ion out to keep the default.
ION_RENAMES = {
    # "PE 16:0_18:4 (-H)": "PE 34:4 (−H)",
    # "PE O-18:1_22:5 (-H) or PE O-18:2_22:4 (-H)": "PE O-40:6 (−H)",
}
# ========================================================================


def load_mz_lookup(ann_dir):
    """Map MALDI species names to (mode, m/z) from neg_annotations.csv and pos_annotations.csv."""
    lookup = {}
    neg_path = ann_dir / "neg_annotations.csv"
    pos_path = ann_dir / "pos_annotations.csv"
    if neg_path.exists():
        neg = pd.read_csv(neg_path, header=None, names=["name", "mz"])
        for _, r in neg.drop_duplicates(subset="name").iterrows():
            lookup[str(r["name"]).strip()] = ("(-)", float(r["mz"]))
    if pos_path.exists():
        pos = pd.read_csv(pos_path)
        for _, r in pos.drop_duplicates(subset="name").iterrows():
            lookup[str(r["name"]).strip()] = ("(+)", float(r["mz"]))
    return lookup


MZ_LOOKUP = load_mz_lookup(ANNOTATIONS_DIR)


def short(i):
    if i in OPTICAL: return OPTICAL[i]
    if i == "CL 18:2_18:2_18:2_18:2 (-H)": return "CL 72:8 (18:2)₄"
    if i == "SM(d34:1) (+DMACA)": return "SM 34:1 (DMACA)"
    s = re.sub(r" \((?:[-+][^)]*)\)$", "", i.split(" or ")[0])
    return s + (" …" if " or " in i else "")


def marker_label(i):
    if i in ION_RENAMES: return ION_RENAMES[i]
    if USE_MZ_LABELS and i in MZ_LOOKUP:
        mode, mz = MZ_LOOKUP[i]
        return f"{mode} m/z {mz:.3f}"
    return short(i)


def sig_stars(q):
    if q is None or pd.isna(q): return ""
    if q <= 1e-4: return "****"
    if q <= 1e-3: return "***"
    if q <= 1e-2: return "**"
    if q < 0.05: return "*"
    return ""


def pooled(f):
    d = pd.read_parquet(f, columns=["item", "A", "B", "cliffs_delta", "q_fdr_by"])
    a = d.rename(columns={"A": "f", "B": "v"})
    b = d.rename(columns={"A": "v", "B": "f"}).assign(cliffs_delta=-d.cliffs_delta)
    o = pd.concat([a, b])
    o["sig"] = (o.q_fdr_by < 0.05) & (o.cliffs_delta.abs() > SIG_DELTA)
    return o


def group_items(L):
    if not SORT_BY_MZ:
        return L
    return [i for _, i in sorted(enumerate(L), key=lambda p: (0, MZ_LOOKUP[p[1]][1]) if p[1] in MZ_LOOKUP else (1, p[0]))]


PF, PC = pooled(FTU_POSTHOC), pooled(CLUSTER_POSTHOC)
rows = [(g, i) for g, L in MARKER_GROUPS for i in group_items(L)]
_SEC = {"FTU": [("FTU", o) for o in OTHER_FTUS if o != FOCAL],
        "CL": [("CL", n) for n, k in FAMILIES if not set(k) & set(FOCAL_CLUSTERS)],
        "PAIR": [("PAIR", (a, b)) for ia, a in enumerate(INTRA_CLUSTERS) for b in INTRA_CLUSTERS[ia + 1:]]}
cols = [c for s in SECTIONS for c in _SEC[s]]


def col_label(kind, v):
    if kind == "PAIR":
        tag = lambda c: PAIR_TAGS.get(c, CLUSTER_PROTEINS.get(c, f"C{c}"))
        return f"{tag(v[0])} vs {tag(v[1])}"
    return FTU_DISPLAY.get(v, v)


def cell(kind, vs, item):
    """FTU column: focal FTU vs that FTU. Cluster column: focal clusters vs that family's clusters, summarised as the
    median delta, the weakest (largest) q, and filled only if every comparison is significant in the same direction.
    PAIR column: one intra-FTU cluster pair (delta > 0 = higher in the first-named cluster)."""
    if kind == "FTU":
        z = PF[(PF.f == FOCAL) & (PF.v == vs) & (PF["item"] == item)]
    elif kind == "PAIR":
        z = PC[(PC.f == f"Cluster{vs[0]}") & (PC.v == f"Cluster{vs[1]}") & (PC["item"] == item)]
    else:
        mem = [f"Cluster{k}" for k in dict(FAMILIES)[vs]]
        z = PC[PC.f.isin([f"Cluster{k}" for k in FOCAL_CLUSTERS]) & PC.v.isin(mem) & (PC["item"] == item)]
    if z.empty: return None
    sg = np.sign(z.cliffs_delta.median())
    return dict(d=z.cliffs_delta.median(), q=z.q_fdr_by.max(),
                allsig=bool((z.sig & (np.sign(z.cliffs_delta) == sg)).all()))


M = [[cell(k, v, i) for k, v in cols] for _, i in rows]
dist_cols = [f for f, _, _ in DIST_FEATURES]
R = pd.read_parquet(FTU_ROIS, columns=["Label"] + dist_cols)
C = pd.read_parquet(CELLS, columns=["Label"] + dist_cols)

# ---------------- figure ----------------
def rc_for(F):
    return {"font.family": "sans-serif", "font.sans-serif": FONT_FAMILY,
            "svg.fonttype": "none" if SVG_EDITABLE_TEXT else "path", "pdf.fonttype": 42, "ps.fonttype": 42,
            "font.size": F["base"], "axes.labelsize": F["base"], "xtick.labelsize": F["tick"],
            "ytick.labelsize": F["tick"], "legend.fontsize": F["small"], "axes.spines.top": False,
            "axes.spines.right": False, "xtick.major.size": 2.5, "ytick.major.size": 2.5}


cmap, norm = plt.get_cmap("RdBu_r"), TwoSlopeNorm(0, -1, 1)
qsize = lambda q: next((s for b, s, _ in Q_BINS if q <= b), 5)
nd = len(DIST_FEATURES)
nrows_dist = math.ceil(nd / DIST_COLS)
n, nc = len(rows), len(cols)
n_ftu = sum(k == "FTU" for k, _ in cols)
n_pair = sum(k == "PAIR" for k, _ in cols)


def ax_inches(fig, ax):
    p = ax.get_position(); return p.width * fig.get_figwidth(), p.height * fig.get_figheight()


def draw_dotplot(fig, ax, F):
    """Panel a: effect-size dot plot; colour bar and legend are placed in inches below the rotated column labels."""
    for yi, row in enumerate(M):
        for xi, cc in enumerate(row):
            if cc is None:
                ax.text(xi, yi, "–", ha="center", va="center", color="#6B6B6B", fontsize=F["small"]); continue
            col = cmap(norm(np.clip(cc["d"], -1, 1)))
            # every dot is filled with its Cliff's delta colour; a black outline marks significant comparisons (q_BY < 0.05, |delta| > 0.147)
            ax.scatter(xi, yi, s=qsize(cc["q"]), c=[col], edgecolors="black" if cc["allsig"] else col,
                       linewidths=0.8 if cc["allsig"] else 0.3, zorder=3)
    ax.set_xlim(-0.6, nc + 0.55); ax.set_ylim(n - 0.5, -0.5)
    ax.set_xticks(range(nc)); ax.set_xticklabels([col_label(k, v) for k, v in cols], rotation=90)
    ax.set_yticks(range(n)); ax.set_yticklabels([marker_label(i) for _, i in rows], fontsize=F["tick"] - 2)
    spans, x0 = {}, 0                                     # column span of each section, in SECTIONS order
    for s in SECTIONS:
        spans[s] = (x0, x0 + len(_SEC[s]) - 1); x0 += len(_SEC[s])
    for s in SECTIONS[:-1]: ax.axvline(spans[s][1] + 0.5, color="0.75", lw=0.6)
    starts, prev = [], None
    for yi, (g, _) in enumerate(rows):
        if g != prev: starts.append((yi, g)); prev = g
    starts.append((n, None))
    for (y0, lab), (y1, _) in zip(starts[:-1], starts[1:]):
        if y0: ax.axhline(y0 - 0.5, xmax=(nc + 0.1) / (nc + 1.15), color="0.85", lw=0.5)
        ax.plot([nc - 0.35] * 2, [y0 - 0.3, y1 - 0.7], color="0.6", lw=0.8)
        ax.text(nc - 0.02, (y0 + y1 - 1) / 2, GROUP_LABELS.get(lab, lab), rotation=-90, ha="center", va="center",
                fontsize=F["small"], color="#6B6B6B")        # class names rotated 90 deg clockwise
    if n_pair:      # three sections: headers on two lines so they fit over their columns
        title = {"FTU": f"{FTU_DISPLAY.get(FOCAL, FOCAL)} vs\nFTUs", "CL": f"{FOCAL_SHORT} clusters\nvs families",
                 "PAIR": f"between {FOCAL_SHORT} clusters\n(cluster pairs)" if len(_SEC["PAIR"]) > 2 else "cluster\npair"}
        for s in SECTIONS: ax.text(sum(spans[s]) / 2, -0.85, title[s], ha="center", va="bottom", fontsize=F["base"], linespacing=1.0)
    else:
        ax.text((n_ftu - 1) / 2, -1.25, f"{FOCAL_SHORT} vs FTUs", ha="center", fontsize=F["base"])
        ax.text((n_ftu + nc - 1) / 2, -1.25, f"{FOCAL_CLUSTER_NAME} vs clusters", ha="center", fontsize=F["base"])
    ax.spines["bottom"].set_bounds(-0.5, nc - 0.5); ax.tick_params(axis="x", length=0)
    # colour bar and legend below the longest rotated column label, positioned in inches
    aw, ah = ax_inches(fig, ax)
    lab_in = max(len(col_label(k, v)) for k, v in cols) * F["tick"] / 72 * 0.52 + 0.1
    cy = -(lab_in + 0.35) / ah
    cax = ax.inset_axes([0.0, cy, 1.3 / aw, 0.07 / ah])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=[-1, 0, 1])
    cb.set_label("Cliff's δ vs column", fontsize=F["small"]); cb.ax.tick_params(labelsize=F["tick"])
    h = [Line2D([], [], ls="", marker="o", ms=np.sqrt(s), mfc="0.5", mec="0.5", label=l) for _, s, l in Q_BINS]
    h += [Line2D([], [], ls="", marker="o", ms=4, mfc="0.8", mec="black", mew=0.8, label=f"black outline: q$_{{BY}}$ < 0.05 and |δ| > {SIG_DELTA}")]
    ax.legend(handles=h, title="$q_{BY}$", loc="upper left", alignment="left", bbox_to_anchor=(1.55 / aw, cy + 0.2 / ah),
              handletextpad=0.2, labelspacing=0.2, frameon=False, ncol=1, fontsize=F["tick"], title_fontsize=F["small"])


# (b-...) distributions: each FTU (ROIs) followed by its CODEX clusters (cells); only the focal block is coloured
def build_layout(keep=None):
    """x position of every violin slot, block by block; keep(key) = False leaves a slot out (no placeholder)."""
    pos, x, bounds = [], 0.0, []
    for head, ftu, cl in BLOCKS:
        x0, n0 = x, len(pos)
        if ftu is not None and (keep is None or keep(ftu)):
            pos.append(("F", head, ftu, x, head)); x += 0.95
        for c in cl:
            if keep is None or keep(f"Cluster{c}"):
                pos.append(("C", CLUSTER_PROTEINS[c], f"Cluster{c}", x, c)); x += 0.8
        if len(pos) > n0: bounds.append((head, x0, x - 0.8)); x += 0.35
    return pos, bounds, x


pos, bounds, x = build_layout()
coloured = lambda head: COLOR_ALL_BLOCKS or head == FOCAL_BLOCK
block_of = {p[2]: next(h for h, a, b in bounds if a - 1e-9 <= p[3] <= b + 1e-9) for p in pos}
def dist_sig(typ, key, item):
    """FDR-BY significance stars vs FOCAL FTU (or FOCAL_CLUSTERS for clusters)."""
    if typ == "F":
        if not SHOW_FTU_STARS or key == FOCAL: return ""
        z = PF[(PF.f == FOCAL) & (PF.v == key) & (PF["item"] == item)]
        return "" if z.empty else sig_stars(z.q_fdr_by.iloc[0])
    if not SHOW_CLUSTER_STARS or key in [f"Cluster{c}" for c in FOCAL_CLUSTERS]: return ""
    z = PC[PC.f.isin([f"Cluster{c}" for c in FOCAL_CLUSTERS]) & (PC.v == key) & (PC["item"] == item)]
    return "" if z.empty else sig_stars(z.q_fdr_by.max())


def draw_violin(fig, axd, k, F, xticks=True, xlabel=True, headers=True):
    """One distribution panel: FTU ROIs beside their CODEX clusters, brackets between significant cluster pairs."""
    f, title, unit = DIST_FEATURES[k]
    title = ION_RENAMES.get(f, title)
    allv, star_pts = [], []
    # units without data for this feature are removed, the rest closes up
    has = lambda key: len((R.loc[R.Label == key, f] if key in set(R.Label) else C.loc[C.Label == key, f]).dropna()) > 0
    pos, bounds, x = build_layout(has)
    for typ, lab, key, xp, ref in pos:
        head = block_of[key]; on = coloured(head)
        colr = (FTU_COLORS[ref] if typ == "F" else CLUSTER_COLORS[ref]) if on else (FTU_GREY if typ == "F" else CLUSTER_GREY)
        v = (R.loc[R.Label == key, f] if typ == "F" else C.loc[C.Label == key, f]).dropna().values
        if typ == "F" and len(v) < 40:      # small FTU groups (e.g. glomeruli) as individual ROIs
            v_plot = v
            rng = np.random.default_rng(0)
            axd.scatter(xp + rng.uniform(-0.15, 0.15, len(v)), v, s=6, color=colr if on else "0.3", lw=0, zorder=3)
        else:
            if TRIM_OUTLIERS_IQR is not None:
                q1, q3 = np.percentile(v, [25, 75])
                iqr = q3 - q1
                trimmed = v[(v >= q1 - TRIM_OUTLIERS_IQR * iqr) & (v <= q3 + TRIM_OUTLIERS_IQR * iqr)]
                v_plot = trimmed if len(trimmed) else v
            else:
                v_plot = v
            vp = axd.violinplot([v_plot], positions=[xp], showextrema=False, widths=0.8 if typ == "F" else 0.62)
            b = vp["bodies"][0]
            b.set_facecolor(colr); b.set_alpha(1)
            b.set_edgecolor("0.3" if (typ == "C" or on) else "none"); b.set_linewidth(0.4)
        allv.append(v_plot)
        w = 0.3 if typ == "F" else 0.22
        axd.hlines(np.median(v), xp - w, xp + w, color="k", lw=1.1, zorder=4)
        st = dist_sig(typ, key, f)
        if st:
            star_pts.append((xp, st))
    for head, a, b_ in bounds:
        if head == FOCAL_BLOCK:
            _c = np.array(matplotlib.colors.to_rgb(FTU_COLORS[FOCAL_BLOCK]))
            axd.axvspan(a - 0.5, b_ + 0.45, color=tuple(1 - 0.12 * (1 - _c)), zorder=0, lw=0)   # pale tint of the focal colour
    for (_, _, bb), (_, a2, _) in zip(bounds[:-1], bounds[1:]):
        axd.axvline((bb + a2) / 2 + 0.0, color="0.88", lw=0.5, zorder=0)           # block separators
    # y-range = full extent of every drawn violin body / point (bodies already exclude Tukey outliers), so nothing is clipped
    lo = min(float(np.min(a)) for a in allv); hi = max(float(np.max(a)) for a in allv)
    for typ, lab, key, xp, ref in pos:                           # individually drawn ROI points are never clipped
        v = (R.loc[R.Label == key, f] if typ == "F" else C.loc[C.Label == key, f]).dropna().values
        if typ == "F" and 0 < len(v) < 40: lo, hi = min(lo, v.min()), max(hi, v.max())
    span = max(hi - lo, 1e-9); top = hi + span * 0.04
    if SHOW_BRACKETS and len(BRACKET_CLUSTERS) > 1:
        # brackets between clusters whose difference is significant (q_BY < 0.05, |delta| > 0.147); shortest span lowest,
        # each bracket on the lowest level where it does not collide with another, stars = q_BY bin
        xs = {int(p[2][7:]): p[3] for p in pos if p[0] == "C"}
        pairs = []
        for ia, a in enumerate(BRACKET_CLUSTERS):
            for b in BRACKET_CLUSTERS[ia + 1:]:
                z = PC[(PC.f == f"Cluster{a}") & (PC.v == f"Cluster{b}") & (PC["item"] == f)]
                if not z.empty and bool(z.sig.iloc[0]): pairs.append((min(xs[a], xs[b]), max(xs[a], xs[b]), sig_stars(z.q_fdr_by.iloc[0])))
        pairs.sort(key=lambda p: (p[1] - p[0], p[0]))
        dx, levels, placed = 0.09, [], []
        upi = (x - 0.05) / ax_inches(fig, axd)[0]          # x data units per inch
        for x0, x1, st in pairs:
            # horizontal room a bracket needs = the wider of its span and its star label (~0.06 in per star at 7 pt bold)
            cen = (x0 + x1) / 2; hw = max((x1 - x0) / 2, len(st) * 0.06 * F["tick"] / 7 * upi / 2) + 0.05
            for li, Lv in enumerate(levels):
                if all(cen + hw < a or cen - hw > b for a, b in Lv):
                    Lv.append((cen - hw, cen + hw)); placed.append((li, x0, x1, st)); break
            else:
                levels.append([(cen - hw, cen + hw)]); placed.append((len(levels) - 1, x0, x1, st))
        nlev = len(levels); y0 = top + span * 0.02
        if nlev:
            # level spacing is a fixed fraction of the final panel height, so stars never collide whatever the data range
            frac = min(0.085, 0.62 / nlev)
            T = (y0 - (lo - span * 0.06)) / (1 - frac * nlev); step = frac * T
            for li, x0, x1, st in placed:
                yb = y0 + li * step
                axd.plot([x0 + dx, x0 + dx, x1 - dx, x1 - dx], [yb - 0.3 * step, yb, yb, yb - 0.3 * step],
                         color="0.25", lw=0.7, solid_capstyle="butt", zorder=5)
                axd.text((x0 + x1) / 2, yb - 0.12 * step, st, ha="center", va="bottom", fontsize=F["tick"],
                         fontweight="bold", color="#222222", zorder=5)
            top = y0 + nlev * step - span * 0.02
    axd.set_ylim(lo - span * 0.06, top + span * 0.02); axd.set_xlim(-0.55, x - 0.6)
    for xp, st in star_pts:
        axd.text(xp, 1.015, st, transform=axd.get_xaxis_transform(), ha="center", va="bottom",
                 fontsize=F["tick"], fontweight="bold", color="#222222", clip_on=False)
    axd.set_xticks([p[3] for p in pos])
    axd.set_xticklabels([p[1] for p in pos] if xticks else [], rotation=90)
    if xticks:
        for t, p in zip(axd.get_xticklabels(), pos):
            if p[0] == "F": t.set_fontweight("bold")
    else:
        axd.tick_params(axis="x", length=0)
    if xlabel: axd.set_xlabel("AF FTU and CODEX cluster Biomarkers", labelpad=2)
    axd.set_ylabel(f"{title}\n({unit})", labelpad=2)
    if headers:                                        # block headers above the stars
        hy = 1.015 + (F["tick"] + 4) / 72 / ax_inches(fig, axd)[1]
        for head, a, b_ in bounds:
            axd.text((a + b_) / 2, hy, head, transform=axd.get_xaxis_transform(), ha="center", va="bottom",
                     fontsize=F["base"], fontweight="bold", color="#333333", clip_on=False)
    return title


def fixed_figure(ax_w, ax_h, left=3.0, bottom=3.0, right=1.0, top=1.0):
    """A figure whose plot area is exactly ax_w x ax_h inches; the tight save trims the margins without rescaling."""
    W, H = left + ax_w + right, bottom + ax_h + top
    fig = plt.figure(figsize=(W, H))
    return fig, fig.add_axes([left / W, bottom / H, ax_w / W, ax_h / H])


saved = []
if SAVE_COMBINED:
    with plt.rc_context(rc_for(FONT)):
        # the dot-plot panel grows with its number of columns (10 columns = 0.95) while the violin panels keep one size
        LEFT_RATIO = 0.95 if FIGURE in ("GL", "PT") else max(0.7, 0.95 * len(cols) / 10)
        fig = plt.figure(figsize=(FIG_W * (LEFT_RATIO + 1.35 * DIST_COLS) / (0.95 + 1.35 * DIST_COLS), ROW_H * nrows_dist + 1.15))
        gs = GridSpec(nrows_dist, 1 + DIST_COLS, figure=fig, width_ratios=[LEFT_RATIO] + [1.35] * DIST_COLS,
                      wspace=0.34, hspace=0.22, left=0.11, right=0.995, top=0.94, bottom=0.18)
        draw_dotplot(fig, fig.add_subplot(gs[:, 0]), FONT)
        for k in range(nd):
            row_i, col_i = divmod(k, DIST_COLS)
            last_in_col = (k + DIST_COLS) >= nd
            draw_violin(fig, fig.add_subplot(gs[row_i, 1 + col_i]), k, FONT,
                        xticks=last_in_col, xlabel=last_in_col, headers=row_i == 0)
        fig.savefig(OUT, dpi=300, bbox_inches="tight"); saved.append(OUT)
        if SAVE_SPLIT: plt.close(fig)

if SAVE_SPLIT:
    PANEL_DIR = Path(f"{FIGURE}_panels"); PANEL_DIR.mkdir(exist_ok=True)
    slug = lambda t: re.sub(r"[^A-Za-z0-9]+", "_", t).strip("_")
    with plt.rc_context(rc_for(DOT_FONT)):
        figd, axd_ = fixed_figure(DOT_COL_W * (nc + 1.15), DOT_ROW_H * n, left=2.0, bottom=4.5)
        draw_dotplot(figd, axd_, DOT_FONT)
        p = PANEL_DIR / f"{FIGURE}_a_dotplot.{SPLIT_FORMAT}"; figd.savefig(p, dpi=300, bbox_inches="tight"); saved.append(p)
        plt.close(figd)
    with plt.rc_context(rc_for(VIOLIN_FONT)):
        for k in range(nd):
            figv, axv = fixed_figure(VIOLIN_AX_W, VIOLIN_AX_H)
            t = draw_violin(figv, axv, k, VIOLIN_FONT, xticks=SPLIT_VIOLIN_XTICKS, xlabel=SPLIT_VIOLIN_XTICKS,
                            headers=SPLIT_VIOLIN_HEADERS)
            p = PANEL_DIR / f"{FIGURE}_{chr(ord('b') + k)}_{slug(t)}.{SPLIT_FORMAT}"
            figv.savefig(p, dpi=300, bbox_inches="tight"); saved.append(p)
            plt.close(figv)
print("saved:", *saved, sep="\n  ")
