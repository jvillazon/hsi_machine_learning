#!/usr/bin/env python3
"""
run_lineage_neighborhood_pipeline.py
====================================
Unified, joblib-parallelized polygon-based spatial neighborhood pipeline for ANY
Visium lineage compartment (``interstitial``, ``immune``, ``vasc``, ``pt``,
``tal``, ``dn``, ``tdl``, ``dct``, ``glom``) or a custom lineage list.

Architecture
------------
1. Selects target compartment lineages passing ``--min-matched-pct 1.0``
   (>= 1% of matched compartment cells with top-5 >= 10%).
2. Rasterizes the actual anchor cell masks (``Vertices_JSON``), dilates outward
   by ``--distance-um`` (default 50 um), and merges overlapping masks of each
   lineage into discrete polygon instances (keeping full 50 um polygons in
   every lineage group).
3. Quantifies all aligned optical (5 channels) and unaligned MALDI (464 neg +
   pos ion channels via .i2r.json) value images directly inside those polygons
   via ``image_masking_updated.GeometryQuantifier`` (strictly positive finite
   pixels ``(val > 0) & np.isfinite(val)``, S24 Redox masked to NaN):
     - Per-polygon-instance pixel Median, IQR, Mean, and % positive pixels.
     - Pooled per-lineage pixel Median + IQR compared against a single
       Tissue-Wide Mean baseline.
     - Pairwise Lineage A vs. Lineage B differential across all 469 features
       (inclusive polygons, stratified by Sample_ID x Dominant_Region, with
       shared area overlap % reported).
4. Quantifies CODEX cell-mask counts and densities (cells / mm^2 across ``unit``,
   ``Label`` Cluster1-26, and ``group``) inside each lineage's polygons against
   both the single Tissue-Wide Cell Density and pairwise across lineages.
"""

import argparse
import json
import os
import sys
import time
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Polygon as MplPolygon
import numpy as np
import pandas as pd
import tifffile
from joblib import Parallel, delayed
from scipy import stats

THIS_DIR = Path(__file__).resolve().parent
MULTIMODAL_GUI_ROOT = Path(r"c:\Users\jvill\Documents\GitHub\multimodal_gui")
for p in (THIS_DIR, MULTIMODAL_GUI_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from image_masking_updated import (
    CONFIG as MASKING_CONFIG,
    VAL_CONFIGS,
    GeometryQuantifier,
    compute_dilation_pixels,
    load_channel_annotations,
    resolve_roi_resolution,
    resolve_sample_val_configs,
    robust_normalize_roi_medians_per_sample,
)
from core.visium_neighborhood import (
    MIN_CLIFFS_DELTA,
    OPTICAL_FEATURES,
    _bh,
    _by,
    _cmh,
    _stratified_mwu,
    interpret_cliffs_delta,
    p_to_stars,
)

DEFAULT_CELLS_PARQUET = Path(
    r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data"
    r"\gradient-analysis_output-final_processed\enriched_cells_rois-k5_processed.parquet"
)
DEFAULT_SPOTS_PARQUET = Path(
    r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data"
    r"\VISIUM\visium_spots_wsi_multisample.parquet"
)
DEFAULT_DATASET_ROOT = Path(MASKING_CONFIG["base_dir"])
DEFAULT_LINEAGE_MAP_JSON = MULTIMODAL_GUI_ROOT / "core" / "visium_unit_lineage_map.json"
DEFAULT_CLUSTER_CONFIG_JSON = THIS_DIR / "configs" / "kidney_clusters-regions.json"
DEFAULT_OUTPUT_ROOT = Path(
    r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data"
)

COLLAGEN_FEATURES: Tuple[str, ...] = ("Collagen_Thickness", "Collagen_Coherence")
CANONICAL_CLUSTERS: List[str] = [f"Cluster{i}" for i in range(1, 27)]
DEFAULT_UNIT_COLORS: Dict[str, str] = {
    "Cluster1": "#eb2d13",
    "Cluster2": "#0a8416",
    "Cluster3": "#10c922",
    "Cluster4": "#13eb28",
    "Cluster5": "#7af487",
    "Cluster6": "#84530a",
    "Cluster7": "#f4c37a",
    "Cluster8": "#840a62",
    "Cluster9": "#f47ad2",
    "Cluster10": "#ffaaff",
    "Cluster11": "#ebd613",
    "Cluster12": "#0a3b84",
    "Cluster13": "#0e52b7",
    "Cluster14": "#0e55ff",
    "Cluster15": "#1369eb",
    "Cluster16": "#478af0",
    "Cluster17": "#7aabf4",
    "Cluster18": "#0a8484",
    "Cluster19": "#10c9c9",
    "Cluster20": "#35eeee",
    "Cluster21": "#aaffff",
    "Cluster22": "#aa5500",
    "Cluster23": "#ff5500",
    "Cluster24": "#ffaa00",
    "Cluster25": "#ffaa7f",
    "Cluster26": "#9913eb",
}
SHARED_META_COLS: List[str] = [
    "UID",
    "ROI_instance",
    "ROI_Number",
    "Sample_ID",
    "Label",
    "Lineage_Instance_ID",
    "Region",
    "Dominant_Region",
    "Centroid_X",
    "Centroid_Y",
    "Area_px",
    "pixel_size_um",
    "Vertices_JSON",
]

# Explicit full Optical + MALDI configuration list (so temporary edits to VAL_CONFIGS in image_masking_updated.py do not drop modalities)
FULL_MULTIMODAL_VAL_CONFIGS: List[Dict[str, Any]] = [
    {
        "name": "Negative_Ion",
        "type": "unaligned",
        "image_path": r"{sample_dir}\values\*neg_ion.tiff",
        "annotations": r"{sample_dir}\annotations\neg_ion-annotations.csv",
        "transform_json": r"{sample_dir}\transform\*neg_ion*.i2r.json",
        "reverse_transform": True,
        "dilation_um": 0,
        "prefix": "",
    },
    {
        "name": "Positive_Ion",
        "type": "unaligned",
        "image_path": r"{sample_dir}\values\*pos_ion.tiff",
        "annotations": r"{sample_dir}\annotations\pos_ion-annotations.csv",
        "transform_json": r"{sample_dir}\transform\*pos_ion*.i2r.json",
        "reverse_transform": True,
        "dilation_um": 0,
        "prefix": "",
    },
    {
        "name": "Redox_Ratio",
        "type": "aligned",
        "image_path": r"{sample_dir}\values\*-Redox-ratio*tif*",
        "annotations": {0: "Redox"},
        "transform_json": None,
        "reverse_transform": False,
        "dilation_um": 0,
        "prefix": "",
    },
    {
        "name": "Lipid_Unsaturation_Ratio",
        "type": "aligned",
        "image_path": r"{sample_dir}\values\*-Lipid_Unsaturation-ratio*tif*",
        "annotations": {0: "Lipid_Unsaturation"},
        "transform_json": None,
        "reverse_transform": False,
        "dilation_um": 0,
        "prefix": "",
    },
    {
        "name": "Lipid_to_Protein_Ratio",
        "type": "aligned",
        "image_path": r"{sample_dir}\values\*-Lipid_to_Protein-ratio*tif*",
        "annotations": {0: "Lipid_to_Protein"},
        "transform_json": None,
        "reverse_transform": False,
        "dilation_um": 0,
        "prefix": "",
    },
    {
        "name": "Collagen_Thickness",
        "type": "aligned",
        "image_path": r"{sample_dir}\values\*-Collagen_Thickness-collagen*tif*",
        "annotations": {0: "Collagen_Thickness"},
        "transform_json": None,
        "reverse_transform": False,
        "dilation_um": 0,
        "prefix": "",
    },
    {
        "name": "Collagen_Coherence",
        "type": "aligned",
        "image_path": r"{sample_dir}\values\*-Collagen_Coherence-collagen*tif*",
        "annotations": {0: "Collagen_Coherence"},
        "transform_json": None,
        "reverse_transform": False,
        "dilation_um": 0,
        "prefix": "",
    },
]

TARGET_GROUP_MAP: Dict[str, Tuple[str, List[str]]] = {
    "interstitial": ("INTERSTITIAL", ["interstitial"]),
    "immune":       ("IMMUNE",       ["immune"]),
    "vascular":         ("VASC",         ["endothelium", "pericytes", "vsmcs"]),
    "pt":           ("PT",           ["pt |"]),
    "tal":          ("TAL",          ["tal |"]),
    "dn":           ("DN",           ["dn |"]),
    "tdl":          ("TDL",          ["tdl |"]),
    "dct":          ("DCT",          ["dct |"]),
    "glom":         ("GLOM",         ["glomeruli"]),
}


# ---------------------------------------------------------------------------
# 1. Lineage Selection & Top-5 Score Parsing
# ---------------------------------------------------------------------------

def get_target_channels(target: str, lineage_map_json: Path) -> Tuple[str, List[str]]:
    key = target.strip().lower()
    if key not in TARGET_GROUP_MAP:
        raise ValueError(f"Unknown --target {target!r}. Choose from: {sorted(TARGET_GROUP_MAP)}")
    group_name, unit_pats = TARGET_GROUP_MAP[key]
    with open(lineage_map_json, "r", encoding="utf-8") as f:
        lmap = json.load(f)["unit_to_visium"]
    channels: List[str] = []
    for u, ch_list in lmap.items():
        u_low = u.lower()
        if any(pat in u_low for pat in unit_pats):
            for ch in ch_list:
                if ch not in channels:
                    channels.append(ch)
    return group_name, channels


def build_top5_score_matrix(
    df: pd.DataFrame,
    channels: List[str],
    top1_col: str = "lineage_top1",
    top1_pct_col: str = "lineage_top1_pct",
    top2_5_col: str = "lineage_top2_5_summary",
    top1_only: bool = True,
) -> pd.DataFrame:
    ch_to_idx = {c: i for i, c in enumerate(channels)}
    mat = np.zeros((len(df), len(channels)), dtype=np.float32)

    if top1_col in df.columns:
        t1 = df[top1_col].fillna("").astype(str).str.strip().to_numpy()
        if top1_only:
            for ch, col_i in ch_to_idx.items():
                m = t1 == ch
                if m.any():
                    mat[m, col_i] = 100.0
            return pd.DataFrame(mat, index=df.index, columns=channels)
        if top1_pct_col in df.columns:
            p1 = pd.to_numeric(df[top1_pct_col], errors="coerce").fillna(0.0).to_numpy(dtype=np.float32)
            for ch, col_i in ch_to_idx.items():
                m = t1 == ch
                if m.any():
                    mat[m, col_i] = p1[m]

    if top2_5_col in df.columns:
        summaries = df[top2_5_col].fillna("").astype(str).to_numpy()
        for row_i, s in enumerate(summaries):
            if not s:
                continue
            for token in s.split("|"):
                parts = token.rsplit(":", 1)
                if len(parts) != 2:
                    continue
                col_i = ch_to_idx.get(parts[0].strip())
                if col_i is None:
                    continue
                try:
                    val = float(parts[1].strip().rstrip("%"))
                except ValueError:
                    continue
                if val > mat[row_i, col_i]:
                    mat[row_i, col_i] = val
    return pd.DataFrame(mat, index=df.index, columns=channels)


def select_target_lineages(
    cells_df: pd.DataFrame,
    spots_df: pd.DataFrame,
    group_name: str,
    channels: List[str],
    top5_scores: pd.DataFrame,
    min_matched_pct: float = 1.0,
    top5_min_pct: float = 10.0,
    explicit_lineages: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, List[str]]:
    grp_mask = (cells_df["group"].astype(str) == group_name).to_numpy()
    t1 = cells_df["lineage_top1"].fillna("").astype(str).str.strip().to_numpy()
    matched = grp_mask & ~np.isin(t1, ["", "unmatched_in_spot", "out_of_range"])
    n_matched_total = int(matched.sum())
    min_cells_cutoff = int(np.ceil(n_matched_total * (float(min_matched_pct) / 100.0)))

    score_cols = [f"score_{c}" for c in channels if f"score_{c}" in spots_df.columns]
    grand_spot_score = float(spots_df[score_cols].sum().sum()) if score_cols else 1.0

    explicit_set = set(explicit_lineages) if explicit_lineages else None
    rows = []
    for ch in channels:
        m5 = grp_mask & (top5_scores[ch].to_numpy() >= float(top5_min_pct))
        n_cells = int(m5.sum())
        pct_matched = 100.0 * n_cells / max(n_matched_total, 1)
        sc_col = f"score_{ch}"
        spot_sum = float(spots_df[sc_col].sum()) if sc_col in spots_df.columns else 0.0
        is_sel = (ch in explicit_set) if explicit_set is not None else (n_cells >= min_cells_cutoff)
        rows.append({
            "channel": ch,
            "n_cells_top5_ge_min": n_cells,
            "pct_of_matched_compartment": pct_matched,
            "min_cells_cutoff": min_cells_cutoff,
            "n_matched_compartment_total": n_matched_total,
            "visium_spot_score_sum": spot_sum,
            "pct_of_visium_compartment_score": 100.0 * spot_sum / max(grand_spot_score, 1.0),
            "selected": bool(is_sel),
        })
    summary = pd.DataFrame(rows).sort_values("n_cells_top5_ge_min", ascending=False).reset_index(drop=True)
    selected = summary.loc[summary["selected"], "channel"].tolist()
    return summary, selected


# ---------------------------------------------------------------------------
# 2. On-Tissue Area & Cell-Mask Dilated Polygon Builder
# ---------------------------------------------------------------------------

def compute_sample_tissue_area_mm2(sample_dir: Path, h: int, w: int, px_um: float, sf: float = 0.25) -> float:
    """Measure true on-tissue section area (mm^2) for tissue-wide cell density baseline.

    Intersects ``drawn_regions-anatomical_zones-adjusted.parquet`` (if available)
    with a morphologically closed ``Lipid_to_Protein > 0`` tissue mask so off-slide
    glass overhang is trimmed while internal tubular/vascular lumens stay included.
    """
    h_sc = max(4, int(np.ceil(h * sf)))
    w_sc = max(4, int(np.ceil(w * sf)))

    lp_files = sorted((sample_dir / "values").glob("*-Lipid_to_Protein-ratio*tif*"))
    if lp_files:
        with tifffile.TiffFile(lp_files[0]) as tif:
            lp = tif.pages[0].asarray()
        lp_sc = cv2.resize((np.isfinite(lp) & (lp > 0)).astype(np.uint8), (w_sc, h_sc), interpolation=cv2.INTER_NEAREST)
        k_rad = max(3, int(round((25.0 / max(px_um, 1e-6)) * sf)))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k_rad + 1, 2 * k_rad + 1))
        tissue_sc = cv2.morphologyEx(lp_sc, cv2.MORPH_CLOSE, kernel) > 0
    else:
        tissue_sc = np.ones((h_sc, w_sc), dtype=bool)

    reg_pq = sample_dir / "drawn_regions-anatomical_zones-adjusted.parquet"
    if reg_pq.is_file():
        rdf = pd.read_parquet(reg_pq)
        rmask = np.zeros((h_sc, w_sc), dtype=np.uint8)
        for v in rdf["Vertices_JSON"]:
            pts = np.round(np.asarray(json.loads(v), dtype=np.float64) * sf).astype(np.int32)
            if len(pts) >= 3:
                cv2.fillPoly(rmask, [pts.reshape((-1, 1, 2))], 1)
        tissue_sc = tissue_sc & (rmask > 0)

    area_px = float(tissue_sc.sum()) / (sf * sf)
    return area_px * (px_um * px_um) / 1e6


def extract_cell_mask_dilated_polygons_for_sample(
    s_cells: pd.DataFrame,
    sample_id: str,
    selected_lineages: List[str],
    grp_mask_sample: np.ndarray,
    top5_scores_sample: pd.DataFrame,
    top5_min_pct: float = 10.0,
    distance_um: float = 50.0,
    scale_factor: float = 0.25,
    simplify_eps_px: float = 2.0,
    start_instance_id: int = 1,
) -> Tuple[pd.DataFrame, Dict[Tuple[str, str], pd.DataFrame], Dict[str, np.ndarray]]:
    """Dilate actual anchor cell masks (Vertices_JSON) by ``distance_um`` and merge overlapping polygons.

    Returns
    -------
    - ``poly_df``: DataFrame of merged polygon instances across all ``selected_lineages`` for this sample
    - ``cell_counts_by_level``: dict ``{(level_col, type_name): counts_per_poly}``? Stored cleanly as
      ``{(level_col): DataFrame (index=poly_df.index, columns=unique_cell_types)}``
    - ``lineage_binary_masks_sc``: downsampled 2D bool mask per lineage (for exact pairwise overlap %)
    """
    h = int(s_cells["Image_Height"].iloc[0])
    w = int(s_cells["Image_Width"].iloc[0])
    px_um = float(pd.to_numeric(s_cells["pixel_size_um"], errors="coerce").fillna(0.65).median())
    sf = float(scale_factor)
    h_sc = max(4, int(np.ceil(h * sf)) + 2)
    w_sc = max(4, int(np.ceil(w * sf)) + 2)
    r_px = float(distance_um) / max(px_um, 1e-6)
    r_sc = float(r_px * sf)
    eps_sc = max(0.25, float(simplify_eps_px) * sf)

    xs = pd.to_numeric(s_cells["Centroid_X"], errors="coerce").to_numpy(dtype=np.float64)
    ys = pd.to_numeric(s_cells["Centroid_Y"], errors="coerce").to_numpy(dtype=np.float64)
    valid_xy = np.isfinite(xs) & np.isfinite(ys)
    cx_sc = np.clip(np.round(xs * sf).astype(np.int32), 0, w_sc - 1)
    cy_sc = np.clip(np.round(ys * sf).astype(np.int32), 0, h_sc - 1)

    has_vjson = "Vertices_JSON" in s_cells.columns
    vjson_arr = s_cells["Vertices_JSON"].values if has_vjson else None
    regs_arr = s_cells["Region_clean"].fillna("").astype(str).to_numpy()

    level_cols = [c for c in ("unit", "Label", "group") if c in s_cells.columns]
    level_arrays = {c: s_cells[c].fillna("Unassigned").astype(str).to_numpy() for c in level_cols}
    level_uniques = {c: sorted(pd.unique(arr)) for c, arr in level_arrays.items()}

    records: List[Dict[str, Any]] = []
    per_level_rows: Dict[str, List[np.ndarray]] = {c: [] for c in level_cols}
    lineage_masks_sc: Dict[str, np.ndarray] = {}
    inst_counter = int(start_instance_id)

    for lin in selected_lineages:
        anc_mask = grp_mask_sample & (top5_scores_sample[lin].to_numpy() >= float(top5_min_pct)) & valid_xy
        anc_idx = np.flatnonzero(anc_mask)
        if len(anc_idx) == 0:
            lineage_masks_sc[lin] = np.zeros((h_sc, w_sc), dtype=bool)
            continue

        # Rasterize actual anchor cell masks (Vertices_JSON) onto seed canvas (0 = anchor, 255 = bg)
        seed = np.full((h_sc, w_sc), 255, dtype=np.uint8)
        for ai in anc_idx:
            drew_poly = False
            if has_vjson and vjson_arr[ai]:
                try:
                    pts = np.round(np.asarray(json.loads(vjson_arr[ai]), dtype=np.float64) * sf).astype(np.int32)
                    if pts.ndim == 2 and len(pts) >= 3:
                        cv2.fillPoly(seed, [pts.reshape((-1, 1, 2))], 0)
                        drew_poly = True
                except Exception:
                    pass
            if not drew_poly:
                seed[cy_sc[ai], cx_sc[ai]] = 0

        # Exact Euclidean dilation around the cell masks by distance_um
        dist_sc = cv2.distanceTransform(seed, cv2.DIST_L2, 5)
        dil_bin = (dist_sc <= r_sc).astype(np.uint8) * 255
        lineage_masks_sc[lin] = dil_bin > 0

        n_comp, comp_img = cv2.connectedComponents(dil_bin, connectivity=8)
        if n_comp <= 1:
            continue

        # Map all sample cells to connected component IDs in O(1)
        cell_cids = np.where(valid_xy, comp_img[cy_sc, cx_sc], 0)
        nz_cells = np.flatnonzero(cell_cids > 0)
        order = np.argsort(cell_cids[nz_cells], kind="mergesort")
        s_cells_idx = nz_cells[order]
        s_cids = cell_cids[s_cells_idx]
        u_cids, sp_pos = np.unique(s_cids, return_index=True)
        cid_to_members: Dict[int, np.ndarray] = {}
        for k_i, cid in enumerate(u_cids):
            st = sp_pos[k_i]
            en = sp_pos[k_i + 1] if (k_i + 1 < len(sp_pos)) else len(s_cells_idx)
            cid_to_members[int(cid)] = s_cells_idx[st:en]

        contours, _ = cv2.findContours(dil_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lin_inst = 1
        for cnt in contours:
            if len(cnt) < 3:
                continue
            pt0 = cnt[0, 0]
            cid = int(comp_img[int(pt0[1]), int(pt0[0])])
            if cid <= 0:
                continue
            members = cid_to_members.get(cid, np.empty(0, dtype=int))
            n_anc = int(anc_mask[members].sum()) if len(members) else 0
            if n_anc < 1:
                continue

            approx = cv2.approxPolyDP(cnt, eps_sc, True)
            pts_sc = approx.reshape(-1, 2).astype(np.float64)
            if len(pts_sc) < 3:
                pts_sc = cnt.reshape(-1, 2).astype(np.float64)
            verts_xy = np.column_stack([pts_sc[:, 0] / sf, pts_sc[:, 1] / sf])

            area_px = float((comp_img == cid).sum()) / (sf * sf)
            area_um2 = area_px * (px_um * px_um)
            area_mm2 = area_um2 / 1e6

            dom_reg = ""
            if len(members) > 0:
                m_regs = regs_arr[members]
                m_regs = m_regs[m_regs != ""]
                if len(m_regs) > 0:
                    vr, cr = np.unique(m_regs, return_counts=True)
                    dom_reg = str(vr[int(np.argmax(cr))])

            # Count every cell type inside this polygon instance
            for c_col in level_cols:
                u_list = level_uniques[c_col]
                t_to_i = {t: idx_t for idx_t, t in enumerate(u_list)}
                cnt_vec = np.zeros(len(u_list), dtype=np.int32)
                if len(members) > 0:
                    vt, ct = np.unique(level_arrays[c_col][members], return_counts=True)
                    for t_val, c_val in zip(vt, ct):
                        cnt_vec[t_to_i[str(t_val)]] = int(c_val)
                per_level_rows[c_col].append(cnt_vec)

            n_imm = int((level_arrays["group"][members] == "IMMUNE").sum()) if ("group" in level_arrays and len(members)) else 0
            lbl_members = level_arrays["Label"][members] if ("Label" in level_arrays and len(members)) else np.empty(0, dtype=object)
            n_c22 = int((lbl_members == "Cluster22").sum())
            n_c23 = int((lbl_members == "Cluster23").sum())
            n_c24 = int((lbl_members == "Cluster24").sum())
            n_c25 = int((lbl_members == "Cluster25").sum())

            records.append({
                "UID": f"NICHE_{sample_id}_{lin}_{lin_inst:04d}",
                "ROI_instance": inst_counter,
                "ROI_Number": inst_counter,
                "Region_Index": inst_counter,
                "Sample_ID": sample_id,
                "Label": lin,
                "Lineage_Instance_ID": f"{lin}_{lin_inst:04d}",
                "Region": dom_reg,
                "Dominant_Region": dom_reg,
                "Distance_um": float(distance_um),
                "pixel_size_um": px_um,
                "Centroid_X": float(np.mean(verts_xy[:, 0])),
                "Centroid_Y": float(np.mean(verts_xy[:, 1])),
                "Area_px": area_px,
                "Area_um2": area_um2,
                "Area_mm2": area_mm2,
                "N_Vertices": int(len(verts_xy)),
                "N_Anchors": n_anc,
                "N_Cells_Inside": int(len(members)),
                "Total_Cell_Density_mm2": (float(len(members)) / area_mm2) if area_mm2 > 0 else np.nan,
                "N_Immune_Inside": n_imm,
                "N_Cluster22_Inside": n_c22,
                "N_Cluster23_Inside": n_c23,
                "N_Cluster24_Inside": n_c24,
                "N_Cluster25_Inside": n_c25,
                "Immune_Density_per_mm2": (n_imm / area_mm2) if area_mm2 > 0 else np.nan,
                "Cluster22_Density_per_mm2": (n_c22 / area_mm2) if area_mm2 > 0 else np.nan,
                "Cluster23_Density_per_mm2": (n_c23 / area_mm2) if area_mm2 > 0 else np.nan,
                "Cluster24_Density_per_mm2": (n_c24 / area_mm2) if area_mm2 > 0 else np.nan,
                "Cluster25_Density_per_mm2": (n_c25 / area_mm2) if area_mm2 > 0 else np.nan,
                "layer_origin": f"Dilated Cell-Mask Niche ({lin}, {distance_um:.0f} um)",
                "Vertices_JSON": json.dumps(np.round(verts_xy, 2).tolist()),
            })
            inst_counter += 1
            lin_inst += 1

    poly_df = pd.DataFrame(records)
    counts_dfs: Dict[str, pd.DataFrame] = {}
    for c_col in level_cols:
        mat = np.vstack(per_level_rows[c_col]) if per_level_rows[c_col] else np.zeros((0, len(level_uniques[c_col])), dtype=np.int32)
        counts_dfs[c_col] = pd.DataFrame(mat, index=poly_df.index, columns=level_uniques[c_col])
    return poly_df, counts_dfs, lineage_masks_sc


# ---------------------------------------------------------------------------
# 3. Pairwise Lineage Worker (Biomarkers + Cell-Mask Densities)
# ---------------------------------------------------------------------------

def _run_pairwise_lineage_contrast(
    lin_a: str,
    lin_b: str,
    poly_meta: pd.DataFrame,
    norm_med_mat: np.ndarray,
    det_mat: np.ndarray,
    features: List[str],
    ftypes: Dict[str, str],
    pooled_lookup: Dict[Tuple[str, str], Dict[str, float]],
    tissue_median_lookup: Dict[str, float],
    tissue_iqr_lookup: Dict[str, float],
    overlap_info: Dict[str, float],
    cell_density_mats: Dict[str, Tuple[List[str], np.ndarray, np.ndarray, Dict[str, float]]],
    min_instances: int = 3,
    alpha: float = 0.05,
) -> Tuple[Dict[str, Any], pd.DataFrame, pd.DataFrame]:
    """Compare Lineage A vs Lineage B polygon instances across 469 features + cell densities."""
    pair_name = f"{lin_a} vs {lin_b}"
    labels = poly_meta["Label"].to_numpy()
    strata = (poly_meta["Sample_ID"].astype(str) + "|" + poly_meta["Dominant_Region"].astype(str)).to_numpy()
    areas_mm2 = poly_meta["Area_mm2"].to_numpy(dtype=np.float64)

    idx_a = np.flatnonzero(labels == lin_a)
    idx_b = np.flatnonzero(labels == lin_b)
    sa, sb = strata[idx_a], strata[idx_b]

    # 1. All 469 Optical + MALDI features (using tissue-robust-normalized instance medians across strata)
    bio_rows: List[Dict[str, Any]] = []
    for j, feat in enumerate(features):
        va = norm_med_mat[idx_a, j]
        vb = norm_med_mat[idx_b, j]
        res = _stratified_mwu(va, vb, sa, sb, min_n=min_instances)
        ft = ftypes.get(feat, "maldi")

        det_odds = det_p = np.nan
        if ft == "maldi":
            da = det_mat[idx_a, j]
            db = det_mat[idx_b, j]
            det_odds, det_p = _cmh(da, db, sa, sb, min_n=min_instances)

        pa = pooled_lookup.get((lin_a, feat), {})
        pb = pooled_lookup.get((lin_b, feat), {})
        bio_rows.append({
            "pair": pair_name,
            "lineage_a": lin_a,
            "lineage_b": lin_b,
            "feature": feat,
            "feature_type": ft,
            "n_instances_a": res["n_a"],
            "n_instances_b": res["n_b"],
            "pooled_pixel_median_a": pa.get("median", np.nan),
            "pooled_pixel_iqr_a": pa.get("iqr", np.nan),
            "pct_pos_pixels_a": pa.get("pct_pos", np.nan),
            "pooled_pixel_median_b": pb.get("median", np.nan),
            "pooled_pixel_iqr_b": pb.get("iqr", np.nan),
            "pct_pos_pixels_b": pb.get("pct_pos", np.nan),
            "tissue_wide_median": tissue_median_lookup.get(feat, np.nan),
            "tissue_wide_iqr": tissue_iqr_lookup.get(feat, np.nan),
            "pct_area_a_shared_with_b": overlap_info["pct_a_shared"],
            "pct_area_b_shared_with_a": overlap_info["pct_b_shared"],
            "jaccard_overlap": overlap_info["jaccard"],
            "cliffs_delta": res["cliffs_delta"],
            "effect_size_magnitude": res["effect_size_magnitude"],
            "z": res["z"],
            "p": res["p"],
            "det_odds": det_odds,
            "det_p": det_p,
        })

    bio_df = pd.DataFrame(bio_rows)
    bio_df["q_fdr_bh"] = _bh(bio_df["p"].to_numpy(), alpha=alpha)
    bio_df["q_fdr_by"] = _by(bio_df["p"].to_numpy(), alpha=alpha)
    bio_df["det_q_fdr_by"] = _by(bio_df["det_p"].to_numpy(), alpha=alpha)
    bio_df["significance"] = bio_df["q_fdr_by"].apply(p_to_stars)
    bio_df["is_biologically_significant"] = (
        (bio_df["q_fdr_by"] < alpha) & (bio_df["cliffs_delta"].abs() >= MIN_CLIFFS_DELTA)
    )
    bio_df["higher_in"] = np.where(
        bio_df["cliffs_delta"].isna(), "N/A",
        np.where(bio_df["cliffs_delta"] > 0, lin_a, lin_b),
    )

    # 2. Cell-mask counts & densities (cells / mm^2) across unit, Label, group
    dens_rows: List[Dict[str, Any]] = []
    tot_area_a = float(np.sum(areas_mm2[idx_a]))
    tot_area_b = float(np.sum(areas_mm2[idx_b]))
    for level_col, (type_names, cnt_mat, dens_mat, tissue_dens_map) in cell_density_mats.items():
        level_pvals: List[float] = []
        tmp_level: List[Dict[str, Any]] = []
        for t_j, t_name in enumerate(type_names):
            da = dens_mat[idx_a, t_j]
            db = dens_mat[idx_b, t_j]
            res_d = _stratified_mwu(da, db, sa, sb, min_n=min_instances)
            cnt_a = int(np.sum(cnt_mat[idx_a, t_j]))
            cnt_b = int(np.sum(cnt_mat[idx_b, t_j]))
            pdens_a = (cnt_a / tot_area_a) if tot_area_a > 0 else np.nan
            pdens_b = (cnt_b / tot_area_b) if tot_area_b > 0 else np.nan
            t_dens = tissue_dens_map.get(t_name, np.nan)
            level_pvals.append(res_d["p"])
            tmp_level.append({
                "pair": pair_name,
                "lineage_a": lin_a,
                "lineage_b": lin_b,
                "level": level_col,
                "cell_type": t_name,
                "n_cells_in_a": cnt_a,
                "n_cells_in_b": cnt_b,
                "area_a_mm2": tot_area_a,
                "area_b_mm2": tot_area_b,
                "pooled_density_a_per_mm2": pdens_a,
                "pooled_density_b_per_mm2": pdens_b,
                "instance_median_density_a": float(np.nanmedian(da)) if len(da) else np.nan,
                "instance_iqr_density_a": float(np.nanpercentile(da, 75) - np.nanpercentile(da, 25)) if len(da) else np.nan,
                "instance_median_density_b": float(np.nanmedian(db)) if len(db) else np.nan,
                "instance_iqr_density_b": float(np.nanpercentile(db, 75) - np.nanpercentile(db, 25)) if len(db) else np.nan,
                "tissue_wide_density_per_mm2": t_dens,
                "fold_a_vs_b": (pdens_a / pdens_b) if (np.isfinite(pdens_a) and np.isfinite(pdens_b) and pdens_b > 0) else np.nan,
                "cliffs_delta": res_d["cliffs_delta"],
                "effect_size_magnitude": res_d["effect_size_magnitude"],
                "p": res_d["p"],
            })
        q_bh_l = _bh(np.asarray(level_pvals, dtype=float), alpha=alpha)
        q_by_l = _by(np.asarray(level_pvals, dtype=float), alpha=alpha)
        for k_i, r_dict in enumerate(tmp_level):
            r_dict["q_fdr_bh"] = float(q_bh_l[k_i]) if np.isfinite(q_bh_l[k_i]) else np.nan
            r_dict["q_fdr_by"] = float(q_by_l[k_i]) if np.isfinite(q_by_l[k_i]) else np.nan
            r_dict["significance"] = p_to_stars(r_dict["q_fdr_by"])
            dens_rows.append(r_dict)

    dens_df = pd.DataFrame(dens_rows)

    bio_sig = bio_df[bio_df["is_biologically_significant"].fillna(False)]
    opt_sub = bio_df[bio_df["feature"].isin(OPTICAL_FEATURES)].set_index("feature")
    top_up_a = bio_sig[bio_sig["cliffs_delta"] > 0].sort_values("cliffs_delta", ascending=False).head(3)
    top_up_b = bio_sig[bio_sig["cliffs_delta"] < 0].sort_values("cliffs_delta", ascending=True).head(3)

    ov: Dict[str, Any] = {
        "pair": pair_name,
        "lineage_a": lin_a,
        "lineage_b": lin_b,
        "n_polygons_a": int(len(idx_a)),
        "n_polygons_b": int(len(idx_b)),
        "area_a_mm2": tot_area_a,
        "area_b_mm2": tot_area_b,
        "pct_area_a_shared": overlap_info["pct_a_shared"],
        "pct_area_b_shared": overlap_info["pct_b_shared"],
        "jaccard_overlap": overlap_info["jaccard"],
        "n_bio_sig_features": int(len(bio_sig)),
        "top_up_a": "; ".join(f"{r['feature']} ({r['cliffs_delta']:+.2f})" for _, r in top_up_a.iterrows()),
        "top_up_b": "; ".join(f"{r['feature']} ({r['cliffs_delta']:+.2f})" for _, r in top_up_b.iterrows()),
    }
    for ofeat in OPTICAL_FEATURES:
        ov[f"delta_{ofeat}"] = float(opt_sub.loc[ofeat, "cliffs_delta"]) if ofeat in opt_sub.index else np.nan
        ov[f"qby_{ofeat}"] = float(opt_sub.loc[ofeat, "q_fdr_by"]) if ofeat in opt_sub.index else np.nan
    return ov, bio_df, dens_df


# ---------------------------------------------------------------------------
# 4. Visualizations
# ---------------------------------------------------------------------------

def plot_optical_vs_tissue_and_pairwise(
    baseline_bio_df: pd.DataFrame,
    pairwise_bio_df: pd.DataFrame,
    out_png: Path,
    target: str,
):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.5, 7.5))

    # Left: Lineage Pooled Pixel Median / Tissue-Wide Median ratio for Optical features
    opt_b = baseline_bio_df[baseline_bio_df["feature"].isin(OPTICAL_FEATURES)].copy()
    if not opt_b.empty:
        piv_r = opt_b.pivot(index="lineage", columns="feature", values="ratio_median_to_tissue_median")
        piv_s = opt_b.pivot(index="lineage", columns="feature", values="significance_vs_tissue_median").fillna("")
        cols = [c for c in OPTICAL_FEATURES if c in piv_r.columns]
        piv_r = piv_r[cols]
        piv_s = piv_s[cols]
        im1 = ax1.imshow(piv_r.to_numpy(dtype=float), cmap="coolwarm", vmin=0.75, vmax=1.25, aspect="auto")
        ax1.set_xticks(np.arange(len(cols)))
        ax1.set_xticklabels(cols, rotation=30, ha="right", fontsize=9)
        ax1.set_yticks(np.arange(len(piv_r)))
        ax1.set_yticklabels(piv_r.index.tolist(), fontsize=9)
        for i in range(len(piv_r)):
            for j in range(len(cols)):
                v = piv_r.iloc[i, j]
                st = piv_s.iloc[i, j]
                if np.isfinite(v):
                    txt = f"{v:.2f}x" + (f" {st}" if st and st != "ns" else "")
                    ax1.text(j, i, txt, ha="center", va="center", fontsize=7.8, color="black")
        fig.colorbar(im1, ax=ax1, shrink=0.72, label="Lineage Pixel Median / Tissue-Wide Median")
        ax1.set_title(f"{target.title()} 50 µm Polygons vs. Tissue-Wide Median")

    # Right: Top pairwise optical contrasts (Cliff's delta)
    opt_p = pairwise_bio_df[pairwise_bio_df["feature"].isin(OPTICAL_FEATURES)].copy()
    if not opt_p.empty:
        piv_d = opt_p.pivot(index="pair", columns="feature", values="cliffs_delta")
        piv_s = opt_p.pivot(index="pair", columns="feature", values="significance").fillna("")
        cols = [c for c in OPTICAL_FEATURES if c in piv_d.columns]
        if len(piv_d) > 30:
            top_idx = piv_d[cols].abs().max(axis=1).sort_values(ascending=False).head(30).index
            piv_d, piv_s = piv_d.loc[top_idx, cols], piv_s.loc[top_idx, cols]
        else:
            piv_d, piv_s = piv_d[cols], piv_s[cols]
        im2 = ax2.imshow(piv_d.to_numpy(dtype=float), cmap="coolwarm", vmin=-0.6, vmax=0.6, aspect="auto")
        ax2.set_xticks(np.arange(len(cols)))
        ax2.set_xticklabels(cols, rotation=30, ha="right", fontsize=9)
        ax2.set_yticks(np.arange(len(piv_d)))
        ax2.set_yticklabels(piv_d.index.tolist(), fontsize=8)
        for i in range(len(piv_d)):
            for j in range(len(cols)):
                v, st = piv_d.iloc[i, j], piv_s.iloc[i, j]
                if np.isfinite(v):
                    txt = f"{v:+.2f}" + (f" {st}" if st and st != "ns" else "")
                    ax2.text(j, i, txt, ha="center", va="center", fontsize=6.8, color="black")
        fig.colorbar(im2, ax=ax2, shrink=0.72, label="Cliff's δ (+ = higher in A)")
        ax2.set_title("Pairwise Lineage Polygon Contrasts (Optical)")

    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


def _hex_to_rgb_uint8(hex_str: str) -> Tuple[int, int, int]:
    s = str(hex_str).strip().lstrip("#")
    if len(s) != 6:
        return (180, 180, 180)
    return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))


def export_downsampled_masks_and_figures(
    s_cells: pd.DataFrame,
    s_polys: pd.DataFrame,
    sample_id: str,
    sample_dir: Path,
    selected_lineages: List[str],
    out_dir: Path,
    target: str,
    distance_um: float,
    downsample_factor: int = 4,
    point_size_wsi_px: float = 25.0,
    cluster_config_json: Path = DEFAULT_CLUSTER_CONFIG_JSON,
) -> None:
    """Export co-registered downsampled multi-channel OME-TIFF masks, dilated-spot cluster maps, optical maps, and 300 dpi composite figures."""
    ds = max(1, int(downsample_factor))
    sf = 1.0 / float(ds)
    h = int(s_cells["Image_Height"].iloc[0])
    w = int(s_cells["Image_Width"].iloc[0])
    px_um = float(pd.to_numeric(s_cells["pixel_size_um"], errors="coerce").fillna(0.65).median())
    ds_px_um = px_um * float(ds)
    h_ds = max(4, int(np.ceil(h * sf)))
    w_ds = max(4, int(np.ceil(w * sf)))
    spot_radius_ds = max(1, int(round(0.5 * float(point_size_wsi_px) * sf)))

    sample_fig_dir = out_dir / "figure_exports" / sample_id
    os.makedirs(sample_fig_dir, exist_ok=True)
    print(f"[{sample_id}] Exporting {ds}x downsampled masks & overlays ({w_ds} x {h_ds} px, {ds_px_um:.2f} µm/px, spot size={point_size_wsi_px:g} -> r={spot_radius_ds} px) -> {sample_fig_dir}")

    # Load display names and apply the canonical cluster color palette
    unit_colors: Dict[str, str] = dict(DEFAULT_UNIT_COLORS)
    unit_display: Dict[str, str] = {}
    if cluster_config_json.is_file():
        with open(cluster_config_json, "r", encoding="utf-8") as f:
            ccfg = json.load(f)
        unit_display = ccfg.get("unit_display_names", {})

    # 1. Multi-channel Lineage Neighborhood Instance Mask Stack (uint16, 1 channel per lineage)
    n_lin = len(selected_lineages)
    niche_stack = np.zeros((n_lin, h_ds, w_ds), dtype=np.uint16)
    chan_records: List[Dict[str, Any]] = []
    for ch_i, lin in enumerate(selected_lineages):
        sub_p = s_polys[s_polys["Label"] == lin]
        for inst_k, vj in enumerate(sub_p["Vertices_JSON"].values, start=1):
            try:
                pts = np.round(np.asarray(json.loads(vj), dtype=np.float64) * sf).astype(np.int32)
                if pts.ndim == 2 and len(pts) >= 3:
                    cv2.fillPoly(niche_stack[ch_i], [pts.reshape((-1, 1, 2))], min(inst_k, 65535))
            except Exception:
                pass
        chan_records.append({
            "channel_index": ch_i,
            "lineage": lin,
            "n_polygon_instances": int(len(sub_p)),
            "n_positive_pixels_ds": int((niche_stack[ch_i] > 0).sum()),
        })

    niche_tif_path = sample_fig_dir / f"{sample_id}_{target}_neighborhood_masks_ds{ds}.ome.tif"
    tifffile.imwrite(
        str(niche_tif_path),
        niche_stack,
        photometric="minisblack",
        compression="zlib",
        ome=True,
        metadata={
            "axes": "CYX",
            "Channel": {"Name": list(selected_lineages)},
            "PhysicalSizeX": ds_px_um,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeY": ds_px_um,
            "PhysicalSizeYUnit": "µm",
        },
    )
    pd.DataFrame(chan_records).to_csv(
        sample_fig_dir / f"{sample_id}_{target}_neighborhood_mask_channels_ds{ds}.csv", index=False
    )

    # 2. Downsampled CODEX Cell-Cluster Map (1..26) rendered as dilated centroid spots (Napari point size = 25) + RGB renderings
    cluster_id_canvas = np.zeros((h_ds, w_ds), dtype=np.uint8)
    lbls = s_cells["Label"].fillna("").astype(str).to_numpy()
    xs = pd.to_numeric(s_cells["Centroid_X"], errors="coerce").to_numpy(dtype=np.float64)
    ys = pd.to_numeric(s_cells["Centroid_Y"], errors="coerce").to_numpy(dtype=np.float64)
    c_to_num = {f"Cluster{i}": i for i in range(1, 27)}

    # Draw epithelial/tubular clusters (1-17) first, then stromal (26), vascular (18-21), and immune (22-25) on top
    draw_order = list(range(1, 18)) + [26, 18, 19, 20, 21, 22, 23, 24, 25]
    cids_arr = np.array([c_to_num.get(l, 0) for l in lbls], dtype=np.int32)
    valid_pts = (cids_arr > 0) & np.isfinite(xs) & np.isfinite(ys)
    cx_arr = np.clip(np.round(xs * sf).astype(np.int32), 0, w_ds - 1)
    cy_arr = np.clip(np.round(ys * sf).astype(np.int32), 0, h_ds - 1)

    for cid_num in draw_order:
        sel_idx = np.flatnonzero(valid_pts & (cids_arr == cid_num))
        for idx_c in sel_idx:
            cv2.circle(cluster_id_canvas, (int(cx_arr[idx_c]), int(cy_arr[idx_c])), spot_radius_ds, cid_num, thickness=-1)

    tifffile.imwrite(
        str(sample_fig_dir / f"{sample_id}_cell_clusters_ds{ds}.tif"),
        cluster_id_canvas,
        photometric="minisblack",
        compression="zlib",
    )

    lut_all = np.zeros((27, 3), dtype=np.uint8)
    lut_focus = np.zeros((27, 3), dtype=np.uint8)
    for i in range(1, 27):
        cname = f"Cluster{i}"
        rgb = _hex_to_rgb_uint8(unit_colors.get(cname, "#b0b0b0"))
        lut_all[i] = rgb
        if i >= 18:
            lut_focus[i] = rgb
        else:
            lut_focus[i] = (48, 52, 60)

    rgb_all = lut_all[cluster_id_canvas]
    rgb_focus = lut_focus[cluster_id_canvas]
    cv2.imwrite(
        str(sample_fig_dir / f"{sample_id}_cell_clusters_all_rgb_ds{ds}.png"),
        cv2.cvtColor(rgb_all, cv2.COLOR_RGB2BGR),
    )
    cv2.imwrite(
        str(sample_fig_dir / f"{sample_id}_vascular_immune_stromal_clusters_rgb_ds{ds}.png"),
        cv2.cvtColor(rgb_focus, cv2.COLOR_RGB2BGR),
    )

    # 3. Co-registered Downsampled Optical + Collagen Stack (float32 OME-TIFF)
    opt_specs = [
        ("Collagen_Thickness", "*-Collagen_Thickness-collagen*tif*"),
        ("Collagen_Coherence", "*-Collagen_Coherence-collagen*tif*"),
        ("Lipid_Unsaturation", "*-Lipid_Unsaturation-ratio*tif*"),
        ("Lipid_to_Protein", "*-Lipid_to_Protein-ratio*tif*"),
        ("Redox", "*-Redox-ratio*tif*"),
    ]
    opt_stack = np.full((len(opt_specs), h_ds, w_ds), np.nan, dtype=np.float32)
    opt_names: List[str] = []
    for k_o, (oname, pat) in enumerate(opt_specs):
        opt_names.append(oname)
        if oname == "Redox" and "S24" in sample_id:
            continue
        matches = sorted((sample_dir / "values").glob(pat))
        if not matches:
            continue
        with tifffile.TiffFile(matches[0]) as tf:
            arr_full = tf.pages[0].asarray().astype(np.float32, copy=False)
        arr_clean = np.where(np.isfinite(arr_full) & (arr_full > 0), arr_full, 0.0)
        opt_stack[k_o] = cv2.resize(arr_clean, (w_ds, h_ds), interpolation=cv2.INTER_AREA)

    tifffile.imwrite(
        str(sample_fig_dir / f"{sample_id}_collagen_optical_ds{ds}.ome.tif"),
        opt_stack,
        photometric="minisblack",
        compression="zlib",
        ome=True,
        metadata={
            "axes": "CYX",
            "Channel": {"Name": opt_names},
            "PhysicalSizeX": ds_px_um,
            "PhysicalSizeXUnit": "µm",
            "PhysicalSizeY": ds_px_um,
            "PhysicalSizeYUnit": "µm",
        },
    )

    # 4. Publication-Ready 300 dpi Whole-Section & Zoomed Perivascular/Myofibroblast Composite Overlays
    highlight_lins = [l for l in ("pvFIB", "pvMYOF", "C-MYOF", "dFIB") if l in selected_lineages]
    if not highlight_lins:
        highlight_lins = selected_lineages[:4]
    lin_palette = {
        "pvFIB": "#00ffd0",
        "pvMYOF": "#ffe600",
        "C-MYOF": "#ff3b5c",
        "dFIB": "#4da6ff",
    }
    fallback_cols = ["#00ffd0", "#ffe600", "#ff3b5c", "#4da6ff"]

    col_thick = opt_stack[0]
    pos_ct = col_thick[col_thick > 0]
    ct_vmax = float(np.percentile(pos_ct, 98)) if len(pos_ct) else 1.0
    lip_unsat = opt_stack[2]
    pos_lu = lip_unsat[lip_unsat > 0]
    lu_vmin = float(np.percentile(pos_lu, 5)) if len(pos_lu) else 0.0
    lu_vmax = float(np.percentile(pos_lu, 98)) if len(pos_lu) else 1.0

    # Whole-section 2-panel composite (Collagen_Thickness + Vascular/Immune/Stromal Clusters)
    fig, (ax_top, ax_bot) = plt.subplots(2, 1, figsize=(15, 8.8))
    im_ct = ax_top.imshow(col_thick, cmap="magma", vmin=0.0, vmax=max(ct_vmax, 1e-3))
    fig.colorbar(im_ct, ax=ax_top, fraction=0.015, pad=0.01, label="Collagen Thickness (physical)")
    ax_bot.imshow(rgb_focus)

    for k_h, hlin in enumerate(highlight_lins):
        ch_idx = selected_lineages.index(hlin)
        bmask = (niche_stack[ch_idx] > 0).astype(np.uint8)
        cnts, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        col_hex = lin_palette.get(hlin, fallback_cols[k_h % len(fallback_cols)])
        for ax_curr in (ax_top, ax_bot):
            for c_poly in cnts:
                if len(c_poly) >= 3:
                    pts_c = c_poly.reshape(-1, 2)
                    ax_curr.plot(
                        np.append(pts_c[:, 0], pts_c[0, 0]),
                        np.append(pts_c[:, 1], pts_c[0, 1]),
                        color=col_hex,
                        linewidth=0.85,
                        alpha=0.9,
                    )
        ax_top.plot([], [], color=col_hex, linewidth=2.2, label=f"{hlin} ({distance_um:.0f} µm)")
        ax_bot.plot([], [], color=col_hex, linewidth=2.2, label=f"{hlin} ({distance_um:.0f} µm)")

    # 1 mm physical scale bar on whole section
    bar_1mm_px = 1000.0 / max(ds_px_um, 1e-6)
    bx0, by0 = w_ds * 0.03, h_ds * 0.92
    for ax_curr in (ax_top, ax_bot):
        ax_curr.plot([bx0, bx0 + bar_1mm_px], [by0, by0], color="white", linewidth=3.0)
        ax_curr.text(bx0 + bar_1mm_px / 2.0, by0 - h_ds * 0.025, "1 mm", color="white", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
        ax_curr.set_xticks([])
        ax_curr.set_yticks([])

    for cid_leg in range(18, 27):
        cname = f"Cluster{cid_leg}"
        ax_bot.scatter([], [], c=unit_colors.get(cname, "#ffffff"), s=32, label=f"{cname}: {unit_display.get(cname, cname)}")

    ax_top.set_title(f"{sample_id} — Collagen Thickness + {distance_um:.0f} µm Stromal Lineage Polygons ({ds}× downsampled)")
    ax_top.legend(loc="upper right", fontsize=8, framealpha=0.88)
    ax_bot.set_title(f"{sample_id} — Vascular (Cluster18–21), Immune (Cluster22–25) & Interstitial (Cluster26) Cell Masks + Neighborhood Contours")
    ax_bot.legend(loc="upper right", fontsize=6.8, ncol=2, framealpha=0.88)
    fig.tight_layout()
    fig.savefig(sample_fig_dir / f"{sample_id}_whole_section_collagen_clusters_neighborhoods_ds{ds}.png", dpi=300)
    plt.close(fig)

    # Zoomed ROI comparison: Top Perivascular (pvFIB/pvMYOF) ROI vs Top Myofibroblast (C-MYOF) ROI (~1.3 mm window)
    half_win = max(60, int(round(650.0 / max(ds_px_um, 1e-6))))
    roi_targets: List[Tuple[str, float, float]] = []
    for cand_title, cand_lins in [("Perivascular Niche (pvFIB / pvMYOF)", ["pvFIB", "pvMYOF"]), ("Myofibroblast Niche (C-MYOF)", ["C-MYOF"])]:
        sub_cand = s_polys[s_polys["Label"].isin(cand_lins)].copy()
        if sub_cand.empty:
            continue
        sort_cols = [c for c in ("N_Immune_Inside", "Cluster23", "N_Anchors") if c in sub_cand.columns]
        best_row = sub_cand.sort_values(sort_cols, ascending=False).iloc[0] if sort_cols else sub_cand.iloc[0]
        roi_targets.append((
            f"{cand_title} — {best_row['Lineage_Instance_ID']} ({best_row['Region']})",
            float(best_row["Centroid_X"]) * sf,
            float(best_row["Centroid_Y"]) * sf,
        ))

    if roi_targets:
        fig_z, axes_z = plt.subplots(len(roi_targets), 3, figsize=(15.5, 5.2 * len(roi_targets)), squeeze=False)
        bar_200_px = 200.0 / max(ds_px_um, 1e-6)
        for r_idx, (r_title, cx_ds, cy_ds) in enumerate(roi_targets):
            x0 = int(np.clip(round(cx_ds) - half_win, 0, max(0, w_ds - 2 * half_win)))
            y0 = int(np.clip(round(cy_ds) - half_win, 0, max(0, h_ds - 2 * half_win)))
            x1 = min(w_ds, x0 + 2 * half_win)
            y1 = min(h_ds, y0 + 2 * half_win)

            ax_c, ax_l, ax_m = axes_z[r_idx]
            ax_c.imshow(col_thick[y0:y1, x0:x1], cmap="magma", vmin=0.0, vmax=max(ct_vmax, 1e-3))
            ax_c.set_title(f"{r_title}\nCollagen Thickness", fontsize=9)

            ax_l.imshow(lip_unsat[y0:y1, x0:x1], cmap="viridis", vmin=lu_vmin, vmax=max(lu_vmax, lu_vmin + 1e-3))
            ax_l.set_title("Lipid Unsaturation", fontsize=9)

            ax_m.imshow(rgb_focus[y0:y1, x0:x1])
            ax_m.set_title("Vascular (C18–21) + Immune (C22–25) + Stromal (C26)", fontsize=9)

            for k_h, hlin in enumerate(highlight_lins):
                ch_idx = selected_lineages.index(hlin)
                sub_mask = (niche_stack[ch_idx, y0:y1, x0:x1] > 0).astype(np.uint8)
                cnts_z, _ = cv2.findContours(sub_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                col_hex = lin_palette.get(hlin, fallback_cols[k_h % len(fallback_cols)])
                for ax_curr in (ax_c, ax_l, ax_m):
                    for cp in cnts_z:
                        if len(cp) >= 3:
                            pts_c = cp.reshape(-1, 2)
                            ax_curr.plot(
                                np.append(pts_c[:, 0], pts_c[0, 0]),
                                np.append(pts_c[:, 1], pts_c[0, 1]),
                                color=col_hex,
                                linewidth=1.35,
                                alpha=0.95,
                            )
                if r_idx == 0:
                    ax_c.plot([], [], color=col_hex, linewidth=2.4, label=hlin)

            ch_crop, cw_crop = (y1 - y0), (x1 - x0)
            for ax_curr in (ax_c, ax_l, ax_m):
                sx0, sy0 = cw_crop * 0.06, ch_crop * 0.92
                ax_curr.plot([sx0, sx0 + bar_200_px], [sy0, sy0], color="white", linewidth=2.8)
                ax_curr.text(sx0 + bar_200_px / 2.0, sy0 - ch_crop * 0.03, "200 µm", color="white", ha="center", va="bottom", fontsize=8, fontweight="bold")
                ax_curr.set_xticks([])
                ax_curr.set_yticks([])

        axes_z[0, 0].legend(loc="upper right", fontsize=8, framealpha=0.88)
        fig_z.tight_layout()
        fig_z.savefig(sample_fig_dir / f"{sample_id}_zoom_perivascular_vs_myofibroblast_ROIs_ds{ds}.png", dpi=300)
        plt.close(fig_z)


def plot_polygons_preview(cells_df: pd.DataFrame, all_polys: pd.DataFrame, selected: List[str], out_png: Path, target: str, dist_um: float):
    preview = selected[:5]
    pal = ["#4c78a8", "#e45756", "#f58518", "#54a24b", "#b279a2"]
    samples = sorted(cells_df["Sample_ID"].unique().tolist())
    fig, axes = plt.subplots(len(samples), 1, figsize=(13, 4.8 * len(samples)))
    if len(samples) == 1:
        axes = [axes]
    for ax, sid in zip(axes, samples):
        sub_c = cells_df[cells_df["Sample_ID"] == sid]
        step = max(1, len(sub_c) // 25000)
        ax.scatter(sub_c["Centroid_X"].iloc[::step], sub_c["Centroid_Y"].iloc[::step], s=0.3, c="#d0d4dc", alpha=0.5, rasterized=True)
        for lin, col in zip(preview, pal):
            sub_p = all_polys[(all_polys["Sample_ID"] == sid) & (all_polys["Label"] == lin)]
            patches = [MplPolygon(np.asarray(json.loads(vj)), closed=True) for vj in sub_p["Vertices_JSON"]]
            if patches:
                pc = PatchCollection(patches, facecolor=col, edgecolor=col, alpha=0.33, linewidth=0.7)
                ax.add_collection(pc)
            ax.plot([], [], color=col, linewidth=5, alpha=0.65, label=f"{lin} ({len(sub_p)} inst)")
        ax.invert_yaxis()
        ax.set_aspect("equal")
        ax.set_title(f"{sid} — Merged {dist_um:.0f} µm Cell-Mask Dilated {target.title()} Polygons (Top 5 Lineages)")
        ax.legend(loc="upper right", fontsize=8.5, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. CLI & Main Driver
# ---------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser(
        description="Unified polygon-based MALDI + optical (Median + IQR vs Tissue Mean) & cell-density lineage pipeline."
    )
    p.add_argument("--target", type=str, default="vascular", choices=sorted(TARGET_GROUP_MAP),
                   help="Target compartment to analyze (default: interstitial)")
    p.add_argument("--lineages", nargs="+", default=None,
                   help="Optional explicit list of lineage names (overrides --min-matched-pct)")
    p.add_argument("--min-matched-pct", type=float, default=1.0,
                   help="Minimum %% of total matched cells in target compartment (default: 1.0)")
    p.add_argument("--top5-min-pct", type=float, default=10.0,
                   help="Minimum top-5 lineage %% for a cell to qualify as an anchor when --assignment-mode=top5 (default: 10.0)")
    p.add_argument("--assignment-mode", type=str, default="top1", choices=["top1", "top5"],
                   help="Anchor lineage assignment mode: 'top1' (mutually exclusive lineage_top1) or 'top5' (default: top1)")
    p.add_argument("--distance-um", "--near-um", dest="distance_um", type=float, default=50.0,
                   help="Dilation distance around anchor cell masks in µm (default: 50)")
    p.add_argument("--downsample-factor", type=int, default=4,
                   help="Downsampling factor for exported OME-TIFF masks & composite figures (default: 4)")
    p.add_argument("--point-size", type=float, default=25.0,
                   help="Cell spot diameter in WSI pixels for cluster figures, matching Napari point size (default: 25)")
    p.add_argument("--figures-only", action="store_true",
                   help="Regenerate downsampled masks & cluster figures from existing quantified polygons without re-running quantification")
    p.add_argument("--skip-figure-exports", action="store_true",
                   help="Skip exporting downsampled OME-TIFF masks and composite ROI figures")
    p.add_argument("--n-jobs", type=int, default=6, help="Number of joblib loky worker processes (default: 6)")
    p.add_argument("--cells-parquet", type=Path, default=DEFAULT_CELLS_PARQUET)
    p.add_argument("--spots-parquet", type=Path, default=DEFAULT_SPOTS_PARQUET)
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--lineage-map-json", type=Path, default=DEFAULT_LINEAGE_MAP_JSON)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--dry-run", action="store_true",
                   help="Print selected lineages and pair count, then exit without running")
    return p.parse_args()


def quantify_polygons_median_iqr_and_tissue_baseline(
    quantifier: GeometryQuantifier,
    df: pd.DataFrame,
    configs: List[Dict[str, Any]],
    group_col: str = "Label",
    mask_s24_redox: bool = True,
) -> Dict[str, Any]:
    """Quantify per-polygon pixel Median + IQR, pooled per-lineage Median + IQR, and single Tissue-Wide Mean.

    Unlike full-canvas ``quantify_aligned_image`` (which overwrites overlapping
    ROIs on a single 2D label canvas), this method rasterizes each polygon
    within its own local bounding box on aligned images and via
    ``_get_or_build_unaligned_index`` on unaligned MALDI stacks, so overlapping
    polygons across different lineages remain 100% independent and intact.

    All intensity statistics ignore zeros and NaNs (``(val > 0) & np.isfinite(val)``).
    """
    sample_key = quantifier._resolve_sample_key(df)
    n_rois = len(df)
    roi_res = resolve_roi_resolution(df, default_resolution=quantifier.default_resolution)
    groups = df[group_col].astype(str).to_numpy() if group_col in df.columns else np.full(n_rois, "ALL", dtype=object)
    uniq_groups = list(dict.fromkeys(groups))

    parsed_polys: List[Optional[np.ndarray]] = []
    for v_entry in df["Vertices_JSON"].values:
        try:
            pts_list = json.loads(v_entry) if isinstance(v_entry, str) else v_entry
            pts = np.asarray(pts_list, dtype=np.float64)
            parsed_polys.append(pts if (pts.ndim == 2 and len(pts) >= 3) else None)
        except Exception:
            parsed_polys.append(None)

    med_cols: Dict[str, np.ndarray] = {}
    iqr_cols: Dict[str, np.ndarray] = {}
    mean_cols: Dict[str, np.ndarray] = {}
    pct_cols: Dict[str, np.ndarray] = {}
    feature_types: Dict[str, str] = {}
    lineage_rows: List[Dict[str, Any]] = []
    tissue_rows: List[Dict[str, Any]] = []

    aligned_bbox_cache: Dict[Tuple[int, int, int], Tuple[List[Optional[Tuple[int, int, int, int, np.ndarray]]], Dict[str, np.ndarray]]] = {}

    for cfg in configs:
        img_type = str(cfg.get("type", "")).lower()
        img_path = cfg.get("image_path")
        if not img_path or not os.path.exists(img_path):
            print(f"  [Skip] Missing image for '{cfg.get('name')}': {img_path}")
            continue
        annots = cfg.get("annotations")
        prefix = cfg.get("prefix", "")
        dil_px = compute_dilation_pixels(cfg.get("dilation_um", 0), resolution=roi_res, fallback_px=cfg.get("dilation_px", 0))

        with tifffile.TiffFile(img_path) as tif:
            num_channels = len(tif.pages)
            p0 = tif.pages[0].asarray()
            target_h, target_w = p0.shape[-2], p0.shape[-1]
            channel_names = load_channel_annotations(annots, num_channels)

            if img_type == "aligned":
                ftype = "optical"
                bkey = (int(target_h), int(target_w), int(dil_px))
                if bkey not in aligned_bbox_cache:
                    roi_crops: List[Optional[Tuple[int, int, int, int, np.ndarray]]] = []
                    grp_union_masks: Dict[str, np.ndarray] = {
                        g: np.zeros((target_h, target_w), dtype=np.uint8) for g in uniq_groups
                    }
                    for r_i, pts in enumerate(parsed_polys):
                        if pts is None:
                            roi_crops.append(None)
                            continue
                        pts_use = quantifier._dilate_polygon_vertices(pts, dil_px) if dil_px > 0 else pts
                        pts_r = np.round(pts_use).astype(np.int32)
                        x0 = max(0, int(pts_r[:, 0].min()))
                        x1 = min(target_w - 1, int(pts_r[:, 0].max()))
                        y0 = max(0, int(pts_r[:, 1].min()))
                        y1 = min(target_h - 1, int(pts_r[:, 1].max()))
                        if x1 < x0 or y1 < y0:
                            roi_crops.append(None)
                            continue
                        lmask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
                        cv2.fillPoly(lmask, [(pts_r - [x0, y0]).reshape((-1, 1, 2))], 1)
                        bmask = lmask.astype(bool)
                        roi_crops.append((y0, y1 + 1, x0, x1 + 1, bmask))
                        g_canvas = grp_union_masks[groups[r_i]]
                        g_canvas[y0:y1 + 1, x0:x1 + 1] |= lmask
                    aligned_bbox_cache[bkey] = (roi_crops, grp_union_masks)
                else:
                    roi_crops, grp_union_masks = aligned_bbox_cache[bkey]

                for c in range(num_channels):
                    c_name = f"{prefix}{channel_names.get(c, f'Channel_{c}')}"
                    feature_types[c_name] = ftype
                    med_arr = np.full(n_rois, np.nan, dtype=np.float32)
                    iqr_arr = np.full(n_rois, np.nan, dtype=np.float32)
                    mean_arr = np.full(n_rois, np.nan, dtype=np.float32)
                    pct_arr = np.full(n_rois, np.nan, dtype=np.float32)

                    if mask_s24_redox and c_name == "Redox" and "S24" in sample_key:
                        med_cols[c_name], iqr_cols[c_name], mean_cols[c_name], pct_cols[c_name] = med_arr, iqr_arr, mean_arr, pct_arr
                        tissue_rows.append({
                            "Sample_ID": sample_key, "feature": c_name, "feature_type": ftype,
                            "tissue_wide_mean": np.nan, "tissue_wide_median": np.nan,
                            "tissue_wide_q25": np.nan, "tissue_wide_q75": np.nan,
                            "tissue_wide_iqr": np.nan, "tissue_n_pos_pixels": 0,
                        })
                        for g in uniq_groups:
                            lineage_rows.append({
                                "Sample_ID": sample_key, group_col: g, "feature": c_name, "feature_type": ftype,
                                "pooled_pixel_median": np.nan, "pooled_pixel_q25": np.nan,
                                "pooled_pixel_q75": np.nan, "pooled_pixel_iqr": np.nan,
                                "pooled_pixel_mean": np.nan, "n_pos_pixels": 0, "n_total_pixels": 0, "pct_pos_pixels": np.nan,
                            })
                        continue

                    img_2d = p0 if c == 0 else tif.pages[c].asarray()
                    pos_all = img_2d[(img_2d > 0) & np.isfinite(img_2d)]
                    if len(pos_all) > 0:
                        tq25, tmed, tq75 = np.percentile(pos_all, [25.0, 50.0, 75.0])
                        tmean = float(np.mean(pos_all, dtype=np.float64))
                    else:
                        tq25 = tmed = tq75 = tmean = np.nan
                    tissue_rows.append({
                        "Sample_ID": sample_key, "feature": c_name, "feature_type": ftype,
                        "tissue_wide_mean": float(tmean), "tissue_wide_median": float(tmed),
                        "tissue_wide_q25": float(tq25), "tissue_wide_q75": float(tq75),
                        "tissue_wide_iqr": float(tq75 - tq25) if np.isfinite(tq25) else np.nan,
                        "tissue_n_pos_pixels": int(len(pos_all)),
                    })

                    for r_i, crop_spec in enumerate(roi_crops):
                        if crop_spec is None:
                            continue
                        y0, y1, x0, x1, bmask = crop_spec
                        n_tot_px = int(bmask.sum())
                        if n_tot_px == 0:
                            continue
                        sub_v = img_2d[y0:y1, x0:x1][bmask]
                        pv = sub_v[(sub_v > 0) & np.isfinite(sub_v)]
                        pct_arr[r_i] = 100.0 * len(pv) / n_tot_px
                        if len(pv) > 0:
                            q25, q50, q75 = np.percentile(pv, [25.0, 50.0, 75.0])
                            med_arr[r_i] = float(q50)
                            iqr_arr[r_i] = float(q75 - q25)
                            mean_arr[r_i] = float(np.mean(pv, dtype=np.float64))

                    for g in uniq_groups:
                        g_bmask = grp_union_masks[g] > 0
                        n_gtot = int(g_bmask.sum())
                        gv = img_2d[g_bmask] if n_gtot > 0 else np.empty(0, dtype=np.float32)
                        gpv = gv[(gv > 0) & np.isfinite(gv)]
                        if len(gpv) > 0:
                            gq25, gq50, gq75 = np.percentile(gpv, [25.0, 50.0, 75.0])
                            gmean = float(np.mean(gpv, dtype=np.float64))
                        else:
                            gq25 = gq50 = gq75 = gmean = np.nan
                        lineage_rows.append({
                            "Sample_ID": sample_key, group_col: g, "feature": c_name, "feature_type": ftype,
                            "pooled_pixel_median": float(gq50), "pooled_pixel_q25": float(gq25),
                            "pooled_pixel_q75": float(gq75), "pooled_pixel_iqr": float(gq75 - gq25) if np.isfinite(gq25) else np.nan,
                            "pooled_pixel_mean": float(gmean), "n_pos_pixels": int(len(gpv)),
                            "n_total_pixels": n_gtot,
                            "pct_pos_pixels": (100.0 * len(gpv) / n_gtot) if n_gtot > 0 else np.nan,
                        })

                    med_cols[c_name], iqr_cols[c_name], mean_cols[c_name], pct_cols[c_name] = med_arr, iqr_arr, mean_arr, pct_arr

            elif img_type == "unaligned":
                ftype = "maldi"
                use_inv = cfg.get("use_inverse", cfg.get("reverse_transform", True))
                flat_roi_ids, flat_pixel_indices = quantifier._get_or_build_unaligned_index(
                    df=df,
                    transform_json=cfg.get("transform_json"),
                    use_inverse=use_inv,
                    target_h=target_h,
                    target_w=target_w,
                    dilation_px=dil_px,
                )
                order = np.argsort(flat_roi_ids, kind="mergesort")
                s_rois = flat_roi_ids[order]
                s_pxs = flat_pixel_indices[order]
                u_rois, split_pos = np.unique(s_rois, return_index=True)
                roi_to_px: Dict[int, np.ndarray] = {}
                for k_i, rid in enumerate(u_rois):
                    st = split_pos[k_i]
                    en = split_pos[k_i + 1] if (k_i + 1 < len(split_pos)) else len(s_pxs)
                    roi_to_px[int(rid)] = s_pxs[st:en]

                grp_to_uniq_px: Dict[str, np.ndarray] = {}
                for g in uniq_groups:
                    g_rids = np.flatnonzero(groups == g)
                    chunks = [roi_to_px[int(r)] for r in g_rids if int(r) in roi_to_px]
                    grp_to_uniq_px[g] = np.unique(np.concatenate(chunks)) if chunks else np.empty(0, dtype=np.int32)

                for c in range(num_channels):
                    c_name = f"{prefix}{channel_names.get(c, f'Channel_{c}')}"
                    feature_types[c_name] = ftype
                    ch_flat = (p0 if c == 0 else tif.pages[c].asarray()).ravel()

                    pos_all = ch_flat[(ch_flat > 0) & np.isfinite(ch_flat)]
                    if len(pos_all) > 0:
                        tq25, tmed, tq75 = np.percentile(pos_all, [25.0, 50.0, 75.0])
                        tmean = float(np.mean(pos_all, dtype=np.float64))
                    else:
                        tq25 = tmed = tq75 = tmean = np.nan
                    tissue_rows.append({
                        "Sample_ID": sample_key, "feature": c_name, "feature_type": ftype,
                        "tissue_wide_mean": float(tmean), "tissue_wide_median": float(tmed),
                        "tissue_wide_q25": float(tq25), "tissue_wide_q75": float(tq75),
                        "tissue_wide_iqr": float(tq75 - tq25) if np.isfinite(tq25) else np.nan,
                        "tissue_n_pos_pixels": int(len(pos_all)),
                    })

                    med_arr = np.full(n_rois, np.nan, dtype=np.float32)
                    iqr_arr = np.full(n_rois, np.nan, dtype=np.float32)
                    mean_arr = np.full(n_rois, np.nan, dtype=np.float32)
                    pct_arr = np.full(n_rois, np.nan, dtype=np.float32)

                    for rid, px_idx in roi_to_px.items():
                        sv = ch_flat[px_idx]
                        pv = sv[(sv > 0) & np.isfinite(sv)]
                        pct_arr[rid] = 100.0 * len(pv) / len(px_idx)
                        if len(pv) > 0:
                            q25, q50, q75 = np.percentile(pv, [25.0, 50.0, 75.0])
                            med_arr[rid] = float(q50)
                            iqr_arr[rid] = float(q75 - q25)
                            mean_arr[rid] = float(np.mean(pv, dtype=np.float64))

                    for g in uniq_groups:
                        upx = grp_to_uniq_px[g]
                        n_gtot = int(len(upx))
                        gv = ch_flat[upx] if n_gtot > 0 else np.empty(0, dtype=np.float32)
                        gpv = gv[(gv > 0) & np.isfinite(gv)]
                        if len(gpv) > 0:
                            gq25, gq50, gq75 = np.percentile(gpv, [25.0, 50.0, 75.0])
                            gmean = float(np.mean(gpv, dtype=np.float64))
                        else:
                            gq25 = gq50 = gq75 = gmean = np.nan
                        lineage_rows.append({
                            "Sample_ID": sample_key, group_col: g, "feature": c_name, "feature_type": ftype,
                            "pooled_pixel_median": float(gq50), "pooled_pixel_q25": float(gq25),
                            "pooled_pixel_q75": float(gq75), "pooled_pixel_iqr": float(gq75 - gq25) if np.isfinite(gq25) else np.nan,
                            "pooled_pixel_mean": float(gmean), "n_pos_pixels": int(len(gpv)),
                            "n_total_pixels": n_gtot,
                            "pct_pos_pixels": (100.0 * len(gpv) / n_gtot) if n_gtot > 0 else np.nan,
                        })

                    med_cols[c_name], iqr_cols[c_name], mean_cols[c_name], pct_cols[c_name] = med_arr, iqr_arr, mean_arr, pct_arr

    df_out = df.copy()
    overlap = [c for c in med_cols if c in df_out.columns]
    if overlap:
        df_out = df_out.drop(columns=overlap)
    df_medians = pd.concat([df_out, pd.DataFrame(med_cols, index=df.index)], axis=1)
    return {
        "df_medians": df_medians,
        "df_iqrs": pd.DataFrame(iqr_cols, index=df.index),
        "df_means": pd.DataFrame(mean_cols, index=df.index),
        "df_pct_pos": pd.DataFrame(pct_cols, index=df.index),
        "lineage_pixel_stats": pd.DataFrame(lineage_rows),
        "tissue_baseline": pd.DataFrame(tissue_rows),
        "feature_types": feature_types,
    }


def main():
    args = parse_args()
    t_start = time.perf_counter()
    target = args.target.strip().lower()
    out_dir = args.output_dir or (DEFAULT_OUTPUT_ROOT / f"{target}_lineage_neighborhood_output")

    group_name, channels = get_target_channels(target, args.lineage_map_json)
    spots_df = pd.read_parquet(args.spots_parquet)

    req_cols = [
        "Sample_ID", "Centroid_X", "Centroid_Y", "Image_Width", "Image_Height",
        "pixel_size_um", "group", "unit", "Label", "Region_clean",
        "lineage_top1", "lineage_top1_pct", "lineage_top2_5_summary", "Vertices_JSON",
    ]
    if args.dry_run:
        cells_df = pd.read_parquet(args.cells_parquet, columns=["Sample_ID", "group", "lineage_top1", "lineage_top1_pct", "lineage_top2_5_summary"])
    else:
        avail_cols = pd.read_parquet(args.cells_parquet, columns=["Sample_ID"]).columns
        cells_df = pd.read_parquet(args.cells_parquet, columns=[c for c in req_cols])

    top1_only = (args.assignment_mode == "top1")
    top5_scores = build_top5_score_matrix(cells_df, channels, top1_only=top1_only)
    sel_summary, selected = select_target_lineages(
        cells_df, spots_df, group_name, channels, top5_scores,
        min_matched_pct=args.min_matched_pct,
        top5_min_pct=args.top5_min_pct,
        explicit_lineages=args.lineages,
    )
    pairs = list(combinations(selected, 2))

    print("=" * 80)
    print(f"  Polygon MALDI + Optical + Cell-Density Lineage Pipeline | target={target} ({group_name})")
    print(f"  Mode: {args.assignment_mode} | Cutoff: >= {args.min_matched_pct}% matched | dilation={args.distance_um:.0f} µm | n_jobs={args.n_jobs}")
    print("=" * 80)
    print(sel_summary.to_string(index=False))
    print(f"\nSelected {len(selected)} lineages -> {len(pairs)} pairwise contrasts: {selected}")
    if args.dry_run:
        return

    os.makedirs(out_dir, exist_ok=True)

    if args.figures_only:
        dist_tag = f"{int(args.distance_um)}um"
        poly_pq = out_dir / f"{target}_dilated_polygons_{dist_tag}_quantified.parquet"
        if not poly_pq.is_file():
            poly_pq = out_dir / f"{target}_dilated_polygons_{dist_tag}_quantified_densities.parquet"
        if not poly_pq.is_file():
            raise FileNotFoundError(f"Cannot find quantified polygon parquet in {out_dir} for --figures-only")
        all_polys = pd.read_parquet(poly_pq)
        for sid in sorted(cells_df["Sample_ID"].unique().tolist()):
            s_cells = cells_df[cells_df["Sample_ID"] == sid]
            s_polys = all_polys[all_polys["Sample_ID"] == sid]
            s_dir = args.dataset_root / sid
            export_downsampled_masks_and_figures(
                s_cells=s_cells,
                s_polys=s_polys,
                sample_id=sid,
                sample_dir=s_dir,
                selected_lineages=selected,
                out_dir=out_dir,
                target=target,
                distance_um=args.distance_um,
                downsample_factor=args.downsample_factor,
                point_size_wsi_px=args.point_size,
            )
        print(f"Figures regenerated in {time.perf_counter() - t_start:.1f}s -> {out_dir / 'figure_exports'}")
        return

    by_lin_dir = out_dir / "dilated_niche_polygons_by_lineage"
    os.makedirs(by_lin_dir, exist_ok=True)
    sel_summary.to_csv(out_dir / f"{target}_lineage_selection_summary.csv", index=False)

    # ------------------------------------------------------------------
    # STAGE 1 & 2: Build 50 um Cell-Mask Dilated Polygons + Quantify Optical & MALDI Pixels via image_masking_updated
    # ------------------------------------------------------------------
    quantifier = GeometryQuantifier(default_resolution=0.65)
    sample_ids = sorted(cells_df["Sample_ID"].unique().tolist())

    poly_med_frames: List[pd.DataFrame] = []
    poly_iqr_frames: List[pd.DataFrame] = []
    poly_pct_frames: List[pd.DataFrame] = []
    lineage_px_frames: List[pd.DataFrame] = []
    tissue_px_frames: List[pd.DataFrame] = []
    sample_tissue_areas: Dict[str, float] = {}
    sample_counts_by_level: Dict[str, List[pd.DataFrame]] = {c: [] for c in ("unit", "Label", "group") if c in cells_df.columns}
    pair_overlap_accum: Dict[Tuple[str, str], List[float]] = {
        (la, lb): [0.0, 0.0, 0.0] for la, lb in pairs  # [area_a, area_b, area_inter]
    }
    feature_types_all: Dict[str, str] = {}

    inst_offset = 1
    for sid in sample_ids:
        ts = time.perf_counter()
        s_cells = cells_df[cells_df["Sample_ID"] == sid]
        s_scores = top5_scores.loc[s_cells.index]
        s_grp_mask = (s_cells["group"].astype(str) == group_name).to_numpy()
        s_dir = args.dataset_root / sid
        h = int(s_cells["Image_Height"].iloc[0])
        w = int(s_cells["Image_Width"].iloc[0])
        px_um = float(pd.to_numeric(s_cells["pixel_size_um"], errors="coerce").fillna(0.65).median())

        t_area_mm2 = compute_sample_tissue_area_mm2(s_dir, h, w, px_um, sf=0.25)
        sample_tissue_areas[sid] = t_area_mm2
        print(f"\n[{sid}] On-tissue footprint area = {t_area_mm2:.2f} mm² | Extracting {args.distance_um:.0f} µm cell-mask polygons...")

        s_polys, s_cnts_dict, lin_masks_sc = extract_cell_mask_dilated_polygons_for_sample(
            s_cells, sid, selected, s_grp_mask, s_scores,
            top5_min_pct=args.top5_min_pct,
            distance_um=args.distance_um,
            scale_factor=0.25,
            simplify_eps_px=2.0,
            start_instance_id=inst_offset,
        )
        inst_offset += len(s_polys)
        px_to_mm2_sc = ((1.0 / 0.25) ** 2) * (px_um ** 2) / 1e6
        for la, lb in pairs:
            ma_sc = lin_masks_sc.get(la)
            mb_sc = lin_masks_sc.get(lb)
            if ma_sc is not None and mb_sc is not None:
                pair_overlap_accum[(la, lb)][0] += float(ma_sc.sum()) * px_to_mm2_sc
                pair_overlap_accum[(la, lb)][1] += float(mb_sc.sum()) * px_to_mm2_sc
                pair_overlap_accum[(la, lb)][2] += float((ma_sc & mb_sc).sum()) * px_to_mm2_sc

        # Resolve all 7 optical + MALDI configs for this sample with dilation_um = 0 (polygons are pre-dilated!)
        s_val_cfgs = resolve_sample_val_configs(s_dir, FULL_MULTIMODAL_VAL_CONFIGS)
        for cfg in s_val_cfgs:
            cfg["dilation_um"] = 0
            cfg["dilation_px"] = 0

        print(f"[{sid}] Quantifying {len(s_polys):,d} polygon instances across Optical + MALDI stacks...")
        q_out = quantify_polygons_median_iqr_and_tissue_baseline(
            quantifier, s_polys, s_val_cfgs, group_col="Label", mask_s24_redox=True
        )
        quantifier.clear_cache()

        poly_med_frames.append(q_out["df_medians"])
        poly_iqr_frames.append(q_out["df_iqrs"])
        poly_pct_frames.append(q_out["df_pct_pos"])
        lineage_px_frames.append(q_out["lineage_pixel_stats"])
        tissue_px_frames.append(q_out["tissue_baseline"])
        feature_types_all.update(q_out["feature_types"])
        for lcol, cdf in s_cnts_dict.items():
            sample_counts_by_level[lcol].append(cdf)
        print(f"[{sid}] Quantified {len(q_out['feature_types'])} features in {time.perf_counter() - ts:.1f}s.")

        if not args.skip_figure_exports:
            export_downsampled_masks_and_figures(
                s_cells=s_cells,
                s_polys=s_polys,
                sample_id=sid,
                sample_dir=s_dir,
                selected_lineages=selected,
                out_dir=out_dir,
                target=target,
                distance_um=args.distance_um,
                downsample_factor=args.downsample_factor,
                point_size_wsi_px=args.point_size,
            )

    all_polys_med = pd.concat(poly_med_frames, ignore_index=True)
    all_polys_iqr = pd.concat(poly_iqr_frames, ignore_index=True)
    all_polys_pct = pd.concat(poly_pct_frames, ignore_index=True)
    lineage_px_df = pd.concat(lineage_px_frames, ignore_index=True)
    tissue_px_df = pd.concat(tissue_px_frames, ignore_index=True)

    features = list(all_polys_iqr.columns)

    # Save enriched archive polygon dataset + the 3 domain-separated UID-aligned batch tables
    iqr_renamed = all_polys_iqr.add_suffix("__iqr")
    full_poly_export = pd.concat([all_polys_med, iqr_renamed], axis=1)
    dist_tag = f"{int(args.distance_um)}um"
    full_poly_export.to_parquet(out_dir / f"{target}_dilated_polygons_{dist_tag}_quantified.parquet", index=False)
    full_poly_export.to_csv(out_dir / f"{target}_dilated_polygons_{dist_tag}_quantified.csv", index=False)

    # Build shared metadata block with identical UIDs across all 3 batch tables
    meta_cols = [c for c in SHARED_META_COLS if c in all_polys_med.columns]
    shared_meta_df = all_polys_med[meta_cols].copy()

    # (1) Metabolites + Non-Collagen Optical Ratios (per-ROI pixel medians -> per-sample robust normalized)
    collagen_cols = [c for c in COLLAGEN_FEATURES if c in features]
    metabolite_cols = [c for c in features if c not in COLLAGEN_FEATURES]

    metab_raw_df = pd.concat([shared_meta_df, all_polys_med[metabolite_cols].copy()], axis=1)
    metab_raw_path = out_dir / f"{target}_dilated_polygons_{dist_tag}_quantified_metabolites_raw.parquet"
    metab_raw_df.to_parquet(metab_raw_path, index=False)

    metab_norm_df = robust_normalize_roi_medians_per_sample(
        metab_raw_df,
        feature_cols=metabolite_cols,
        sample_col="Sample_ID",
        skip_cols=[],
        mask_s24_redox=True,
    )
    metab_norm_path = out_dir / f"{target}_dilated_polygons_{dist_tag}_quantified_metabolites.parquet"
    metab_norm_df.to_parquet(metab_norm_path, index=False)

    # (2) Physical Collagen Metrics (un-normalized physical/dimensionless ROI medians)
    collagen_df = pd.concat([shared_meta_df, all_polys_med[collagen_cols].copy()], axis=1)
    collagen_path = out_dir / f"{target}_dilated_polygons_{dist_tag}_quantified_collagen.parquet"
    collagen_df.to_parquet(collagen_path, index=False)

    # (3) Physical Area, Anchor Count, Total Cell Density, and Cluster1-Cluster26 Cell Densities (cells / mm^2)
    areas_mm2_vec = np.maximum(all_polys_med["Area_mm2"].to_numpy(dtype=np.float64), 1e-9)
    if "Label" in sample_counts_by_level and sample_counts_by_level["Label"]:
        lbl_cnt_df = pd.concat(sample_counts_by_level["Label"], ignore_index=True).fillna(0).astype(np.int32)
    else:
        lbl_cnt_df = pd.DataFrame(0, index=all_polys_med.index, columns=CANONICAL_CLUSTERS, dtype=np.int32)
    lbl_cnt_df = lbl_cnt_df.reindex(columns=CANONICAL_CLUSTERS, fill_value=0)
    cluster_dens_df = pd.DataFrame(
        lbl_cnt_df.to_numpy(dtype=np.float64) / areas_mm2_vec[:, None],
        index=all_polys_med.index,
        columns=CANONICAL_CLUSTERS,
    )
    phys_geom_df = pd.DataFrame({
        "Area_um2": all_polys_med["Area_um2"].to_numpy(dtype=np.float64),
        "N_Anchors": all_polys_med["N_Anchors"].to_numpy(dtype=np.float64),
        "Total_Cell_Density_mm2": all_polys_med["Total_Cell_Density_mm2"].to_numpy(dtype=np.float64),
    }, index=all_polys_med.index)
    densities_df = pd.concat([shared_meta_df, phys_geom_df, cluster_dens_df], axis=1)
    densities_path = out_dir / f"{target}_dilated_polygons_{dist_tag}_quantified_densities.parquet"
    densities_df.to_parquet(densities_path, index=False)

    print(f"\nSaved UID-matched domain Parquets ({len(shared_meta_df):,d} neighborhoods):")
    print(f"  [1] Metabolites (robust-norm, {len(metabolite_cols)} cols): {metab_norm_path}")
    print(f"  [2] Collagen (physical units, {len(collagen_cols)} cols):  {collagen_path}")
    print(f"  [3] Densities (Area + Anchors + Cluster1-26, 29 cols):   {densities_path}")

    for lin in selected:
        safe = lin.replace("/", "_").replace("+", "pos").replace(" ", "_")
        sub_p = all_polys_med[all_polys_med["Label"] == lin]
        sub_p.to_parquet(by_lin_dir / f"{safe}_dilated_{dist_tag}_quantified.parquet", index=False)

    # ------------------------------------------------------------------
    # STAGE 3: Lineage vs. Single Tissue-Wide Mean Summaries (Biomarkers + Cell Density)
    # ------------------------------------------------------------------
    # Per-sample tissue baseline saved in full, plus positive-pixel-weighted global Tissue-Wide Mean
    tissue_px_df.to_csv(out_dir / "tissue_wide_pixel_baseline_by_sample.csv", index=False)

    tissue_global_rows = []
    for feat in features:
        tf = tissue_px_df[tissue_px_df["feature"] == feat]
        valid_tf = tf[np.isfinite(tf["tissue_wide_mean"]) & (tf["tissue_n_pos_pixels"] > 0)]
        if not valid_tf.empty:
            w_px = valid_tf["tissue_n_pos_pixels"].to_numpy(dtype=np.float64)
            t_mean = float(np.average(valid_tf["tissue_wide_mean"], weights=w_px))
            t_med = float(np.average(valid_tf["tissue_wide_median"], weights=w_px))
            t_iqr = float(np.average(valid_tf["tissue_wide_iqr"], weights=w_px))
        else:
            t_mean = t_med = t_iqr = np.nan
        tissue_global_rows.append({
            "feature": feat,
            "feature_type": feature_types_all.get(feat, "maldi"),
            "tissue_wide_mean": t_mean,
            "tissue_wide_median": t_med,
            "tissue_wide_iqr": t_iqr,
        })
    tissue_global_df = pd.DataFrame(tissue_global_rows).set_index("feature")
    tissue_median_lookup = tissue_global_df["tissue_wide_median"].to_dict()
    tissue_iqr_lookup = tissue_global_df["tissue_wide_iqr"].to_dict()

    # Tissue-robust-normalize per-polygon medians within each Sample_ID:
    # z_poly = (poly_median - sample_tissue_wide_median) / sample_tissue_wide_iqr
    # -> z_poly == 0.0 is the exact sample Tissue-Wide Median!
    norm_med_df = all_polys_med[features].copy().astype(np.float64)
    for sid in sample_ids:
        s_mask = (all_polys_med["Sample_ID"] == sid).to_numpy()
        tb_s = tissue_px_df[tissue_px_df["Sample_ID"] == sid].set_index("feature")
        t_med_s = tb_s["tissue_wide_median"].reindex(features).to_numpy(dtype=np.float64)
        t_iqr_s = tb_s["tissue_wide_iqr"].reindex(features).to_numpy(dtype=np.float64)
        t_iqr_s = np.where((t_iqr_s > 0) & np.isfinite(t_iqr_s), t_iqr_s, np.nan)
        norm_med_df.loc[s_mask, features] = (norm_med_df.loc[s_mask, features].to_numpy() - t_med_s) / t_iqr_s

    # Aggregate pooled lineage pixel Median + IQR vs Tissue-Wide Median (with Wilcoxon test against sample tissue median)
    baseline_bio_rows = []
    pooled_lookup: Dict[Tuple[str, str], Dict[str, float]] = {}
    for lin in selected:
        ldf = lineage_px_df[lineage_px_df["Label"] == lin]
        l_mask = (all_polys_med["Label"] == lin).to_numpy()
        poly_l = all_polys_med.loc[l_mask]
        norm_l = norm_med_df.loc[l_mask]
        lin_pvals: List[float] = []
        lin_tmp: List[Dict[str, Any]] = []
        for feat in features:
            lf = ldf[ldf["feature"] == feat]
            vf = lf[np.isfinite(lf["pooled_pixel_median"]) & (lf["n_pos_pixels"] > 0)]
            if not vf.empty:
                w_p = vf["n_pos_pixels"].to_numpy(dtype=np.float64)
                p_med = float(np.average(vf["pooled_pixel_median"], weights=w_p))
                p_iqr = float(np.average(vf["pooled_pixel_iqr"], weights=w_p))
                p_mean = float(np.average(vf["pooled_pixel_mean"], weights=w_p))
                n_pos = int(vf["n_pos_pixels"].sum())
                n_tot = int(lf["n_total_pixels"].sum())
                pct_pos = (100.0 * n_pos / n_tot) if n_tot > 0 else np.nan
            else:
                p_med = p_iqr = p_mean = pct_pos = np.nan
                n_pos = 0
            inst_vals = poly_l[feat].dropna().to_numpy(dtype=np.float64)
            inst_med = float(np.median(inst_vals)) if len(inst_vals) else np.nan
            inst_iqr = float(np.percentile(inst_vals, 75) - np.percentile(inst_vals, 25)) if len(inst_vals) else np.nan

            z_vals = norm_l[feat].dropna().to_numpy(dtype=np.float64)
            z_med = float(np.median(z_vals)) if len(z_vals) else np.nan
            nz_z = z_vals[z_vals != 0.0]
            if len(nz_z) >= 5:
                try:
                    _, p_vs_tmed = stats.wilcoxon(nz_z, alternative="two-sided")
                    p_vs_tmed = float(p_vs_tmed)
                except Exception:
                    p_vs_tmed = np.nan
            else:
                p_vs_tmed = np.nan

            t_med = float(tissue_global_df.loc[feat, "tissue_wide_median"])
            t_iqr = float(tissue_global_df.loc[feat, "tissue_wide_iqr"])
            t_mean = float(tissue_global_df.loc[feat, "tissue_wide_mean"])
            pooled_lookup[(lin, feat)] = {"median": p_med, "iqr": p_iqr, "mean": p_mean, "pct_pos": pct_pos}
            lin_pvals.append(p_vs_tmed)
            lin_tmp.append({
                "lineage": lin,
                "feature": feat,
                "feature_type": feature_types_all.get(feat, "maldi"),
                "n_polygons": int(len(poly_l)),
                "n_valid_polygons": int(len(z_vals)),
                "pooled_pixel_median": p_med,
                "pooled_pixel_iqr": p_iqr,
                "pct_pos_pixels": pct_pos,
                "instance_median_of_medians": inst_med,
                "instance_iqr_of_medians": inst_iqr,
                "tissue_wide_median": t_med,
                "tissue_wide_iqr": t_iqr,
                "tissue_wide_mean": t_mean,
                "ratio_median_to_tissue_median": (p_med / t_med) if (np.isfinite(p_med) and np.isfinite(t_med) and t_med != 0) else np.nan,
                "diff_median_minus_tissue_median": (p_med - t_med) if (np.isfinite(p_med) and np.isfinite(t_med)) else np.nan,
                "robust_z_vs_tissue_median": z_med,
                "p_vs_tissue_median": p_vs_tmed,
            })
        q_bh_lin = _bh(np.asarray(lin_pvals, dtype=float))
        q_by_lin = _by(np.asarray(lin_pvals, dtype=float))
        for k_i, row_d in enumerate(lin_tmp):
            row_d["q_fdr_bh_vs_tissue_median"] = float(q_bh_lin[k_i]) if np.isfinite(q_bh_lin[k_i]) else np.nan
            row_d["q_fdr_by_vs_tissue_median"] = float(q_by_lin[k_i]) if np.isfinite(q_by_lin[k_i]) else np.nan
            row_d["significance_vs_tissue_median"] = p_to_stars(row_d["q_fdr_by_vs_tissue_median"])
            baseline_bio_rows.append(row_d)

    baseline_bio_df = pd.DataFrame(baseline_bio_rows)
    baseline_bio_df.to_parquet(out_dir / "lineage_vs_tissue_baseline_biomarkers.parquet", index=False)
    baseline_bio_df.to_csv(out_dir / "lineage_vs_tissue_baseline_biomarkers.csv", index=False)
    # Also save per-sample lineage pixel Median + IQR vs sample tissue mean
    lineage_px_merged = lineage_px_df.merge(
        tissue_px_df[["Sample_ID", "feature", "tissue_wide_mean", "tissue_wide_median", "tissue_wide_iqr"]],
        on=["Sample_ID", "feature"], how="left",
    )
    lineage_px_merged.to_parquet(out_dir / "lineage_vs_tissue_baseline_by_sample.parquet", index=False)

    # Cell counts & densities vs Single Tissue-Wide Cell Density
    total_tissue_area_mm2 = float(sum(sample_tissue_areas.values()))
    areas_poly_mm2 = all_polys_med["Area_mm2"].to_numpy(dtype=np.float64)
    cell_density_mats: Dict[str, Tuple[List[str], np.ndarray, np.ndarray, Dict[str, float]]] = {}
    baseline_dens_rows = []

    for lcol, frame_list in sample_counts_by_level.items():
        all_cnt_df = pd.concat(frame_list, ignore_index=True).fillna(0).astype(np.int32)
        type_names = sorted(all_cnt_df.columns.tolist())
        all_cnt_df = all_cnt_df[type_names]
        cnt_mat = all_cnt_df.to_numpy(dtype=np.int32)
        dens_mat = cnt_mat / np.maximum(areas_poly_mm2[:, None], 1e-9)

        tot_type_counts = cells_df[lcol].fillna("Unassigned").astype(str).value_counts().to_dict()
        tissue_dens_map = {t: float(tot_type_counts.get(t, 0)) / max(total_tissue_area_mm2, 1e-9) for t in type_names}
        cell_density_mats[lcol] = (type_names, cnt_mat, dens_mat, tissue_dens_map)

        for lin in selected:
            l_idx = np.flatnonzero(all_polys_med["Label"].to_numpy() == lin)
            l_area = float(np.sum(areas_poly_mm2[l_idx]))
            for t_j, t_name in enumerate(type_names):
                c_in = int(np.sum(cnt_mat[l_idx, t_j]))
                d_in = (c_in / l_area) if l_area > 0 else np.nan
                inst_d = dens_mat[l_idx, t_j]
                t_cnt = int(tot_type_counts.get(t_name, 0))
                t_dens = tissue_dens_map[t_name]
                baseline_dens_rows.append({
                    "lineage": lin,
                    "level": lcol,
                    "cell_type": t_name,
                    "n_polygons": int(len(l_idx)),
                    "n_cells_in_polygons": c_in,
                    "lineage_polygon_area_mm2": l_area,
                    "lineage_density_per_mm2": d_in,
                    "instance_median_density_per_mm2": float(np.median(inst_d)) if len(inst_d) else np.nan,
                    "instance_iqr_density_per_mm2": float(np.percentile(inst_d, 75) - np.percentile(inst_d, 25)) if len(inst_d) else np.nan,
                    "tissue_wide_count": t_cnt,
                    "tissue_wide_area_mm2": total_tissue_area_mm2,
                    "tissue_wide_density_per_mm2": t_dens,
                    "fold_enrichment_vs_tissue_mean": (d_in / t_dens) if (np.isfinite(d_in) and t_dens > 0) else np.nan,
                })
    baseline_dens_df = pd.DataFrame(baseline_dens_rows)
    baseline_dens_df.to_csv(out_dir / "lineage_vs_tissue_baseline_cell_density.csv", index=False)

    # ------------------------------------------------------------------
    # STAGE 4: Pairwise Lineage A vs. Lineage B Contrasts (joblib Parallel)
    # ------------------------------------------------------------------
    norm_med_mat = norm_med_df.to_numpy(dtype=np.float64)
    det_mat = (all_polys_pct[features].fillna(0.0).to_numpy(dtype=np.float32) > 0.0)
    poly_meta = all_polys_med[["Sample_ID", "Label", "Dominant_Region", "Area_mm2"]].copy()

    pair_overlaps: Dict[Tuple[str, str], Dict[str, float]] = {}
    for (la, lb), (aa, ab, a_int) in pair_overlap_accum.items():
        union_a = aa + ab - a_int
        pair_overlaps[(la, lb)] = {
            "pct_a_shared": (100.0 * a_int / aa) if aa > 0 else 0.0,
            "pct_b_shared": (100.0 * a_int / ab) if ab > 0 else 0.0,
            "jaccard": (a_int / union_a) if union_a > 0 else 0.0,
        }

    print(f"\nRunning {len(pairs)} pairwise Lineage A vs. Lineage B polygon contrasts (n_jobs={args.n_jobs})...")
    t_pw = time.perf_counter()
    pw_results = Parallel(n_jobs=args.n_jobs, backend="loky")(
        delayed(_run_pairwise_lineage_contrast)(
            la, lb, poly_meta, norm_med_mat, det_mat,
            features, feature_types_all, pooled_lookup, tissue_median_lookup, tissue_iqr_lookup,
            pair_overlaps[(la, lb)], cell_density_mats,
        )
        for la, lb in pairs
    )

    overview_df = pd.DataFrame([r[0] for r in pw_results])
    pairwise_bio_df = pd.concat([r[1] for r in pw_results], ignore_index=True)
    pairwise_dens_df = pd.concat([r[2] for r in pw_results], ignore_index=True)
    print(f"Completed {len(pairs)} pairwise contrasts in {time.perf_counter() - t_pw:.1f}s.")

    overview_df.to_csv(out_dir / "pairwise_overview_summary.csv", index=False)
    pairwise_bio_df.to_parquet(out_dir / "pairwise_lineage_biomarkers.parquet", index=False)
    pairwise_bio_df.to_csv(out_dir / "pairwise_lineage_biomarkers.csv", index=False)
    pairwise_dens_df.to_csv(out_dir / "pairwise_lineage_cell_density.csv", index=False)

    plot_optical_vs_tissue_and_pairwise(
        baseline_bio_df, pairwise_bio_df,
        out_dir / "optical_vs_tissue_median_and_pairwise_heatmap.png", target,
    )
    plot_polygons_preview(
        cells_df, all_polys_med, selected,
        out_dir / f"{target}_dilated_niche_polygons_preview.png", target, args.distance_um,
    )

    print("\n" + "=" * 80)
    print(f"Pipeline Complete in {time.perf_counter() - t_start:.1f}s!")
    print(f"  Polygons quantified: {len(all_polys_med):,d} instances x {len(features)} features (Optical + MALDI)")
    print(f"  Pairwise contrasts:  {len(overview_df)} pairs")
    print(f"  Outputs saved to:    {out_dir}")
    print("=" * 80)


if __name__ == "__main__":
    main()
