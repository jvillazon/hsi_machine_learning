#!/usr/bin/env python3
"""
spatial_gradient_analysis.py
=============================
Quantifies and demonstrates continuous spatial gradients along the kidney
Cortico-Medullary anatomical axis (Outer Cortex -> Inner Medulla).

Architecture:
1. Spatial Axis Coordinate & Center of Mass Modeling:
   - Computes weighted centers of mass (Centroid_X, Centroid_Y) for each anatomical tier:
     Outer Cortex (Tier 1) -> Inner Cortex (Tier 2) -> Outer Stripe (Tier 3) -> Inner Stripe (Tier 4) -> Inner Medulla (Tier 5).
   - Projects each ROI's 2D centroid onto the piecewise-linear / spline anatomical backbone
     connecting the regional centers of mass to derive a continuous Cortico-Medullary coordinate [0.0, 1.0].

2. High-Throughput Trend & Variation Quantification (All 400+ Features):
   - Monotonic Gradient Test: Spearman rank correlation (rho) between feature intensity
     and the anatomical tier rank, computed across all cells and stratified by biological sample.
   - Regional Compartmentalization: Kruskal-Wallis omnibus H-test and effect size (eta_H^2).
   - Extreme-Tier Separation: Cliff's Delta (delta) between outermost cortex and innermost medulla.
   - Multiple Testing Correction: Benjamini-Hochberg (BH) FDR q-values.

3. Output Master Summary & Ranking:
   - Saves ranked gradient tables (.parquet and .csv).
   - Identifies top cortex-enriched, medulla-enriched, and stripe-specific features.
"""

import os
import sys
import time
import re
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union

import numpy as np
import pandas as pd
from scipy import stats
from scipy.spatial import cKDTree
from scipy.interpolate import splprep, splev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patheffects as pe
import matplotlib.patches as mpatches
import matplotlib.colors as mcolors
import seaborn as sns


# ==============================================================================
# 1. CONFIGURATION
# ==============================================================================

DEFAULT_INPUT_PARQUET = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/WSI_data/Dataset_Root/rois-FIB-DN-ftu-glom-all/rois-FIB-DN-ftu-glom-all_processed.parquet"
DEFAULT_OUTPUT_DIR = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/gradient-analysis_output"

REGION_ORDER = [
    'outer cortex',
    'inner cortex',
    'outer stripe',
    'inner stripe',
    'inner medulla'
]

CANONICAL_REGION_ORDER = [
    'cortex',
    'outer stripe',
    'inner stripe',
    'inner medulla'
]

CANONICAL_REGION_COLORS = {
    'cortex': '#2b83ba',        # Original cortex blue from REGION_COLORS ('#2b83ba')
    'outer stripe': '#fdae61',  # Original outer stripe orange from REGION_COLORS ('#fdae61')
    'inner stripe': '#f46d43',  # Original inner stripe deep orange from REGION_COLORS ('#f46d43')
    'inner medulla': '#d7191c'  # Original inner medulla red from REGION_COLORS ('#d7191c')
}

CANONICAL_REGION_MAP = {
    'outer cortex': 'cortex',
    'inner cortex': 'cortex',
    'outer stripe': 'outer stripe',
    'inner stripe': 'inner stripe',
    'inner medulla': 'inner medulla'
}
CM_SPLINE_VERSION = "cm-spline-v1"
SIGNED_LATERAL_DISTANCE_CONVENTION = (
    "Positive is the local left side of the directed cortex-to-medulla spine; "
    "in image coordinates, this is upward when the spine runs right-to-left."
)

REGION_TIER_MAP = {region: i + 1 for i, region in enumerate(REGION_ORDER)}

EXCLUDE_COLUMNS = [
    "ROI_instance", "ROI_Number", "Centroid_X", "Centroid_Y",
    "Area_px", "Image_Width", "Image_Height", "slice_index",
    "FTU instance", "Region_Index", "glom", "Glom", "cluster_group_pct",
    "Unnamed: 0", "ROI Inst", "Label", "Sample ID", "Sample_ID",
    "tissue_id", "condition", "unit", "group", "grouping", "Image_Name",
    "UID", "Vertices_JSON", "Region", "VISIUM_cell_identity", "FIB", "VISIUM_cell_state", "FTU", "pixel_size_um"
]


# ==============================================================================
# 2. DATA PREPARATION & NORMALIZATION
# ==============================================================================

def prepare_gradient_dataset(
    df: pd.DataFrame,
    normalize_robust: bool = True
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Cleans dataset, assigns tier ranks, removes blank regions, converts S24 Redox
    to NaN, and applies per-sample robust scaling.
    """
    d = df.copy()

    # 1. Ensure Region is valid and recognized
    d = d[d['Region'].notna() & (d['Region'].str.strip() != '')].copy()
    d['Region_clean'] = d['Region'].str.strip().str.lower()
    d = d[d['Region_clean'].isin(REGION_TIER_MAP)].copy()
    d['Anatomical_Tier'] = d['Region_clean'].map(REGION_TIER_MAP).astype(int)
    d['Canonical_Region'] = d['Region_clean'].map(CANONICAL_REGION_MAP)

    # 2. Mask out inaccurate S24 Redox values
    if 'Redox' in d.columns and 'Sample_ID' in d.columns:
        d['Redox'] = np.where(d['Sample_ID'] == 'S24-K21_273_3', np.nan, d['Redox'])

    # 3. Resolve quantitative feature columns
    num_cols = list(d.select_dtypes(include=[np.number]).columns)
    feature_cols = [c for c in num_cols if c not in EXCLUDE_COLUMNS and c != 'Anatomical_Tier']

    # 4. Remove all-NaN rows across features
    val_subset = d[feature_cols]
    valid_rows = ~val_subset.isna().all(axis=1)
    d = d[valid_rows].copy()

    # 5. Apply per-sample robust normalization if requested
    if normalize_robust and 'Sample_ID' in d.columns:
        print("Applying per-sample robust normalization (Median / IQR)...")
        for s_id, s_idx in d.groupby('Sample_ID').groups.items():
            sub = d.loc[s_idx, feature_cols]
            med = sub.median()
            q75 = sub.quantile(0.75)
            q25 = sub.quantile(0.25)
            iqr = (q75 - q25).replace(0, np.nan)
            d.loc[s_idx, feature_cols] = (sub - med) / iqr

    return d, feature_cols


# ==============================================================================
# 3. SPATIAL CENTER OF MASS & CONTINUOUS PROJECTION
# ==============================================================================

def compute_extended_boundary_anchors(
    s_grp: pd.DataFrame,
    centers_arr: np.ndarray,
    region_names_present: List[str]
) -> np.ndarray:
    """
    Extends the regional center-of-mass spine to the true biological boundaries:
    Returns an extended array of backbone nodes of shape (len(centers_arr) + 2, 2).
    """
    if len(centers_arr) < 2:
        return centers_arr
    
    # Outer cortex to Edge
    c_out = centers_arr[0]
    c_next = centers_arr[1]
    vec_out = c_out - c_next
    len_out = np.linalg.norm(vec_out)
    if len_out > 0:
        u_out = vec_out / len_out
        # Get cells in outermost available region
        out_reg = region_names_present[0]
        pts_out = s_grp[s_grp['Region_clean'] == out_reg][['Centroid_X', 'Centroid_Y']].values
        if len(pts_out) > 0:
            # Project onto outward ray
            lambdas = np.dot(pts_out - c_out, u_out)
            # # Use 99th percentile to capture true edge while resisting single-cell debris
            # lambda_max = float(np.percentile(lambdas, 99))

            lambda_max = np.max(lambdas)
            if lambda_max > 0:
                cortex_edge = c_out + lambda_max * u_out
            else:
                cortex_edge = c_out + 0.25 * vec_out
        else:
            cortex_edge = c_out + 0.25 * vec_out
    else:
        cortex_edge = c_out
    
    # Inner Medulla to Papilla Edge
    c_in = centers_arr[-1]
    c_prev = centers_arr[-2]
    vec_in = c_in - c_prev
    len_in = np.linalg.norm(vec_in)
    if len_in > 0:
        u_in = vec_in / len_in
        # Get cells in innermost available region
        in_reg = region_names_present[-1]
        pts_in = s_grp[s_grp['Region_clean'] == in_reg][['Centroid_X', 'Centroid_Y']].values
        if len(pts_in) > 0:
            mus = np.dot(pts_in - c_in, u_in)
            mu_max = float(np.percentile(mus, 99))
            if mu_max > 0:
                papilla_edge = c_in + mu_max * u_in
            else:
                papilla_edge = c_in + 0.25 * vec_in
        else:
            papilla_edge = c_in + 0.25 * vec_in
    else:
        papilla_edge = c_in

    # Combine into extended backbone: [Outer Cortex, C_1, C_2, ..., C_K, Papilla]
    extended = np.vstack([cortex_edge[np.newaxis, :], centers_arr, papilla_edge[np.newaxis, :]])
    return extended


def compute_spatial_centers_and_projection(
    df: pd.DataFrame,
    pixel_size_um: float = 0.65,
    n_milestones: int = 10000
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """
    Computes regional centers of mass per sample, extends the backbone to the
    true outer renal capsule (0.0) and innermost papillary edge (1.0).
    
    Uses a smooth parametric spline discretized into n_milestones and queried via
    scipy.spatial.cKDTree to determine the exact continuous distance along the linear
    cortico-medullary trajectory (without coarse stick projections).

    Adds:
      - 'spatial_cm_coordinate': Normalized depth [0.0 = Outer Capsule, 1.0 = Papilla]
      - 'distance_to_cortex_px': Continuous arc distance along the spine in pixels
      - 'distance_to_cortex_um': Continuous physical distance along the spine in micrometers (µm)
      - 'lateral_disp_to_spine_px': Signed lateral distance to the CM spine
      - 'lateral_disp_to_spine_um': Signed lateral distance in micrometers (µm)

    Returns:
        (df_projected, sample_backbones_dict)
    """
    d = df.copy()
    d['spatial_cm_coordinate'] = np.nan
    d['distance_to_cortex_px'] = np.nan
    d['distance_to_cortex_um'] = np.nan
    d['lateral_disp_to_spine_px'] = np.nan
    d['lateral_disp_to_spine_um'] = np.nan
    d['CM_Spline_Version'] = CM_SPLINE_VERSION
    sample_backbones: Dict[str, np.ndarray] = {}

    if 'pixel_size_um' in d.columns and d['pixel_size_um'].notna().any():
        pixel_size_um = d['pixel_size_um'].dropna().iloc[0]
        print(f"Using pixel_size_um from dataframe: {pixel_size_um:.4f} µm/px")
    else:
        print(f"Using default pixel_size_um: {pixel_size_um:.4f} µm/px")

    resolved_res = float(pixel_size_um)

    for s_id, s_grp in d.groupby('Sample_ID'):
        # Compute centers of mass for each available region in this sample
        centers = []
        tier_indices = []
        reg_names_present = []
        for tier_idx, reg_name in enumerate(REGION_ORDER, start=1):
            sub_r = s_grp[s_grp['Region_clean'] == reg_name]
            if len(sub_r) > 0:
                cx = float(sub_r['Centroid_X'].median())
                cy = float(sub_r['Centroid_Y'].median())
                centers.append((cx, cy))
                tier_indices.append(tier_idx)
                reg_names_present.append(reg_name)

        centers_arr = np.array(centers, dtype=np.float64)
        if len(centers_arr) < 2:
            continue

        # Extend spine once to physical outer capsule (0.0) and inner medulla boundary (1.0)
        extended_backbone = compute_extended_boundary_anchors(s_grp, centers_arr, reg_names_present)
        sample_backbones[str(s_id)] = extended_backbone

        # 1. Smooth parametric spline through the  anatomical nodes
        k_degree = min(3, len(extended_backbone) - 1)

        tck, u = splprep([extended_backbone[:, 0], extended_backbone[:, 1]], s=0, k=k_degree)
        u_dense = np.linspace(0, 1, n_milestones)
        spline_x, spline_y = splev(u_dense, tck)

        spine_points = np.column_stack([spline_x, spline_y])

        # 2. Cumulative arc length along the dense milestone points
        step_dists = np.sqrt(np.sum(np.diff(spine_points, axis=0) ** 2, axis=1))
        cum_arc_dists = np.insert(np.cumsum(step_dists), 0, 0.0)
        total_backbone_len = cum_arc_dists[-1] if cum_arc_dists[-1] > 0 else 1.0
        milestone_coords = cum_arc_dists / total_backbone_len

        # 3. Fast cKDTree query across all cells in this sample
        tree = cKDTree(spine_points)
        pts = np.column_stack([s_grp['Centroid_X'].values, s_grp['Centroid_Y'].values])
        _, nearest_indices = tree.query(pts)

        # The left normal uses Cartesian orientation, which corresponds to
        # upward-positive lateral distance in image coordinates.
        tangent_indices_before = np.maximum(nearest_indices - 1, 0)
        tangent_indices_after = np.minimum(nearest_indices + 1, len(spine_points) - 1)
        tangents = spine_points[tangent_indices_after] - spine_points[tangent_indices_before]
        tangent_norms = np.linalg.norm(tangents, axis=1)
        tangent_norms[tangent_norms == 0] = 1.0
        tangents = tangents / tangent_norms[:, np.newaxis]
        left_normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])
        nearest_points = spine_points[nearest_indices]
        signed_lateral_dists = np.einsum("ij,ij->i", pts - nearest_points, left_normals)

        # 4. Assign continuous metrics
        arc_dists_px = cum_arc_dists[nearest_indices]
        coords_norm = milestone_coords[nearest_indices]

        d.loc[s_grp.index, 'spatial_cm_coordinate'] = coords_norm
        d.loc[s_grp.index, 'distance_to_cortex_px'] = arc_dists_px
        d.loc[s_grp.index, 'distance_to_cortex_um'] = arc_dists_px * resolved_res
        d.loc[s_grp.index, 'lateral_disp_to_spine_px'] = signed_lateral_dists
        d.loc[s_grp.index, 'lateral_disp_to_spine_um'] = signed_lateral_dists * resolved_res

    return d, sample_backbones


def validate_uids(original_df: pd.DataFrame, projected_df: pd.DataFrame) -> Dict[str, Any]:
    """Compare UID membership, uniqueness, and order without changing either dataframe."""
    report: Dict[str, Any] = {
        "uid_column_present_in_original": "UID" in original_df.columns,
        "uid_column_present_in_projected": "UID" in projected_df.columns,
    }
    if "UID" not in original_df.columns or "UID" not in projected_df.columns:
        report.update({
            "status": "missing_uid_column",
            "original_row_count": int(len(original_df)),
            "projected_row_count": int(len(projected_df)),
        })
        return report

    original_uids = original_df["UID"].astype("string")
    projected_uids = projected_df["UID"].astype("string")
    original_set = set(original_uids.dropna())
    projected_set = set(projected_uids.dropna())
    report.update({
        "status": "match" if original_set == projected_set else "mismatch",
        "original_row_count": int(len(original_df)),
        "projected_row_count": int(len(projected_df)),
        "original_unique_uid_count": int(original_uids.nunique(dropna=True)),
        "projected_unique_uid_count": int(projected_uids.nunique(dropna=True)),
        "original_duplicate_uid_count": int(original_uids.duplicated(keep=False).sum()),
        "projected_duplicate_uid_count": int(projected_uids.duplicated(keep=False).sum()),
        "missing_from_projected": sorted(original_set - projected_set),
        "only_in_projected": sorted(projected_set - original_set),
        "row_order_matches": original_uids.tolist() == projected_uids.tolist(),
    })
    return report


# ==============================================================================
# 4. STATISTICAL TREND & VARIATION SCREENING
# ==============================================================================

def run_gradient_screening(
    df: pd.DataFrame,
    feature_cols: List[str]
) -> pd.DataFrame:
    """
    Evaluates monotonic trend statistics, Kruskal-Wallis regional variation,
    and extreme-tier separation for every feature.
    """
    t0 = time.time()
    n_features = len(feature_cols)
    print(f"\nScreening {n_features} features for Cortico-Medullary gradients...")

    results: List[Dict[str, Any]] = []
    tiers = df['Anatomical_Tier'].values
    spatial_coords = df['spatial_cm_coordinate'].values
    samples = df['Sample_ID'].values if 'Sample_ID' in df.columns else np.full(len(df), 'Sample')
    unique_samples = np.unique(samples)

    for idx, feat in enumerate(feature_cols, start=1):
        if idx % 50 == 0 or idx == n_features:
            print(f"  Processed {idx}/{n_features} features ({time.time() - t0:.1f}s)...")

        vals = df[feat].values
        valid = np.isfinite(vals)
        n_valid = int(valid.sum())
        if n_valid < 50:
            continue

        v_vals = vals[valid]
        v_tiers = tiers[valid]
        v_coords = spatial_coords[valid]
        v_samples = samples[valid]

        # 1. Spearman correlation with Anatomical Tier (1=Outer Cortex, 5=Inner Medulla)
        # Positive rho -> higher in Medulla; Negative rho -> higher in Cortex
        try:
            rho_tier, pval_tier = stats.spearmanr(v_tiers, v_vals)
        except Exception:
            rho_tier, pval_tier = np.nan, np.nan

        # 2. Spearman correlation with continuous 2D spatial coordinate
        try:
            valid_coord = np.isfinite(v_coords)
            if valid_coord.sum() > 50:
                rho_coord, pval_coord = stats.spearmanr(v_coords[valid_coord], v_vals[valid_coord])
            else:
                rho_coord, pval_coord = np.nan, np.nan
        except Exception:
            rho_coord, pval_coord = np.nan, np.nan

        # 3. Per-sample consistency check
        sample_rhos = []
        for s in unique_samples:
            s_mask = (v_samples == s)
            if s_mask.sum() > 30 and len(np.unique(v_tiers[s_mask])) >= 2:
                try:
                    s_rho, _ = stats.spearmanr(v_tiers[s_mask], v_vals[s_mask])
                    if np.isfinite(s_rho):
                        sample_rhos.append(s_rho)
                except Exception:
                    pass

        mean_sample_rho = float(np.mean(sample_rhos)) if sample_rhos else np.nan
        concordant = bool(len(sample_rhos) >= 2 and np.all(np.array(sample_rhos) > 0) or np.all(np.array(sample_rhos) < 0)) if len(sample_rhos) >= 2 else True

        # 4. Kruskal-Wallis across regions & eta^2
        grouped_vals = [v_vals[v_tiers == t] for t in np.unique(v_tiers) if (v_tiers == t).sum() >= 5]
        if len(grouped_vals) >= 2:
            try:
                kw_stat, kw_pval = stats.kruskal(*grouped_vals)
                k = len(grouped_vals)
                # eta^2_H = (H - k + 1) / (N - k)
                eta_sq = max(0.0, float((kw_stat - k + 1) / max(1, n_valid - k)))
            except Exception:
                kw_stat, kw_pval, eta_sq = np.nan, np.nan, np.nan
        else:
            kw_stat, kw_pval, eta_sq = np.nan, np.nan, np.nan

        # 5. Extreme-Tier Separation (Cortex vs Medulla)
        # Tier 1 & 2 (Cortex) vs Tier 4 & 5 (Medulla)
        cortex_vals = v_vals[v_tiers <= 2]
        medulla_vals = v_vals[v_tiers >= 4]
        if len(cortex_vals) >= 10 and len(medulla_vals) >= 10:
            med_cortex = float(np.median(cortex_vals))
            med_medulla = float(np.median(medulla_vals))
            diff_med = med_medulla - med_cortex
            # Fast sample-based Cliff's Delta estimation if large N
            n_sub = min(5000, len(cortex_vals))
            sub_c = np.random.choice(cortex_vals, size=n_sub, replace=False) if len(cortex_vals) > n_sub else cortex_vals
            sub_m = np.random.choice(medulla_vals, size=n_sub, replace=False) if len(medulla_vals) > n_sub else medulla_vals
            greater = np.greater.outer(sub_m, sub_c).sum()
            less = np.less.outer(sub_m, sub_c).sum()
            cliffs_delta = float((greater - less) / (len(sub_c) * len(sub_m)))
        else:
            med_cortex, med_medulla, diff_med, cliffs_delta = np.nan, np.nan, np.nan, np.nan

        # Gradient classification based on continuous spatial coordinate
        if np.isfinite(rho_coord):
            if rho_coord >= 0.25:
                direction = "Medulla-Enriched"
            elif rho_coord <= -0.25:
                direction = "Cortex-Enriched"
            elif eta_sq >= 0.05:
                direction = "Compartment-Specific (Non-Linear)"
            else:
                direction = "Uniform / Weak Gradient"
        else:
            direction = "Indeterminate"

        results.append({
            'feature': feat,
            'n_valid_rois': n_valid,
            'spearman_rho_spatial': round(float(rho_coord), 4) if np.isfinite(rho_coord) else np.nan,
            'pval_spatial': float(pval_coord) if np.isfinite(pval_coord) else np.nan,
            'spearman_rho_tier': round(float(rho_tier), 4) if np.isfinite(rho_tier) else np.nan,
            'pval_tier': float(pval_tier) if np.isfinite(pval_tier) else np.nan,
            'mean_sample_rho': round(float(mean_sample_rho), 4) if np.isfinite(mean_sample_rho) else np.nan,
            'samples_concordant': concordant,
            'kruskal_H': round(float(kw_stat), 2) if np.isfinite(kw_stat) else np.nan,
            'kruskal_pval': float(kw_pval) if np.isfinite(kw_pval) else np.nan,
            'eta_squared_H': round(float(eta_sq), 4) if np.isfinite(eta_sq) else np.nan,
            'median_cortex': round(med_cortex, 4) if np.isfinite(med_cortex) else np.nan,
            'median_medulla': round(med_medulla, 4) if np.isfinite(med_medulla) else np.nan,
            'diff_medulla_minus_cortex': round(diff_med, 4) if np.isfinite(diff_med) else np.nan,
            'cliffs_delta_medulla_vs_cortex': round(cliffs_delta, 4) if np.isfinite(cliffs_delta) else np.nan,
            'gradient_direction': direction
        })

    res_df = pd.DataFrame(results)

    # Benjamini-Hochberg FDR correction on spatial p-values
    if len(res_df) > 0 and 'pval_spatial' in res_df:
        valid_p = res_df['pval_spatial'].dropna()
        if len(valid_p) > 0:
            sorted_p = valid_p.sort_values()
            n_tests = len(sorted_p)
            q_vals = sorted_p * n_tests / np.arange(1, n_tests + 1)
            q_vals = np.minimum.accumulate(q_vals[::-1])[::-1]
            q_vals = np.clip(q_vals, 0.0, 1.0)
            res_df.loc[sorted_p.index, 'fdr_q_spatial'] = q_vals

    if len(res_df) > 0 and 'pval_tier' in res_df:
        valid_p_t = res_df['pval_tier'].dropna()
        if len(valid_p_t) > 0:
            sorted_p_t = valid_p_t.sort_values()
            n_tests_t = len(sorted_p_t)
            q_vals_t = sorted_p_t * n_tests_t / np.arange(1, n_tests_t + 1)
            q_vals_t = np.minimum.accumulate(q_vals_t[::-1])[::-1]
            q_vals_t = np.clip(q_vals_t, 0.0, 1.0)
            res_df.loc[sorted_p_t.index, 'fdr_q_tier'] = q_vals_t

    return res_df


def run_sample_gradient_screening(
    df: pd.DataFrame,
    feature_cols: List[str],
    min_valid: int = 30,
) -> pd.DataFrame:
    """
    Computes one monotonic-gradient result per sample and feature.

    Cells are never pooled across samples. Positive rho means that the feature
    increases with distance from cortex toward medulla; negative rho means it
    decreases. FDR correction is performed across all sample-feature tests.
    """
    if 'Sample_ID' not in df.columns:
        raise ValueError("Per-sample screening requires a 'Sample_ID' column.")

    distance_col = 'spatial_cm_coordinate'
    if distance_col not in df.columns:
        raise ValueError(f"Projected data must contain '{distance_col}'.")

    results: List[Dict[str, Any]] = []
    for sample_id, sample_df in df.groupby('Sample_ID', dropna=False, sort=True):
        distance = pd.to_numeric(sample_df[distance_col], errors='coerce').to_numpy()
        for feature in feature_cols:
            values = pd.to_numeric(sample_df[feature], errors='coerce').to_numpy()
            valid = np.isfinite(distance) & np.isfinite(values)
            n_valid = int(valid.sum())
            if n_valid < min_valid:
                continue

            rho, p_value = stats.spearmanr(distance[valid], values[valid])
            if not np.isfinite(rho):
                continue
            if rho > 0:
                direction = "increases_toward_medulla"
            elif rho < 0:
                direction = "decreases_toward_medulla"
            else:
                direction = "no_monotonic_trend"

            results.append({
                'Sample_ID': sample_id,
                'feature': feature,
                'n_valid_cells': n_valid,
                'distance_min_um': float(np.min(distance[valid])),
                'distance_max_um': float(np.max(distance[valid])),
                'spearman_rho': float(rho),
                'spearman_p_value': float(p_value),
                'monotonic_direction': direction,
            })

    result_df = pd.DataFrame(results)
    if result_df.empty:
        return result_df

    valid_p = result_df['spearman_p_value'].notna()
    result_df['fdr_q_value'] = np.nan
    sorted_idx = result_df.loc[valid_p, 'spearman_p_value'].sort_values().index
    n_tests = len(sorted_idx)
    q_values = (
        result_df.loc[sorted_idx, 'spearman_p_value'].to_numpy()
        * n_tests
        / np.arange(1, n_tests + 1)
    )
    q_values = np.minimum.accumulate(q_values[::-1])[::-1]
    result_df.loc[sorted_idx, 'fdr_q_value'] = np.clip(q_values, 0.0, 1.0)
    result_df['chemical_tag'] = result_df['feature'].map(classify_chemical_feature)
    return result_df.sort_values(
        ['Sample_ID', 'spearman_rho'], ascending=[True, False]
    ).reset_index(drop=True)


def summarize_sample_gradients(sample_gradient_df: pd.DataFrame) -> pd.DataFrame:
    """Summarize independent sample-level tests for feature ranking and heatmaps."""
    if sample_gradient_df.empty:
        return pd.DataFrame()

    grouped = sample_gradient_df.groupby('feature', sort=False)
    summary = grouped.agg(
        mean_spearman_rho=('spearman_rho', 'mean'),
        mean_absolute_spearman_rho=('spearman_rho', lambda values: values.abs().mean()),
        mean_fdr_q_value=('fdr_q_value', 'mean'),
        n_samples=('Sample_ID', 'nunique'),
        positive_direction_fraction=(
            'spearman_rho', lambda values: float((values > 0).mean())
        ),
        negative_direction_fraction=(
            'spearman_rho', lambda values: float((values < 0).mean())
        ),
    ).reset_index()
    summary['direction_concordance'] = summary[
        ['positive_direction_fraction', 'negative_direction_fraction']
    ].max(axis=1)
    summary['chemical_tag'] = summary['feature'].map(classify_chemical_feature)
    return summary.sort_values(
        'mean_spearman_rho', ascending=True
    ).reset_index(drop=True)


def generic_spatial_gradient_summary(
    df: pd.DataFrame,
    target_col: str,
    target_values: Union[str, List[str]],
    *,
    counterpart_col: Optional[str] = None,
    counterpart_values: Optional[Union[str, List[str]]] = None,
    metric_pattern: Optional[Union[str, List[str]]] = None,
    feature_cols: Optional[List[str]] = None,
    min_valid: int = 30,
    alpha: float = 0.05,
    use_fdr: bool = True,
    min_abs_rho: float = 0.30,
    majority_threshold: float = 0.80,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Filter projected rows and run the per-sample spatial gradient screen.

    Returns ``(summary, detail, deviating)``. Summary rows aggregate feature
    results across biological samples, detail contains every sample-feature
    test, and deviating contains weak, nonsignificant, or discordant tests.
    """
    if target_col not in df.columns:
        raise ValueError(f"Target column '{target_col}' was not found.")
    if counterpart_col is not None and counterpart_col not in df.columns:
        raise ValueError(f"Counterpart column '{counterpart_col}' was not found.")
    if not 0 < majority_threshold <= 1:
        raise ValueError("majority_threshold must be in (0, 1]")
    if min_abs_rho < 0:
        raise ValueError("min_abs_rho must be non-negative")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")

    def as_list(value):
        return [value] if isinstance(value, str) else list(value)

    target_values = as_list(target_values)
    if counterpart_values is not None:
        counterpart_values = as_list(counterpart_values)

    if feature_cols is not None:
        selected_features = [c for c in feature_cols if c in df.columns]
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        selected_features = [
            c for c in numeric_cols
            if c not in EXCLUDE_COLUMNS
            and c not in {'Anatomical_Tier', 'spatial_cm_coordinate'}
        ]

    if metric_pattern is not None:
        patterns = as_list(metric_pattern)
        selected_features = [
            c for c in selected_features
            if any(re.search(str(pattern), c, flags=re.IGNORECASE) for pattern in patterns)
        ]

    if not selected_features:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    def norm(value):
        return str(value).strip().lower()

    detail_frames = []
    target_lookup = {norm(value): str(value) for value in target_values}

    if counterpart_col is not None:
        if counterpart_values is None:
            counterpart_lookup = {
                norm(value): str(value)
                for value in df[counterpart_col].dropna().unique()
            }
        else:
            counterpart_lookup = {
                norm(value): str(value)
                for value in counterpart_values
            }
    else:
        counterpart_lookup = {None: None}

    for target_key, target_label in target_lookup.items():
        target_mask = df[target_col].astype(str).str.strip().str.lower().eq(target_key)
        target_rows = df[target_mask].copy()

        for counterpart_key, counterpart_label in counterpart_lookup.items():
            if counterpart_col is not None:
                subset = target_rows[
                    target_rows[counterpart_col].astype(str).str.strip().str.lower()
                    .eq(counterpart_key)
                ].copy()
            else:
                subset = target_rows

            if subset.empty:
                continue

            per_sample = run_sample_gradient_screening(
                subset,
                selected_features,
                min_valid=min_valid,
            )
            if per_sample.empty:
                continue

            per_sample['target_column'] = target_col
            per_sample['target_value'] = target_label
            per_sample['counterpart_column'] = (
                counterpart_col if counterpart_col is not None else np.nan
            )
            per_sample['counterpart_value'] = (
                counterpart_label if counterpart_col is not None else np.nan
            )
            detail_frames.append(per_sample)

    if not detail_frames:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    detail = pd.concat(detail_frames, ignore_index=True)
    p_col = 'fdr_q_value' if use_fdr else 'spearman_p_value'
    detail['p_value_for_direction'] = pd.to_numeric(detail[p_col], errors='coerce')
    detail['is_significant'] = (
        detail['p_value_for_direction'].notna()
        & detail['p_value_for_direction'].lt(alpha)
    )
    detail['is_strong'] = detail['spearman_rho'].abs().ge(min_abs_rho)
    detail['qualifies'] = detail['is_significant'] & detail['is_strong']

    summary_rows = []
    grouping_columns = [
        'target_column',
        'target_value',
        'counterpart_column',
        'counterpart_value',
        'feature',
    ]

    for keys, group in detail.groupby(grouping_columns, dropna=False):
        rho = pd.to_numeric(group['spearman_rho'], errors='coerce').dropna()
        if rho.empty:
            continue

        n_positive = int((rho > 0).sum())
        n_negative = int((rho < 0).sum())
        n_samples = int(rho.size)
        fraction_positive = n_positive / n_samples
        fraction_negative = n_negative / n_samples
        fraction_significant = float(group['is_significant'].mean())
        fraction_strong = float(group['is_strong'].mean())

        if fraction_positive >= majority_threshold:
            majority_direction = 'increases_toward_medulla'
        elif fraction_negative >= majority_threshold:
            majority_direction = 'decreases_toward_medulla'
        else:
            majority_direction = 'mixed_or_discordant'

        qualifies = (
            fraction_significant >= majority_threshold
            and fraction_strong >= majority_threshold
            and majority_direction != 'mixed_or_discordant'
        )

        key_values = dict(zip(grouping_columns, keys))
        summary_rows.append({
            **key_values,
            'n_samples': n_samples,
            'mean_spearman_rho': float(rho.mean()),
            'mean_absolute_spearman_rho': float(rho.abs().mean()),
            'fraction_positive': fraction_positive,
            'fraction_negative': fraction_negative,
            'fraction_significant': fraction_significant,
            'fraction_strong': fraction_strong,
            'direction_concordance': max(fraction_positive, fraction_negative),
            'majority_direction': majority_direction,
            'qualifies': qualifies,
            'chemical_tag': classify_chemical_feature(str(keys[-1])),
        })

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values(
            [
                'target_column',
                'target_value',
                'counterpart_column',
                'counterpart_value',
                'mean_absolute_spearman_rho',
            ],
            ascending=[True, True, True, True, False],
            na_position='last',
        ).reset_index(drop=True)

    deviating = detail[
        ~detail['qualifies']
        | (detail['monotonic_direction'] == 'no_monotonic_trend')
    ].copy()

    sort_columns = [
        'target_column',
        'target_value',
        'counterpart_column',
        'counterpart_value',
        'feature',
        'Sample_ID',
    ]
    detail = detail.sort_values(sort_columns, na_position='last').reset_index(drop=True)
    deviating = deviating.sort_values(
        sort_columns,
        na_position='last',
    ).reset_index(drop=True)

    return summary, detail, deviating


def _bh_fdr(values: np.ndarray) -> np.ndarray:
    """Return Benjamini-Hochberg adjusted p-values in original order."""
    values = np.asarray(values, dtype=float)
    q = np.full(values.shape, np.nan, dtype=float)
    valid = np.isfinite(values)
    if not valid.any():
        return q

    valid_indices = np.flatnonzero(valid)
    p = values[valid]
    order = np.argsort(p)
    ranked = p[order]
    m = len(ranked)
    adjusted = ranked * m / np.arange(1, m + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0.0, 1.0)

    q_valid = np.empty(m, dtype=float)
    q_valid[order] = adjusted
    q[valid_indices] = q_valid
    return q


def generic_ftu_trajectory_screen(
    df: pd.DataFrame,
    target_ftus: Union[str, List[str]],
    *,
    counterpart_ftus: Optional[Union[str, List[str]]] = None,
    sample_filter: Optional[Union[str, List[str]]] = None,
    metric_pattern: Optional[Union[str, List[str]]] = None,
    feature_cols: Optional[List[str]] = None,
    min_target_instances: int = 4,
    min_counterpart_instances: int = 10,
    min_cells_per_instance: int = 1,
    alpha: float = 0.05,
    min_abs_target_rho: float = 0.30,
    min_abs_counterpart_rho: float = 0.30,
    min_abs_delta_rho: float = 0.30,
    stratify_by_sample: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Screen physical FTU-instance medians for target-versus-general spatial trends.

    When ``stratify_by_sample=True`` (default) and multiple biological samples are
    present, spatial coordinates are NEVER pooled across samples. Instead, target
    trajectories and counterpart contrasts are calculated within each sample
    independently, then combined across replicates using sample-size-weighted
    meta-statistics (Stouffer's meta-Z and weighted effect sizes) with replicate
    concordance gating. Single-sample features (e.g. Redox) are preserved and
    evaluated on their measured sample.

    When ``stratify_by_sample=False``, FTU instances are pooled directly across
    samples.

    Returns ``(strong_distinct, trajectory_detail, profile, ftu_instance_df)``.
    """
    required = {'FTU', 'FTU instance', 'Sample_ID', 'spatial_cm_coordinate'}
    missing = sorted(required.difference(df.columns))
    if missing:
        raise ValueError(f"Missing required FTU trajectory columns: {missing}")
    if not 0 < alpha <= 1:
        raise ValueError("alpha must be in (0, 1]")

    def as_list(value):
        return [value] if isinstance(value, str) else list(value)

    target_ftus = as_list(target_ftus)
    counterpart_ftus = (
        as_list(counterpart_ftus) if counterpart_ftus is not None else None
    )

    clean_df = df[
        df['FTU'].replace(r'^\s*$', np.nan, regex=True).notna()
    ].copy()
    if sample_filter is not None:
        samples = as_list(sample_filter)
        clean_df = clean_df[clean_df['Sample_ID'].isin(samples)].copy()
    if clean_df.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    excluded = {
        'ROI_Number', 'ROI_instance', 'Centroid_X', 'Centroid_Y', 'Area_px',
        'Image_Width', 'Image_Height', 'pixel_size_um',
        'lateral_disp_to_spine_px', 'lateral_disp_to_spine_um',
        'Anatomical_Tier', 'distance_to_cortex_px', 'distance_to_cortex_um',
        'spatial_cm_coordinate', 'FTU', 'FTU instance', 'Sample_ID',
    }
    if feature_cols is None:
        feature_cols = [
            c for c in clean_df.select_dtypes(include=[np.number]).columns
            if c not in excluded
        ]
    else:
        feature_cols = [c for c in feature_cols if c in clean_df.columns]

    if metric_pattern is not None:
        patterns = as_list(metric_pattern)
        feature_cols = [
            c for c in feature_cols
            if any(re.search(str(pattern), c, flags=re.IGNORECASE) for pattern in patterns)
        ]
    if not feature_cols:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    group_keys = ['Sample_ID', 'FTU', 'FTU instance']
    aggregate_cols = feature_cols + ['spatial_cm_coordinate']
    ftu_instance_df = clean_df.groupby(
        group_keys,
        dropna=False,
    )[aggregate_cols].median().reset_index()

    instance_counts = (
        clean_df.groupby(group_keys, dropna=False)
        .size()
        .rename('n_cells')
        .reset_index()
    )
    ftu_instance_df = ftu_instance_df.merge(
        instance_counts,
        on=group_keys,
        how='left',
        validate='one_to_one',
    )
    ftu_instance_df = ftu_instance_df[
        ftu_instance_df['n_cells'].ge(min_cells_per_instance)
    ].copy()

    all_records = []
    for target_ftu in target_ftus:
        target_mask = ftu_instance_df['FTU'].astype(str).eq(str(target_ftu))
        if counterpart_ftus is None:
            counterpart_mask = ~target_mask
        else:
            counterpart_mask = ftu_instance_df['FTU'].astype(
                str
            ).isin([str(v) for v in counterpart_ftus])

        unique_samples = [
            s for s in ftu_instance_df['Sample_ID'].dropna().unique()
        ]
        is_stratified = stratify_by_sample and len(unique_samples) > 1

        records = []
        if is_stratified:
            for feature in feature_cols:
                sample_stats = {}
                for s_id in unique_samples:
                    s_idx = ftu_instance_df['Sample_ID'].astype(str).eq(str(s_id))
                    t_idx = s_idx & target_mask
                    c_idx = s_idx & counterpart_mask

                    target = ftu_instance_df.loc[t_idx, [
                        'spatial_cm_coordinate', feature,
                    ]].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
                    target_valid = np.isfinite(target).all(axis=1)
                    target = target[target_valid]

                    counterpart = ftu_instance_df.loc[c_idx, [
                        'spatial_cm_coordinate', feature,
                    ]].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
                    counterpart_valid = np.isfinite(counterpart).all(axis=1)
                    counterpart = counterpart[counterpart_valid]

                    n_target = len(target)
                    n_counterpart = len(counterpart)
                    if n_target < min_target_instances or n_counterpart < min_counterpart_instances:
                        continue
                    if np.std(target[:, 1]) < 1e-12 or np.std(counterpart[:, 1]) < 1e-12:
                        continue

                    rho_target, p_target = stats.spearmanr(target[:, 0], target[:, 1])
                    rho_counterpart, p_counterpart = stats.spearmanr(
                        counterpart[:, 0],
                        counterpart[:, 1],
                    )
                    if not np.isfinite(rho_target) or not np.isfinite(rho_counterpart):
                        continue

                    z_target = np.arctanh(np.clip(rho_target, -0.9999, 0.9999))
                    z_counterpart = np.arctanh(np.clip(rho_counterpart, -0.9999, 0.9999))
                    se_diff = np.sqrt(
                        1.0 / max(n_target - 3, 1)
                        + 1.0 / max(n_counterpart - 3, 1)
                    )
                    z_diff = (z_target - z_counterpart) / se_diff
                    p_diff = 2.0 * (1.0 - stats.norm.cdf(abs(z_diff)))

                    sample_stats[s_id] = {
                        'n_target': n_target,
                        'n_counterpart': n_counterpart,
                        'rho_target': float(rho_target),
                        'p_target': float(p_target),
                        'rho_counterpart': float(rho_counterpart),
                        'p_counterpart': float(p_counterpart),
                        'delta_rho': float(rho_target - rho_counterpart),
                        'z_diff': float(z_diff),
                        'p_diff': float(p_diff),
                    }

                if not sample_stats:
                    continue

                if len(sample_stats) >= 2:
                    weights = [
                        np.sqrt(max(v['n_target'] - 3, 1))
                        for v in sample_stats.values()
                    ]
                    sum_w = sum(weights)
                    rhos_t = [v['rho_target'] for v in sample_stats.values()]
                    rhos_c = [v['rho_counterpart'] for v in sample_stats.values()]
                    deltas = [v['delta_rho'] for v in sample_stats.values()]

                    mean_rho_t = sum(w * r for w, r in zip(weights, rhos_t)) / sum_w
                    mean_rho_c = sum(w * r for w, r in zip(weights, rhos_c)) / sum_w
                    mean_delta = sum(w * d for w, d in zip(weights, deltas)) / sum_w

                    z_t_meta = sum(
                        w * stats.norm.ppf(1.0 - max(v['p_target'], 1e-15) / 2.0) * np.sign(v['rho_target'])
                        for w, v in zip(weights, sample_stats.values())
                    ) / np.sqrt(sum(w**2 for w in weights))
                    p_t_meta = 2.0 * (1.0 - stats.norm.cdf(abs(z_t_meta)))

                    z_c_meta = sum(
                        w * stats.norm.ppf(1.0 - max(v['p_counterpart'], 1e-15) / 2.0) * np.sign(v['rho_counterpart'])
                        for w, v in zip(weights, sample_stats.values())
                    ) / np.sqrt(sum(w**2 for w in weights))
                    p_c_meta = 2.0 * (1.0 - stats.norm.cdf(abs(z_c_meta)))

                    z_diff_meta = sum(
                        w * v['z_diff']
                        for w, v in zip(weights, sample_stats.values())
                    ) / np.sqrt(sum(w**2 for w in weights))
                    p_diff_meta = 2.0 * (1.0 - stats.norm.cdf(abs(z_diff_meta)))

                    is_concordant = all(r > 0 for r in rhos_t) or all(r < 0 for r in rhos_t)
                    presence = 'replicated_across_samples'
                else:
                    s_id, v = next(iter(sample_stats.items()))
                    mean_rho_t = v['rho_target']
                    mean_rho_c = v['rho_counterpart']
                    mean_delta = v['delta_rho']
                    p_t_meta = v['p_target']
                    p_c_meta = v['p_counterpart']
                    z_diff_meta = v['z_diff']
                    p_diff_meta = v['p_diff']
                    is_concordant = True
                    presence = f'{s_id}_only'

                tot_n_target = sum(v['n_target'] for v in sample_stats.values())
                tot_n_counterpart = sum(v['n_counterpart'] for v in sample_stats.values())

                if mean_rho_t * mean_rho_c < 0:
                    category = 'opposite_trend'
                elif abs(mean_rho_t) > abs(mean_rho_c):
                    category = 'target_enriched'
                elif abs(mean_rho_c) > abs(mean_rho_t):
                    category = 'counterpart_enriched'
                else:
                    category = 'shared_or_weak'

                rec = {
                    'target_ftu': target_ftu,
                    'feature': feature,
                    'n_target_instances': tot_n_target,
                    'n_counterpart_instances': tot_n_counterpart,
                    'rho_target': float(mean_rho_t),
                    'p_target': float(p_t_meta),
                    'rho_counterpart': float(mean_rho_c),
                    'p_counterpart': float(p_c_meta),
                    'delta_rho': float(mean_delta),
                    'z_diff': float(z_diff_meta),
                    'p_diff_specificity': float(p_diff_meta),
                    'category': category,
                    'is_concordant': is_concordant,
                    'sample_presence': presence,
                    'n_samples_evaluated': len(sample_stats),
                }
                for s_id, v in sample_stats.items():
                    rec[f'rho_target_{s_id}'] = v['rho_target']
                    rec[f'p_target_{s_id}'] = v['p_target']
                    rec[f'delta_rho_{s_id}'] = v['delta_rho']
                records.append(rec)
        else:
            for feature in feature_cols:
                target = ftu_instance_df.loc[target_mask, [
                    'spatial_cm_coordinate', feature,
                ]].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
                target_valid = np.isfinite(target).all(axis=1)
                target = target[target_valid]

                counterpart = ftu_instance_df.loc[counterpart_mask, [
                    'spatial_cm_coordinate', feature,
                ]].apply(pd.to_numeric, errors='coerce').to_numpy(dtype=float)
                counterpart_valid = np.isfinite(counterpart).all(axis=1)
                counterpart = counterpart[counterpart_valid]

                n_target = len(target)
                n_counterpart = len(counterpart)
                if n_target < min_target_instances or n_counterpart < min_counterpart_instances:
                    continue
                if np.std(target[:, 1]) < 1e-12 or np.std(counterpart[:, 1]) < 1e-12:
                    continue

                rho_target, p_target = stats.spearmanr(target[:, 0], target[:, 1])
                rho_counterpart, p_counterpart = stats.spearmanr(
                    counterpart[:, 0],
                    counterpart[:, 1],
                )
                if not np.isfinite(rho_target) or not np.isfinite(rho_counterpart):
                    continue

                z_target = np.arctanh(np.clip(rho_target, -0.9999, 0.9999))
                z_counterpart = np.arctanh(np.clip(rho_counterpart, -0.9999, 0.9999))
                se_diff = np.sqrt(
                    1.0 / max(n_target - 3, 1)
                    + 1.0 / max(n_counterpart - 3, 1)
                )
                z_diff = (z_target - z_counterpart) / se_diff
                p_diff = 2.0 * (1.0 - stats.norm.cdf(abs(z_diff)))

                delta_rho = rho_target - rho_counterpart
                if rho_target * rho_counterpart < 0:
                    category = 'opposite_trend'
                elif abs(rho_target) > abs(rho_counterpart):
                    category = 'target_enriched'
                elif abs(rho_counterpart) > abs(rho_target):
                    category = 'counterpart_enriched'
                else:
                    category = 'shared_or_weak'

                records.append({
                    'target_ftu': target_ftu,
                    'feature': feature,
                    'n_target_instances': n_target,
                    'n_counterpart_instances': n_counterpart,
                    'rho_target': float(rho_target),
                    'p_target': float(p_target),
                    'rho_counterpart': float(rho_counterpart),
                    'p_counterpart': float(p_counterpart),
                    'delta_rho': float(delta_rho),
                    'z_diff': float(z_diff),
                    'p_diff_specificity': float(p_diff),
                    'category': category,
                })

        if not records:
            continue

        detail = pd.DataFrame(records)
        detail['q_fdr_target'] = _bh_fdr(
            detail['p_target'].to_numpy(dtype=float)
        )
        detail['q_fdr_counterpart'] = _bh_fdr(
            detail['p_counterpart'].to_numpy(dtype=float)
        )
        detail['q_fdr_specificity'] = _bh_fdr(
            detail['p_diff_specificity'].to_numpy(dtype=float)
        )
        detail['target_is_significant'] = (
            detail['q_fdr_target'].lt(alpha)
        )
        detail['counterpart_is_significant'] = (
            detail['q_fdr_counterpart'].lt(alpha)
        )
        detail['specificity_is_significant'] = (
            detail['q_fdr_specificity'].lt(alpha)
        )
        detail['target_is_strong'] = (
            detail['rho_target'].abs().ge(min_abs_target_rho)
        )
        detail['counterpart_is_strong'] = (
            detail['rho_counterpart'].abs().ge(min_abs_counterpart_rho)
        )
        detail['delta_is_strong'] = (
            detail['delta_rho'].abs().ge(min_abs_delta_rho)
        )
        detail['strong_distinct'] = (
            detail['target_is_significant']
            & detail['specificity_is_significant']
            & detail['target_is_strong']
            & detail['delta_is_strong']
        )
        if 'is_concordant' in detail.columns:
            detail['strong_distinct'] &= detail['is_concordant']
        all_records.append(detail)

    if not all_records:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame(), ftu_instance_df

    trajectory_detail = pd.concat(all_records, ignore_index=True)
    strong_distinct = trajectory_detail[
        trajectory_detail['strong_distinct']
    ].sort_values(
        ['target_ftu', 'q_fdr_specificity', 'q_fdr_target'],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    profile = trajectory_detail.groupby(
        ['target_ftu', 'category'],
        dropna=False,
    ).size().rename('n_features').reset_index()
    profile['n_strong_distinct'] = profile.apply(
        lambda row: int(
            (
                (trajectory_detail['target_ftu'] == row['target_ftu'])
                & (trajectory_detail['category'] == row['category'])
                & trajectory_detail['strong_distinct']
            ).sum()
        ),
        axis=1,
    )
    profile = profile.sort_values(
        ['target_ftu', 'n_features'],
        ascending=[True, False],
    ).reset_index(drop=True)

    return strong_distinct, trajectory_detail, profile, ftu_instance_df


def plot_ftu_target_vs_general(
    ftu_instance_df: pd.DataFrame,
    target_ftu: str,
    feature: str,
    *,
    counterpart_ftus: Optional[Union[str, List[str]]] = None,
    ax=None,
):
    """Plot pooled FTU-instance medians for a target FTU versus general trend."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))

    target_mask = ftu_instance_df['FTU'].astype(str).eq(str(target_ftu))
    if counterpart_ftus is None:
        counterpart_mask = ~target_mask
        general_label = 'General/other FTUs'
    else:
        counterparts = (
            [counterpart_ftus]
            if isinstance(counterpart_ftus, str)
            else list(counterpart_ftus)
        )
        counterpart_mask = ftu_instance_df['FTU'].astype(str).isin(
            [str(v) for v in counterparts]
        )
        general_label = 'Selected counterpart FTUs'

    groups = [
        (target_mask, str(target_ftu), '#d62728'),
        (counterpart_mask, general_label, '#4c78a8'),
    ]
    for mask, label, color in groups:
        sub = ftu_instance_df.loc[
            mask,
            ['spatial_cm_coordinate', feature, 'Sample_ID'],
        ].apply(pd.to_numeric, errors='coerce')
        sub = sub[
            sub['spatial_cm_coordinate'].notna()
            & sub[feature].notna()
        ]
        if sub.empty:
            continue

        ax.scatter(
            sub['spatial_cm_coordinate'],
            sub[feature],
            s=24,
            alpha=0.55,
            color=color,
            label=label,
            edgecolor='white',
            linewidth=0.3,
        )
        if len(sub) >= 2:
            order = np.argsort(sub['spatial_cm_coordinate'])
            x = sub['spatial_cm_coordinate'].to_numpy()[order]
            y = sub[feature].to_numpy()[order]
            if len(np.unique(x)) >= 2:
                coefficients = np.polyfit(x, y, 1)
                grid = np.linspace(x.min(), x.max(), 100)
                ax.plot(
                    grid,
                    np.polyval(coefficients, grid),
                    color=color,
                    linewidth=2.2,
                )

    ax.set_xlabel('Observed spatial CM coordinate')
    ax.set_ylabel(feature)
    ax.set_title(f'{feature}: {target_ftu} vs general FTU trend')
    ax.legend(frameon=False)
    ax.text(
        0.02,
        0.02,
        'Pooled observed FTU-instance medians; not kidney-level inference',
        transform=ax.transAxes,
        fontsize=8,
        color='#555555',
    )
    return ax


def screen_ftu_trajectory(
    df: pd.DataFrame,
    target: str = "Glom",
    sample_filter: Optional[Union[str, List[str]]] = None,
    include_counterparts: bool = False,
    counterpart_ftus: Optional[Union[str, List[str]]] = None,
    match_counterparts: str = "coordinate_bounds",
    tier_col: str = "Anatomical_Tier",
    min_instances: int = 4,
    coord_col: str = "spatial_cm_coordinate",
    return_per_sample: bool = False,
) -> Union[pd.DataFrame, Tuple[pd.DataFrame, Dict[str, pd.DataFrame]]]:
    """
    Universal FTU Spatial Trajectory Engine.

    Handles both:
      1. Assay 1 (AF FTU Masks / ROIs): pre-segmented ROIs (identified by 'Label').
      2. Assay 2 (CODEX Single Cells / FTU Instances): segmented single cells
         (automatically aggregated to FTU-instance medians).

    Supports:
      - Single-sample evaluation: pass sample_filter='S21-K21_198_3' to screen a single
        replicate (preserving single-sample features like Redox).
      - Multi-sample concordance: pass sample_filter=None to evaluate all samples
        independently (without coordinate pooling), computing replicate direction
        concordance, per-sample BH-FDR adjustments, and sample-weighted meta-statistics (Stouffer's meta-Z).
      - Optional counterpart contrast: include_counterparts=False by default to keep
        focus strictly on the target FTU trajectory.
      - match_counterparts: 'coordinate_bounds' (default, matches target continuous depth interval),
        'tier' (matches target anatomical tiers), 'both' (intersection), or 'none' (whole tissue).
      - Tracks observation counts for both instances/segments and constituent single cells.
      - return_per_sample: if True, returns a tuple of (concordance_df, per_sample_dfs_dict).

    Returns
    -------
    pd.DataFrame or (pd.DataFrame, Dict[str, pd.DataFrame])
        Ranked trajectory results with effect sizes, p-values, BH-FDR q-values,
        sample size counts, and per-sample evaluations.
    """
    # 1. Detect assay type: Single-cell CODEX vs Pre-segmented AF ROIs
    has_instance = 'FTU instance' in df.columns and 'FTU' in df.columns
    target_col = 'FTU' if has_instance else 'Label'

    if target_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{target_col}' column.")
    if coord_col not in df.columns:
        raise ValueError(f"DataFrame must contain '{coord_col}' column.")

    clean_df = df[df[target_col].replace(r'^\s*$', np.nan, regex=True).notna()].copy()
    if sample_filter is not None:
        samples = [sample_filter] if isinstance(sample_filter, str) else list(sample_filter)
        clean_df = clean_df[clean_df['Sample_ID'].isin(samples)].copy()

    if clean_df.empty:
        return pd.DataFrame()

    group_keys = (
        ['Sample_ID', target_col, 'FTU instance']
        if has_instance
        else ['Sample_ID', target_col]
    )
    cols_to_exclude = [
        'ROI_Number', 'ROI_instance', 'Centroid_X', 'Centroid_Y', 'Area_px',
        'Image_Width', 'Image_Height', 'pixel_size_um',
        'lateral_disp_to_spine_px', 'lateral_disp_to_spine_um',
        'Anatomical_Tier', 'distance_to_cortex_px', 'distance_to_cortex_um',
        coord_col
    ] + group_keys

    feature_cols = [
        c for c in clean_df.select_dtypes(include=[np.number]).columns
        if c not in cols_to_exclude
    ]

    # Aggregate single cells to FTU instances if Assay 2
    if has_instance:
        cols_to_agg = feature_cols + [coord_col]
        inst_df = clean_df.groupby(group_keys)[cols_to_agg].median().reset_index()
        cell_counts = clean_df.groupby(group_keys).size().rename('n_cells').reset_index()
        inst_df = pd.merge(inst_df, cell_counts, on=group_keys, how='left')
        if tier_col in clean_df.columns:
            tier_agg = clean_df.groupby(group_keys)[tier_col].agg(
                lambda s: s.mode()[0] if not s.empty else s.iloc[0]
            ).reset_index()
            inst_df[tier_col] = tier_agg[tier_col]
    else:
        inst_df = clean_df.copy()
        inst_df['n_cells'] = 1

    unique_samples = [s for s in inst_df['Sample_ID'].dropna().unique()]

    # Helper for counterpart spatial domain matching
    mode_norm = str(match_counterparts).lower().strip() if match_counterparts else "none"

    # -------------------------------------------------------------------------
    # CASE 1: Single Sample Inspection
    # -------------------------------------------------------------------------
    if len(unique_samples) == 1:
        s_id = unique_samples[0]
        s_df = inst_df
        t_mask = s_df[target_col].astype(str).eq(str(target))
        if counterpart_ftus is None:
            c_base_mask = ~t_mask
        else:
            c_parts = [counterpart_ftus] if isinstance(counterpart_ftus, str) else list(counterpart_ftus)
            c_base_mask = s_df[target_col].astype(str).isin([str(v) for v in c_parts])

        t_coords_all = np.asarray(s_df.loc[t_mask, coord_col], dtype=np.float64)
        valid_t = np.isfinite(t_coords_all)
        if valid_t.sum() > 0:
            t_min = float(np.min(t_coords_all[valid_t]))
            t_max = float(np.max(t_coords_all[valid_t]))
        else:
            t_min, t_max = -np.inf, np.inf

        if mode_norm in ("coordinate_bounds", "coords", "coord", "both") and np.isfinite(t_min) and np.isfinite(t_max):
            c_bounds_filter = (s_df[coord_col] >= t_min) & (s_df[coord_col] <= t_max)
        else:
            c_bounds_filter = pd.Series(True, index=s_df.index)

        if mode_norm in ("tier", "tiers", "anatomical_tier", "both") and tier_col in s_df.columns:
            t_tiers = s_df.loc[t_mask, tier_col].dropna().unique()
            c_tier_filter = s_df[tier_col].isin(t_tiers)
        else:
            c_tier_filter = pd.Series(True, index=s_df.index)

        c_mask = c_base_mask & c_bounds_filter & c_tier_filter

        records = []
        for feat in feature_cols:
            x_t = np.asarray(s_df.loc[t_mask, coord_col], dtype=np.float64)
            y_t = np.asarray(s_df.loc[t_mask, feat], dtype=np.float64)
            m_t = np.isfinite(x_t) & np.isfinite(y_t)
            n_t = int(m_t.sum())

            if n_t < min_instances or np.std(y_t[m_t]) < 1e-12:
                continue

            r, p = stats.spearmanr(x_t[m_t], y_t[m_t])
            if not np.isfinite(r):
                continue

            t_sub_idx = s_df[t_mask].index[m_t]
            n_t_cells = int(s_df.loc[t_sub_idx, 'n_cells'].sum()) if 'n_cells' in s_df.columns else n_t

            rec = {
                'feature': feat,
                'Sample_ID': s_id,
                'target': str(target),
                'n_target_instances': n_t,
                'n_target_cells': n_t_cells,
                'n_instances': n_t,
                'spearman_rho': float(r),
                'p_value': float(p),
                'direction': (
                    'increases_toward_medulla'
                    if r > 0
                    else 'decreases_toward_medulla'
                ),
            }

            if include_counterparts:
                x_c = np.asarray(s_df.loc[c_mask, coord_col], dtype=np.float64)
                y_c = np.asarray(s_df.loc[c_mask, feat], dtype=np.float64)
                m_c = np.isfinite(x_c) & np.isfinite(y_c)
                n_c = int(m_c.sum())
                if n_c >= min_instances and np.std(y_c[m_c]) >= 1e-12:
                    r_c, p_c = stats.spearmanr(x_c[m_c], y_c[m_c])
                    z_t = np.arctanh(np.clip(r, -0.9999, 0.9999))
                    z_c = np.arctanh(np.clip(r_c, -0.9999, 0.9999))
                    se = np.sqrt(1.0 / max(n_t - 3, 1) + 1.0 / max(n_c - 3, 1))
                    z_diff = (z_t - z_c) / se
                    p_diff = 2.0 * (1.0 - stats.norm.cdf(abs(z_diff)))

                    # Non-parametric Cliff's delta between target and counterpart abundance
                    u_stat, _ = stats.mannwhitneyu(y_t[m_t], y_c[m_c], alternative='two-sided')
                    cliffs_d = (2.0 * u_stat) / (n_t * n_c) - 1.0

                    c_sub_idx = s_df[c_mask].index[m_c]
                    n_c_cells = int(s_df.loc[c_sub_idx, 'n_cells'].sum()) if 'n_cells' in s_df.columns else n_c

                    rec['n_counterpart_instances'] = n_c
                    rec['n_counterpart_cells'] = n_c_cells
                    rec['counterpart_spatial_mode'] = match_counterparts
                    rec['rho_counterpart'] = float(r_c)
                    rec['pval_counterpart'] = float(p_c)
                    rec['delta_rho'] = float(r - r_c)
                    rec['z_diff'] = float(z_diff)
                    rec['cliffs_delta_abundance'] = float(cliffs_d)
                    rec['p_specificity'] = float(p_diff)

            records.append(rec)

        res_df = pd.DataFrame(records)
        if not res_df.empty:
            res_df['q_fdr_bh'] = _bh_fdr(res_df['p_value'].to_numpy(dtype=float))
            if include_counterparts and 'p_specificity' in res_df.columns:
                res_df['q_fdr_specificity'] = _bh_fdr(res_df['p_specificity'].to_numpy(dtype=float))
            res_df = res_df.sort_values(by='p_value', ascending=True).reset_index(drop=True)
            if return_per_sample:
                return res_df, {s_id: res_df}
            return res_df
        if return_per_sample:
            return res_df, {s_id: res_df}
        return res_df

    # -------------------------------------------------------------------------
    # CASE 2: Multi-Sample Evaluation with Concordance & Meta-Analysis
    # -------------------------------------------------------------------------
    sample_stats = {}
    for s_id in unique_samples:
        s_df = inst_df[inst_df['Sample_ID'] == s_id]
        t_mask = s_df[target_col].astype(str).eq(str(target))
        if counterpart_ftus is None:
            c_base_mask = ~t_mask
        else:
            c_parts = [counterpart_ftus] if isinstance(counterpart_ftus, str) else list(counterpart_ftus)
            c_base_mask = s_df[target_col].astype(str).isin([str(v) for v in c_parts])

        t_coords_all = np.asarray(s_df.loc[t_mask, coord_col], dtype=np.float64)
        valid_t = np.isfinite(t_coords_all)
        if valid_t.sum() > 0:
            t_min = float(np.min(t_coords_all[valid_t]))
            t_max = float(np.max(t_coords_all[valid_t]))
        else:
            t_min, t_max = -np.inf, np.inf

        if mode_norm in ("coordinate_bounds", "coords", "coord", "both") and np.isfinite(t_min) and np.isfinite(t_max):
            c_bounds_filter = (s_df[coord_col] >= t_min) & (s_df[coord_col] <= t_max)
        else:
            c_bounds_filter = pd.Series(True, index=s_df.index)

        if mode_norm in ("tier", "tiers", "anatomical_tier", "both") and tier_col in s_df.columns:
            t_tiers = s_df.loc[t_mask, tier_col].dropna().unique()
            c_tier_filter = s_df[tier_col].isin(t_tiers)
        else:
            c_tier_filter = pd.Series(True, index=s_df.index)

        c_mask = c_base_mask & c_bounds_filter & c_tier_filter

        s_records = {}
        for feat in feature_cols:
            x_t = np.asarray(s_df.loc[t_mask, coord_col], dtype=np.float64)
            y_t = np.asarray(s_df.loc[t_mask, feat], dtype=np.float64)
            m_t = np.isfinite(x_t) & np.isfinite(y_t)
            n_t = int(m_t.sum())

            if n_t < min_instances or np.std(y_t[m_t]) < 1e-12:
                continue

            r, p = stats.spearmanr(x_t[m_t], y_t[m_t])
            if not np.isfinite(r):
                continue

            t_sub_idx = s_df[t_mask].index[m_t]
            n_t_cells = int(s_df.loc[t_sub_idx, 'n_cells'].sum()) if 'n_cells' in s_df.columns else n_t

            s_entry = {
                'n': n_t,
                'n_cells': n_t_cells,
                'rho': float(r),
                'pval': float(p),
            }

            if include_counterparts:
                x_c = np.asarray(s_df.loc[c_mask, coord_col], dtype=np.float64)
                y_c = np.asarray(s_df.loc[c_mask, feat], dtype=np.float64)
                m_c = np.isfinite(x_c) & np.isfinite(y_c)
                n_c = int(m_c.sum())
                if n_c >= min_instances and np.std(y_c[m_c]) >= 1e-12:
                    r_c, p_c = stats.spearmanr(x_c[m_c], y_c[m_c])
                    z_t = np.arctanh(np.clip(r, -0.9999, 0.9999))
                    z_c = np.arctanh(np.clip(r_c, -0.9999, 0.9999))
                    se = np.sqrt(1.0 / max(n_t - 3, 1) + 1.0 / max(n_c - 3, 1))
                    z_diff = (z_t - z_c) / se
                    p_diff = 2.0 * (1.0 - stats.norm.cdf(abs(z_diff)))

                    # Non-parametric Cliff's delta between target and counterpart abundance
                    u_stat, _ = stats.mannwhitneyu(y_t[m_t], y_c[m_c], alternative='two-sided')
                    cliffs_d = (2.0 * u_stat) / (n_t * n_c) - 1.0

                    c_sub_idx = s_df[c_mask].index[m_c]
                    n_c_cells = int(s_df.loc[c_sub_idx, 'n_cells'].sum()) if 'n_cells' in s_df.columns else n_c

                    s_entry['n_c'] = n_c
                    s_entry['n_c_cells'] = n_c_cells
                    s_entry['rho_c'] = float(r_c)
                    s_entry['pval_c'] = float(p_c)
                    s_entry['delta_rho'] = float(r - r_c)
                    s_entry['z_diff'] = float(z_diff)
                    s_entry['p_diff'] = float(p_diff)
                    s_entry['cliffs_d'] = float(cliffs_d)

            s_records[feat] = s_entry

        # Compute per-sample FDR adjustment across tested features within sample
        feats_s = list(s_records.keys())
        pvals_s = [s_records[f]['pval'] for f in feats_s]
        if pvals_s:
            qvals_s = _bh_fdr(np.asarray(pvals_s, dtype=float))
            for f, q in zip(feats_s, qvals_s):
                s_records[f]['qval'] = float(q)
                s_records[f]['direction'] = (
                    'increases_toward_medulla'
                    if s_records[f]['rho'] > 0
                    else 'decreases_toward_medulla'
                )

        sample_stats[s_id] = s_records

    all_feats = sorted(set().union(*(s.keys() for s in sample_stats.values())))
    combined_records = []

    for feat in all_feats:
        entries = {
            s: sample_stats[s][feat]
            for s in unique_samples
            if feat in sample_stats[s]
        }

        if len(entries) >= 2:
            rhos = [e['rho'] for e in entries.values()]
            weights = [np.sqrt(max(e['n'] - 3, 1)) for e in entries.values()]
            sum_w = sum(weights)
            mean_rho = sum(w * r for w, r in zip(weights, rhos)) / sum_w
            is_concordant = all(r > 0 for r in rhos) or all(r < 0 for r in rhos)

            # Stouffer sample-weighted meta-Z
            z_meta = sum(
                w * stats.norm.ppf(1.0 - max(e['pval'], 1e-15) / 2.0) * np.sign(e['rho'])
                for w, e in zip(weights, entries.values())
            ) / np.sqrt(sum(w**2 for w in weights))
            meta_p = 2.0 * (1.0 - stats.norm.cdf(abs(z_meta)))
            presence = 'both_samples' if len(entries) == len(unique_samples) else 'partial_samples'
        else:
            s_single, e = next(iter(entries.items()))
            mean_rho = e['rho']
            meta_p = e['pval']
            is_concordant = True
            presence = f'{s_single}_only'

        n_t_inst = sum(entries[s]['n'] for s in entries)
        n_t_cell = sum(entries[s].get('n_cells', entries[s]['n']) for s in entries)
        rec = {
            'feature': feat,
            'target': str(target),
            'n_target_instances': n_t_inst,
            'n_target_cells': n_t_cell,
            'total_target_instances': n_t_inst,
            'total_target_cells': n_t_cell,
            'mean_rho': mean_rho,
            'abs_mean_rho': abs(mean_rho),
            'direction': (
                'increases_toward_medulla'
                if mean_rho > 0
                else 'decreases_toward_medulla'
            ),
            'is_concordant': is_concordant,
            'meta_p_value': meta_p,
            'sample_presence': presence,
            'n_samples_evaluated': len(entries),
        }

        for s_id in unique_samples:
            if s_id in entries:
                rec[f'rho_{s_id}'] = entries[s_id]['rho']
                rec[f'pval_{s_id}'] = entries[s_id]['pval']
                rec[f'qval_{s_id}'] = entries[s_id].get('qval', np.nan)
                rec[f'n_target_{s_id}'] = entries[s_id]['n']
                rec[f'n_target_cells_{s_id}'] = entries[s_id].get('n_cells', entries[s_id]['n'])
                rec[f'n_{s_id}'] = entries[s_id]['n']
                rec[f'direction_{s_id}'] = entries[s_id].get('direction', '')
                if include_counterparts:
                    rec[f'rho_cp_{s_id}'] = entries[s_id].get('rho_c', np.nan)
                    rec[f'pval_cp_{s_id}'] = entries[s_id].get('pval_c', np.nan)
                    rec[f'delta_rho_{s_id}'] = entries[s_id].get('delta_rho', np.nan)
                    rec[f'z_diff_{s_id}'] = entries[s_id].get('z_diff', np.nan)
                    rec[f'cliffs_d_{s_id}'] = entries[s_id].get('cliffs_d', np.nan)
                    rec[f'n_cp_{s_id}'] = entries[s_id].get('n_c', 0)
                    rec[f'n_cp_cells_{s_id}'] = entries[s_id].get('n_c_cells', 0)
            else:
                rec[f'rho_{s_id}'] = np.nan
                rec[f'pval_{s_id}'] = np.nan
                rec[f'qval_{s_id}'] = np.nan
                rec[f'n_target_{s_id}'] = 0
                rec[f'n_target_cells_{s_id}'] = 0
                rec[f'n_{s_id}'] = 0
                rec[f'direction_{s_id}'] = 'not_measured'
                if include_counterparts:
                    rec[f'rho_cp_{s_id}'] = np.nan
                    rec[f'pval_cp_{s_id}'] = np.nan
                    rec[f'delta_rho_{s_id}'] = np.nan
                    rec[f'z_diff_{s_id}'] = np.nan
                    rec[f'cliffs_d_{s_id}'] = np.nan
                    rec[f'n_cp_{s_id}'] = 0
                    rec[f'n_cp_cells_{s_id}'] = 0

        if include_counterparts:
            # Meta-combine specificity if available
            c_entries = [e for e in entries.values() if 'z_diff' in e]
            if len(c_entries) >= 2:
                c_weights = [np.sqrt(max(e['n'] - 3, 1)) for e in c_entries]
                c_sum_w = sum(c_weights)
                mean_delta = sum(w * e['delta_rho'] for w, e in zip(c_weights, c_entries)) / c_sum_w
                median_delta = float(np.median([e['delta_rho'] for e in c_entries]))
                cp_mean = sum(w * e['rho_c'] for w, e in zip(c_weights, c_entries)) / c_sum_w
                cp_median = float(np.median([e['rho_c'] for e in c_entries]))
                median_cliff = float(np.median([e['cliffs_d'] for e in c_entries]))
                z_spec_meta = sum(w * e['z_diff'] for w, e in zip(c_weights, c_entries)) / np.sqrt(sum(w**2 for w in c_weights))
                p_spec_meta = 2.0 * (1.0 - stats.norm.cdf(abs(z_spec_meta)))
                n_cp_inst = sum(entries[s].get('n_c', 0) for s in entries if 'n_c' in entries[s])
                n_cp_cell = sum(entries[s].get('n_c_cells', 0) for s in entries if 'n_c_cells' in entries[s])
                rec['n_counterpart_instances'] = n_cp_inst
                rec['n_counterpart_cells'] = n_cp_cell
                rec['total_cp_instances'] = n_cp_inst
                rec['total_cp_cells'] = n_cp_cell
                rec['counterpart_spatial_mode'] = match_counterparts
                rec['cp_mean_rho'] = float(cp_mean)
                rec['cp_median_rho'] = float(cp_median)
                rec['median_delta_rho'] = float(median_delta)
                rec['mean_delta_rho'] = float(mean_delta)
                rec['median_cliffs_delta'] = float(median_cliff)
                rec['meta_z_specificity'] = float(z_spec_meta)
                rec['meta_p_specificity'] = p_spec_meta
            elif len(c_entries) == 1:
                e = c_entries[0]
                n_cp_inst = e.get('n_c', 0)
                n_cp_cell = e.get('n_c_cells', 0)
                rec['n_counterpart_instances'] = n_cp_inst
                rec['n_counterpart_cells'] = n_cp_cell
                rec['total_cp_instances'] = n_cp_inst
                rec['total_cp_cells'] = n_cp_cell
                rec['counterpart_spatial_mode'] = match_counterparts
                rec['cp_mean_rho'] = float(e['rho_c'])
                rec['cp_median_rho'] = float(e['rho_c'])
                rec['median_delta_rho'] = float(e['delta_rho'])
                rec['mean_delta_rho'] = float(e['delta_rho'])
                rec['median_cliffs_delta'] = float(e['cliffs_d'])
                rec['meta_z_specificity'] = float(e['z_diff'])
                rec['meta_p_specificity'] = float(e['p_diff'])

        combined_records.append(rec)

    comb_df = pd.DataFrame(combined_records)
    if not comb_df.empty:
        comb_df['meta_q_fdr_bh'] = _bh_fdr(comb_df['meta_p_value'].to_numpy(dtype=float))
        if include_counterparts and 'meta_p_specificity' in comb_df.columns:
            comb_df['meta_q_fdr_specificity'] = _bh_fdr(comb_df['meta_p_specificity'].to_numpy(dtype=float))
        comb_df = comb_df.sort_values(by='meta_p_value', ascending=True).reset_index(drop=True)

    if return_per_sample:
        per_sample_dfs = {}
        for s_id in unique_samples:
            s_rows = []
            for feat, e in sample_stats.get(s_id, {}).items():
                row = {
                    'feature': feat,
                    'target': str(target),
                    'Sample_ID': s_id,
                    'n_target_instances': e['n'],
                    'n_target_cells': e.get('n_cells', e['n']),
                    'n_instances': e['n'],
                    'spearman_rho': e['rho'],
                    'p_value': e['pval'],
                    'q_fdr_bh': e.get('qval', np.nan),
                    'direction': e.get('direction', 'increases_toward_medulla' if e['rho'] > 0 else 'decreases_toward_medulla'),
                }
                if include_counterparts and 'p_diff' in e:
                    row['n_counterpart_instances'] = e.get('n_c', np.nan)
                    row['n_counterpart_cells'] = e.get('n_c_cells', np.nan)
                    row['counterpart_spatial_mode'] = match_counterparts
                    row['rho_counterpart'] = e.get('rho_c', np.nan)
                    row['pval_counterpart'] = e.get('pval_c', np.nan)
                    row['delta_rho'] = e.get('delta_rho', np.nan)
                    row['z_diff'] = e.get('z_diff', np.nan)
                    row['cliffs_delta_abundance'] = e.get('cliffs_d', np.nan)
                    row['p_specificity'] = e.get('p_diff', np.nan)
                s_rows.append(row)
            s_tbl = pd.DataFrame(s_rows)
            if not s_tbl.empty:
                s_tbl = s_tbl.sort_values(by='p_value', ascending=True).reset_index(drop=True)
            per_sample_dfs[s_id] = s_tbl
        return comb_df, per_sample_dfs

    return comb_df


# ==============================================================================
# 5. VISUALIZATION MODULE (2D SPATIAL MAPS & 1D PROFILES)
# ==============================================================================

REGION_COLORS = {
    'outer cortex': '#2b83ba',
    'inner cortex': '#74add1',
    'outer stripe': '#fdae61',
    'inner stripe': '#f46d43',
    'inner medulla': '#d7191c'
}

def _smooth_1d_curve(
    x: np.ndarray,
    y: np.ndarray,
    n_points: int = 100,
    bandwidth: float = 0.04
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Evaluates a smooth localized Gaussian kernel smoother along the continuous axis.
    Returns: (eval_x, mean_y, stderr_y).
    """
    valid = np.isfinite(x) & np.isfinite(y)
    vx = x[valid]
    vy = y[valid]
    if len(vx) < 20:
        return np.empty(0), np.empty(0), np.empty(0)

    grid = np.linspace(0.01, 0.99, n_points)
    means = np.full(n_points, np.nan)
    stderrs = np.full(n_points, np.nan)

    for i, t in enumerate(grid):
        w = np.exp(-((vx - t) ** 2) / (2.0 * (bandwidth ** 2)))
        sum_w = float(w.sum())
        if sum_w > 1e-4:
            m = float(np.sum(w * vy) / sum_w)
            var = float(np.sum(w * ((vy - m) ** 2)) / sum_w)
            means[i] = m
            n_eff = (sum_w ** 2) / float(np.sum(w ** 2))
            stderrs[i] = float(np.sqrt(var / max(1.0, n_eff)))

    return grid, means, stderrs


def draw_tapered_gradient_spine(
    ax,
    centers_arr: np.ndarray,
    color: str = 'cyan',
    halo_color: str = 'black',
    min_lw: float = 1.2,
    max_lw: float = 5.5,
    n_subsegments: int = 100,
    zorder: int = 6
):
    """
    Draws a smooth tapered anatomical trajectory starting thin at Outer Cortex (min_lw)
    and smoothly thickening toward Inner Medulla (max_lw) with a high-contrast halo.
    No point markers, no stars, and no terminal arrows.
    """
    if len(centers_arr) < 2:
        return

    # Spline smoothing through regional centers of mass
    if len(centers_arr) >= 3:
        try:
            from scipy.interpolate import splprep, splev
            tck, u = splprep([centers_arr[:, 0], centers_arr[:, 1]], s=0, k=min(2, len(centers_arr) - 1))
            u_fine = np.linspace(0, 1, n_subsegments)
            interp_x, interp_y = splev(u_fine, tck)
        except Exception:
            diffs = np.diff(centers_arr, axis=0)
            dists = np.sqrt(np.sum(diffs ** 2, axis=1))
            cum_d = np.insert(np.cumsum(dists), 0, 0.0)
            t_samples = np.linspace(0, cum_d[-1], n_subsegments)
            interp_x = np.interp(t_samples, cum_d, centers_arr[:, 0])
            interp_y = np.interp(t_samples, cum_d, centers_arr[:, 1])
    else:
        diffs = np.diff(centers_arr, axis=0)
        dists = np.sqrt(np.sum(diffs ** 2, axis=1))
        cum_d = np.insert(np.cumsum(dists), 0, 0.0)
        t_samples = np.linspace(0, cum_d[-1], n_subsegments)
        interp_x = np.interp(t_samples, cum_d, centers_arr[:, 0])
        interp_y = np.interp(t_samples, cum_d, centers_arr[:, 1])

    # Draw micro-segments with smoothly expanding line width (thin -> thick)
    n_segs = len(interp_x) - 1
    for i in range(n_segs):
        frac = i / max(1, n_segs - 1)
        lw = min_lw + frac * (max_lw - min_lw)
        ax.plot(
            [interp_x[i], interp_x[i + 1]], [interp_y[i], interp_y[i + 1]],
            color=color, linewidth=lw, solid_capstyle='round', zorder=zorder,
            path_effects=[pe.Stroke(linewidth=lw + 2.5, foreground=halo_color), pe.Normal()]
        )


def save_standalone_colorbar(
    cmap: str,
    vmin: float,
    vmax: float,
    label: str,
    out_dir: Path,
    filename: str,
    orientation: str = 'vertical',
    figsize: Tuple[float, float] = (1.2, 4.5),
    fontsize: int = 10,
    save_svg: bool = True
):
    """
    Renders and saves an isolated, standalone colorbar on a transparent background
    for independent scaling and figure composition in Adobe Illustrator, Photoshop, or PowerPoint.
    """
    cbar_dir = out_dir / "colorbars"
    os.makedirs(cbar_dir, exist_ok=True)
    fig, ax = plt.subplots(figsize=figsize)
    norm = mcolors.Normalize(vmin=vmin, vmax=vmax)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=ax, orientation=orientation)
    cbar.set_label(label, fontsize=fontsize, labelpad=8)
    cbar.ax.tick_params(labelsize=fontsize - 1)

    png_path = cbar_dir / f"{filename}.png"
    plt.savefig(png_path, dpi=300, bbox_inches='tight', transparent=True)
    if save_svg:
        svg_path = cbar_dir / f"{filename}.svg"
        plt.savefig(svg_path, bbox_inches='tight', transparent=True)
    plt.close()
    print(f"Saved standalone colorbar: colorbars/{png_path.name}")


def save_standalone_backbone_legend(
    out_dir: Path,
    filename: str = "legend_canonical_regions_backbone",
    save_svg: bool = True
):
    """
    Renders an isolated, publication-grade standalone legend for the canonical regions
    and the tapered gradient spine, on a transparent background.
    """
    legend_dir = out_dir / "legends"
    os.makedirs(legend_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(3.5, 3.2))
    patches = []
    labels = []

    for reg_name in CANONICAL_REGION_ORDER:
        color = CANONICAL_REGION_COLORS.get(reg_name, '#999999')
        patch = mpatches.Patch(facecolor=color, edgecolor='none', label=reg_name.title())
        patches.append(patch)
        labels.append(reg_name.title())

    # Add representation of the continuous spline
    spline_line = plt.Line2D([0], [0], color='black', linewidth=3.5, label='Cortico-Medullary Spine')
    patches.append(spline_line)
    labels.append('Cortico-Medullary Spine')

    leg = ax.legend(
        handles=patches, labels=labels,
        loc='center', frameon=False,
        fontsize=10, labelspacing=0.8, handlelength=1.8, handleheight=1.2
    )
    ax.axis('off')

    png_path = legend_dir / f"{filename}.png"
    plt.savefig(png_path, dpi=300, bbox_inches='tight', transparent=True)
    if save_svg:
        svg_path = legend_dir / f"{filename}.svg"
        plt.savefig(svg_path, bbox_inches='tight', transparent=True)
    plt.close()
    print(f"Saved standalone legend: legends/{png_path.name}")


def plot_spatial_anatomical_backbone(
    df: pd.DataFrame,
    output_dir: Path,
    sample_backbones: Optional[Dict[str, np.ndarray]] = None
):
    """
    Generates clean journal publication-ready 2D spatial maps showing the canonical
    anatomical regions and the continuous tapered gradient spine.

    Key Journal Formatting Features:
      - Plots each sample with its exact native tissue aspect ratio (width/height).
      - Uses Canonical Regions ('cortex', 'outer stripe', 'inner stripe', 'inner medulla').
      - Removes all x/y tick marks, labels, frames, and spines.
      - Exports a standalone isolated vector/PNG legend.
    """
    samples = sorted(list(df['Sample_ID'].unique())) if 'Sample_ID' in df.columns else ['Sample']

    for s_id in samples:
        sub = df[df['Sample_ID'] == s_id] if 'Sample_ID' in df.columns else df

        # Exact native sample physical bounds
        min_x, max_x = sub['Centroid_X'].min(), sub['Centroid_X'].max()
        min_y, max_y = sub['Centroid_Y'].min(), sub['Centroid_Y'].max()
        span_x = max(1.0, max_x - min_x)
        span_y = max(1.0, max_y - min_y)
        aspect = span_x / span_y  # Native width-to-height ratio

        # Figure sizing: height = 7 inches, width dynamically calculated to preserve exact native aspect
        fig_h = 7.0
        fig_w = max(5.0, fig_h * aspect)
        fig, ax = plt.subplots(figsize=(fig_w, fig_h))

        # Downsample for fast responsive plotting if > 70k points
        if len(sub) > 70000:
            plot_sub = sub.sample(n=70000, random_state=42)
        else:
            plot_sub = sub

        # Scatter cells colored by Canonical_Region
        canon_col = 'Canonical_Region' if 'Canonical_Region' in plot_sub.columns else 'Region_clean'
        for reg_name in CANONICAL_REGION_ORDER:
            r_pts = plot_sub[plot_sub[canon_col] == reg_name]
            if len(r_pts) > 0:
                ax.scatter(
                    r_pts['Centroid_X'], r_pts['Centroid_Y'],
                    s=2*aspect, alpha=0.45,
                    color=CANONICAL_REGION_COLORS.get(reg_name, '#999999'),
                    rasterized=True
                )

        # Draw extended continuous tapered backbone trajectory
        s_key = str(s_id)
        if sample_backbones is not None and s_key in sample_backbones:
            extended_backbone = sample_backbones[s_key]
        else:
            centers = []
            reg_names_present = []
            for reg_name in REGION_ORDER:
                r_sub = sub[sub['Region_clean'] == reg_name]
                if len(r_sub) > 0:
                    centers.append((float(r_sub['Centroid_X'].median()), float(r_sub['Centroid_Y'].median())))
                    reg_names_present.append(reg_name)
            centers_arr = np.array(centers)
            extended_backbone = compute_extended_boundary_anchors(sub, centers_arr, reg_names_present) if len(centers_arr) >= 2 else None

        if extended_backbone is not None and len(extended_backbone) >= 2:
            draw_tapered_gradient_spine(
                ax, extended_backbone,
                color='black', halo_color='white',
                min_lw=2.0, max_lw=7.0, zorder=6
            )

        # Journal Article Ready: Clean canvas with zero ticks, labels, or outer frames
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_xlabel("")
        ax.set_ylabel("")
        for spine in ax.spines.values():
            spine.set_visible(False)

        ax.invert_yaxis()
        ax.set_aspect('equal')

        plt.subplots_adjust(left=0, right=1, top=1, bottom=0)
        clean_sid = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in str(s_id)).strip('_')
        out_single = output_dir / f"cortico_medullary_backbone_{clean_sid}.png"
        plt.savefig(out_single, dpi=300, bbox_inches='tight', pad_inches=0.05, transparent=True)
        plt.close()
        print(f"Saved journal-ready sample backbone: {out_single.name} (Aspect Ratio: {aspect:.2f})")

    # Save standalone isolated legend
    save_standalone_backbone_legend(output_dir)


def plot_2d_feature_gradients(
    df: pd.DataFrame,
    features: List[str],
    output_dir: Path,
    sample_backbones: Optional[Dict[str, np.ndarray]] = None
):
    """
    Generates 2D WSI maps for key features colored by normalized intensity
    with the regional centers of mass and gradient backbone overlaid.
    """
    samples = df['Sample_ID'].unique() if 'Sample_ID' in df.columns else ['Sample']
    os.makedirs(output_dir / "2d_spatial_maps", exist_ok=True)

    for feat in features:
        if feat not in df.columns:
            continue

        clean_name = "".join(c if c.isalnum() or c in ('-', '_') else '_' for c in feat).strip('_')
        fig, axes = plt.subplots(1, len(samples), figsize=(9 * len(samples), 7), squeeze=False)

        for col_idx, s_id in enumerate(samples):
            ax = axes[0, col_idx]
            sub = df[df['Sample_ID'] == s_id] if 'Sample_ID' in df.columns else df
            vals = sub[feat].values
            valid = np.isfinite(vals)
            sub_valid = sub[valid]
            vals_valid = vals[valid]

            if len(sub_valid) == 0:
                ax.text(0.5, 0.5, f"No Valid Data for {feat} in {s_id}", ha='center', va='center')
                continue

            # Percentile clipping for high contrast
            vmin = float(np.percentile(vals_valid, 2))
            vmax = float(np.percentile(vals_valid, 98))
            if vmin == vmax:
                vmin -= 1.0
                vmax += 1.0

            if len(sub_valid) > 60000:
                idx_sample = np.random.choice(len(sub_valid), size=60000, replace=False)
                px = sub_valid['Centroid_X'].values[idx_sample]
                py = sub_valid['Centroid_Y'].values[idx_sample]
                pv = vals_valid[idx_sample]
            else:
                px = sub_valid['Centroid_X'].values
                py = sub_valid['Centroid_Y'].values
                pv = vals_valid

            sc = ax.scatter(
                px, py, c=pv, s=1.2, cmap='viridis',
                vmin=vmin, vmax=vmax, alpha=0.6, rasterized=True
            )
            cbar = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.04)
            cbar.set_label("Robust-Normalized Value")

            # Draw precomputed continuous tapered backbone trajectory
            s_key = str(s_id)
            if sample_backbones is not None and s_key in sample_backbones:
                extended_backbone = sample_backbones[s_key]
            else:
                centers = []
                reg_names_present = []
                for reg_name in REGION_ORDER:
                    r_sub = sub[sub['Region_clean'] == reg_name]
                    if len(r_sub) > 0:
                        centers.append((float(r_sub['Centroid_X'].median()), float(r_sub['Centroid_Y'].median())))
                        reg_names_present.append(reg_name)
                centers_arr = np.array(centers)
                extended_backbone = compute_extended_boundary_anchors(sub, centers_arr, reg_names_present) if len(centers_arr) >= 2 else None

            if extended_backbone is not None and len(extended_backbone) >= 2:
                draw_tapered_gradient_spine(
                    ax, extended_backbone,
                    color='cyan', halo_color='black',
                    min_lw=1.2, max_lw=5.5, zorder=6
                )

            ax.set_title(f"{s_id} | {feat}", fontsize=11, fontweight='bold')
            ax.set_xlabel("WSI Centroid X (px)")
            ax.set_ylabel("WSI Centroid Y (px)")
            ax.invert_yaxis()
            ax.set_aspect('equal')

        plt.tight_layout()
        out_file = output_dir / "2d_spatial_maps" / f"2d_gradient_{clean_name}.png"
        plt.savefig(out_file, dpi=300)
        plt.close()
        print(f"Saved: 2d_spatial_maps/{out_file.name}")

        # Always save standalone colorbar
        save_standalone_colorbar(
            cmap='viridis', vmin=vmin, vmax=vmax,
            label=f"{feat} (Normalized)",
            out_dir=output_dir, filename=f"cbar_2d_{clean_name}"
        )


def plot_1d_continuous_profiles(df: pd.DataFrame, features: List[str], gradient_df: pd.DataFrame, output_dir: Path):
    """
    Plots 1D continuous transition curves along the Cortico-Medullary axis [0.0 -> 1.0]
    comparing biological replicates with confidence bands.
    """
    n_feats = len(features)
    n_cols = min(3, n_feats)
    n_rows = int(np.ceil(n_feats / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(5.5 * n_cols, 4.2 * n_rows), squeeze=False)

    sample_colors = {'S21-K21_198_3': '#1f77b4', 'S24-K21_273_3': '#ff7f0e'}

    for f_idx, feat in enumerate(features):
        row = f_idx // n_cols
        col = f_idx % n_cols
        ax = axes[row, col]

        if feat not in df.columns:
            ax.axis('off')
            continue

        meta_row = gradient_df[gradient_df['feature'] == feat]
        rho_val = float(meta_row['spearman_rho_spatial'].iloc[0]) if len(meta_row) and 'spearman_rho_spatial' in meta_row else (float(meta_row['spearman_rho_tier'].iloc[0]) if len(meta_row) else np.nan)
        q_val = float(meta_row['fdr_q_spatial'].iloc[0]) if len(meta_row) and 'fdr_q_spatial' in meta_row else (float(meta_row['fdr_q_tier'].iloc[0]) if len(meta_row) and 'fdr_q_tier' in meta_row else np.nan)

        # Plot points and smooth curves per sample
        for s_id in df['Sample_ID'].unique() if 'Sample_ID' in df.columns else ['Sample']:
            sub = df[df['Sample_ID'] == s_id] if 'Sample_ID' in df.columns else df
            cx = sub['spatial_cm_coordinate'].values
            cy = sub[feat].values
            valid = np.isfinite(cx) & np.isfinite(cy)
            if valid.sum() < 20:
                continue

            color = sample_colors.get(s_id, '#333333')
            # Light scatter
            sub_n = min(3000, valid.sum())
            sel = np.random.choice(np.where(valid)[0], size=sub_n, replace=False)
            ax.scatter(cx[sel], cy[sel], s=2, color=color, alpha=0.08, rasterized=True)

            # Smooth localized Gaussian kernel curve
            grid, mean_y, stderr_y = _smooth_1d_curve(cx[valid], cy[valid], n_points=100, bandwidth=0.04)
            if len(grid) > 0:
                ax.plot(grid, mean_y, color=color, linewidth=2.5, label=f"{s_id}")
                ax.fill_between(grid, mean_y - 1.96 * stderr_y, mean_y + 1.96 * stderr_y, color=color, alpha=0.2)

        # Annotate anatomical regions along top axis
        ax.set_title(f"{feat}\n(Spearman ρ = {rho_val:+.3f}, q = {q_val:.1e})", fontsize=10, fontweight='bold')
        ax.set_xlabel("Cortico-Medullary Axis (0.0 = Cortex -> 1.0 = Medulla)", fontsize=9)
        ax.set_ylabel("Robust Normalized Value", fontsize=9)
        ax.set_xlim(0.0, 1.0)
        ax.grid(True, linestyle=':', alpha=0.5)

        # Region tick indicators
        ax.axvline(0.20, color='gray', linestyle=':', alpha=0.4)
        ax.axvline(0.45, color='gray', linestyle=':', alpha=0.4)
        ax.axvline(0.70, color='gray', linestyle=':', alpha=0.4)

        if f_idx == 0:
            ax.legend(loc='best', fontsize=8, frameon=True)

    # Hide unused axes
    for empty_idx in range(n_feats, n_rows * n_cols):
        axes[empty_idx // n_cols, empty_idx % n_cols].axis('off')

    plt.tight_layout()
    out_file = output_dir / "1d_continuous_gradient_profiles.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file.name}")


def plot_gradient_heatmap(df: pd.DataFrame, gradient_df: pd.DataFrame, output_dir: Path, n_bins: int = 50):
    """
    Plots the strongest per-sample monotonic features across CM depth bins.
    """
    if gradient_df.empty:
        print("Skipping heatmap: no valid monotonic-gradient results.")
        return

    rho_col = 'mean_spearman_rho'
    top_med = (
        gradient_df[gradient_df[rho_col] > 0]
        .sort_values(by=rho_col, ascending=False)
        .head(15)['feature'].tolist()
    )
    top_cor = (
        gradient_df[gradient_df[rho_col] < 0]
        .sort_values(by=rho_col, ascending=True)
        .head(15)['feature'].tolist()
    )
    all_top = top_med + top_cor
    all_top = list(dict.fromkeys(feature for feature in all_top if feature in df.columns))
    if not all_top:
        print("Skipping heatmap: no ranked features are present in projected data.")
        return

    # Bin the spatial coordinate [0.0, 1.0] into n_bins intervals
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    df_clean = df[df['spatial_cm_coordinate'].notna()].copy()
    df_clean['Depth_Bin'] = pd.cut(df_clean['spatial_cm_coordinate'], bins=bin_edges, labels=False, include_lowest=True)

    binned_means = df_clean.groupby('Depth_Bin', observed=False)[all_top].mean().T
    binned_means = binned_means.dropna(axis=1, how='all')

    # Min-max scale per feature row to [0, 1] for relative heatmap contrast
    row_min = binned_means.min(axis=1)
    row_max = binned_means.max(axis=1)
    heatmap_data = binned_means.sub(row_min, axis=0).div((row_max - row_min).replace(0, np.nan), axis=0)

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(
        heatmap_data, cmap='coolwarm', ax=ax,
        cbar_kws={'label': 'Relative Chemical Intensity [0 = Min, 1 = Max]'},
        yticklabels=True
    )

    # Format X ticks as Cortico-Medullary depth
    bin_centers = np.linspace(0.0, 1.0, heatmap_data.shape[1])
    tick_indices = np.linspace(0, heatmap_data.shape[1] - 1, 6).astype(int)
    ax.set_xticks(tick_indices)
    ax.set_xticklabels([f"{bin_centers[t]:.1f}" for t in tick_indices], rotation=0)

    ax.set_title("Cortico-Medullary Monotonic Gradient Heatmap", fontsize=13, fontweight='bold', pad=15)
    ax.set_xlabel("Continuous Depth Axis (0.0 = Outer Cortex ----> 1.0 = Inner Medulla)", fontsize=11, labelpad=10)
    ax.set_ylabel("Quantitative Features", fontsize=11)

    plt.tight_layout()
    out_file = output_dir / "cortico_medullary_top_features_heatmap.png"
    plt.savefig(out_file, dpi=300)
    plt.close()
    print(f"Saved: {out_file.name}")

    # Always save standalone colorbar
    save_standalone_colorbar(
        cmap='coolwarm', vmin=0.0, vmax=1.0,
        label='Relative Chemical Intensity [0 = Min, 1 = Max]',
        out_dir=output_dir, filename='cbar_top30_heatmap_coolwarm'
    )


# ==============================================================================
# 5B. ADVANCED ORGANIZED VISUALIZATIONS & HIGH-CONTRAST MAPS
# ==============================================================================

def classify_chemical_feature(f: str) -> str:
    """
    Categorizes mass spectrometry ions and optical metrics into distinct biological classes:
    - Collagen Metrics
    - Optical Redox & Lipid Ratios
    - Lysophospholipids (Lyso-PL)
    - Arachidonic Acid (20:4) Phospholipids
    - Phosphatidylserines (PS)
    - Phosphatidylethanolamines (PE)
    - Phosphatidylcholines (PC)
    - PI / PA / PG Phospholipids
    - VLC-PUFA Phospholipids (>=C40, >=4DB)
    - Glycosphingolipids
    - Sphingomyelins (SM)
    - Acylcarnitines (CAR)
    - Cardiolipins (CL)
    - Other Mass Spectrometry Ions
    """
    f_clean = f.strip()
    f_lower = f_clean.lower()

    if any(k in f_lower for k in ['collagen_thickness', 'collagen_coherence']):
        return 'Collagen Metrics'
    if any(k in f_lower for k in ['redox']):
        return 'Optical Redox'
    if any(k in f_lower for k in ['lipid_unsaturation', 'lipid_to_protein']):
        return 'Lipid Ratios'
    if re.match(r'^(LPC|LPE|LPI|LPS|LPG|LPA)\b', f_clean):
        return 'Lysophospholipids (Lyso-PL)'
        
    if '22:6' in f_clean:
        return 'DHA (22:6) Phospholipids'
    if '20:4' in f_clean:
        return 'AA (20:4) Phospholipids'


    # Very Long Chain PUFA Phospholipids (>=C40 and >=6 Double Bonds)
    m = re.search(r'\b(PC|PE|PI|PG|PA|PS)\s*(?:O-)?(\d+):(\d+)', f_clean)
    if m and int(m.group(2)) >= 42 and int(m.group(3)) >= 6:
        return 'VLC-PUFA Phospholipids (>=C42, >=6DB)'
    m2 = re.search(r'\b(PC|PE|PI|PG|PA|PS)\s*(?:O-)?(\d+):(\d+)[_/](\d+):(\d+)', f_clean)
    if m2 and (int(m2.group(2)) + int(m2.group(4)) >= 42) and (int(m2.group(3)) + int(m2.group(5)) >= 6):
        return 'VLC-PUFA Phospholipids (>=C42, >=6DB)'

    if re.match(r'^PS\b', f_clean):
        return 'Phosphatidylserines (PS)'
    if re.match(r'^PE\b', f_clean):
        return 'Phosphatidylethanolamines (PE)'
    if re.match(r'^PC\b', f_clean):
        return 'Phosphatidylcholines (PC)'
    if re.match(r'^PI\b', f_clean):
        return 'Phosphatidylinositols (PI)'
    if re.match(r'^PG\b', f_clean):
        return 'Phosphatidylglycerols (PG)'
    if re.match(r'^PA\b', f_clean):
        return 'Phosphatidic acids (PA)'

    if re.match(r'^(SHexCer|HexCer|SHeCer|GM)\b', f_clean):
        return 'Glycosphingolipids (GlcCer)'
    if re.match(r'^SM\b', f_clean):
        return 'Sphingomyelins (SM)'
    if re.match(r'^CAR\b', f_clean):


        return 'Acylcarnitines (CAR)'
    if re.match(r'^CL\b', f_clean):
        return 'Cardiolipins (CL)'

    return 'Other Mass Spectrometry Ions'


def build_mz_adduct_lookup(dataset_root: Optional[Union[str, Path]] = None) -> Dict[str, Tuple[str, str]]:
    """
    Scans annotation CSVs (neg_ion-annotations.csv and pos_ion-annotations.csv)
    to build a robust lookup dictionary mapping each feature name to (m/z_formatted, adduct).
    Returns: {feature_name: (mz_formatted, adduct_string)}
    """
    if dataset_root is None:
        dataset_root = Path(r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\WSI_data\Dataset_Root")
    else:
        dataset_root = Path(dataset_root)

    lookup: Dict[str, Tuple[str, str]] = {}
    if not dataset_root.exists():
        return lookup

    neg_files = list(dataset_root.glob("**/neg_ion-annotations.csv")) + list(dataset_root.glob("**/*neg_ion*.csv"))
    pos_files = list(dataset_root.glob("**/pos_ion-annotations.csv")) + list(dataset_root.glob("**/*pos_ion*.csv"))

    for f in neg_files:
        try:
            df = pd.read_csv(f, header=None)
            for _, r in df.iterrows():
                val0, val1 = str(r[0]).strip(), str(r[1]).strip()
                if val0.lower() in ('name', 'mz', 'm/z') or val1.lower() in ('name', 'mz', 'm/z'):
                    continue
                try:
                    mz = float(val1)
                    name = val0
                except ValueError:
                    try:
                        mz = float(val0)
                        name = val1
                    except ValueError:
                        continue
                m_add = re.search(r'\([+-][A-Za-z0-9]+\)', name)
                adduct = m_add.group(0) if m_add else '(-H)'
                lookup[name] = (f"{mz:.2f}", adduct)
                lookup[f"Unknown ({mz:.3f})"] = (f"{mz:.2f}", '(-H)')
                lookup[f"Unknown ({mz:.2f})"] = (f"{mz:.2f}", '(-H)')
        except Exception:
            pass

    for f in pos_files:
        try:
            df = pd.read_csv(f, header=None)
            for _, r in df.iterrows():
                val0, val1 = str(r[0]).strip(), str(r[1]).strip()
                if val0.lower() in ('name', 'mz', 'm/z') or val1.lower() in ('name', 'mz', 'm/z'):
                    continue
                try:
                    mz = float(val0)
                    name = val1
                except ValueError:
                    try:
                        mz = float(val1)
                        name = val0
                    except ValueError:
                        continue
                m_add = re.search(r'\([+-][A-Za-z0-9]+\)', name)
                adduct = m_add.group(0) if m_add else '(+H)'
                lookup[name] = (f"{mz:.2f}", adduct)
                lookup[f"Unknown ({mz:.3f})"] = (f"{mz:.2f}", '(+H)')
                lookup[f"Unknown ({mz:.2f})"] = (f"{mz:.2f}", '(+H)')
        except Exception:
            pass

    return lookup


def format_feature_mz_adduct(feat: str, lookup: Dict[str, Tuple[str, str]]) -> str:
    """
    Formats a feature string into a clean, concise 'm/z <val> (<adduct>)' representation
    or clean optical/structural metric title.
    """
    optical = {
        'Redox': 'Redox Ratio',
        'Collagen_Thickness': 'Collagen Thickness',
        'Collagen_Coherence': 'Collagen Coherence',
        'Lipid_to_Protein': 'Lipid / Protein',
        'Lipid_Unsaturation': 'Lipid Unsaturation'
    }
    if feat in optical:
        return optical[feat]

    if feat in lookup:
        mz_str, adduct = lookup[feat]
        return f"m/z {mz_str} {adduct}"

    # Disambiguated channels: e.g. 'PS 30:1 (-H) (704.451)'
    m_dis = re.search(r'(\([+-][A-Za-z0-9]+\))\s*\(([0-9.]+)\)', feat)
    if m_dis:
        adduct = m_dis.group(1)
        mz = float(m_dis.group(2))
        return f"m/z {mz:.2f} {adduct}"

    # Unknowns: e.g. 'Unknown (941.636)'
    m_unk = re.search(r'Unknown\s*\(([0-9.]+)\)', feat)
    if m_unk:
        mz = float(m_unk.group(1))
        for k in (f"Unknown ({mz:.3f})", f"Unknown ({mz:.2f})"):
            if k in lookup:
                return f"m/z {mz:.2f} {lookup[k][1]}"
        return f"m/z {mz:.2f}"

    # Fallback to feature name
    return feat


def plot_optical_structural_spatial_maps(
    df: pd.DataFrame,
    output_dir: Path,
    p_low: float = 2.0,
    p_high: float = 98.0,
    cmap: str = 'magma',
    sample_backbones: Optional[Dict[str, np.ndarray]] = None
):
    """
    Generates high-contrast 2D spatial maps for Redox, Collagen metrics, and Lipid ratios.
    Contrast is maximized using configurable percentile clipping [p_low, p_high].
    S24 Redox is explicitly shown as uncalibrated/omitted while S21 exhibits genuine biological range.
    """
    samples = df['Sample_ID'].unique() if 'Sample_ID' in df.columns else ['Sample']
    samples = sorted(list(samples))

    optical_metrics = [
        ('Redox', 'Redox Ratio', 'Redox Ratio'),
        ('Collagen_Thickness', 'Collagen Thickness', 'Thickness (px)'),
        ('Collagen_Coherence', 'Collagen Coherence', 'Coherence'),
        ('Lipid_Unsaturation', 'Lipid Unsaturation', 'Unsaturation'),
        ('Lipid_to_Protein', 'Lipid to Protein', 'Lipid / Protein')
    ]

    n_rows = len(optical_metrics)
    n_cols = len(samples)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7.5 * n_cols, 5.0 * n_rows), squeeze=False)

    for row_idx, (feat_col, feat_title, cbar_title) in enumerate(optical_metrics):
        for col_idx, s_id in enumerate(samples):
            ax = axes[row_idx, col_idx]
            sub = df[df['Sample_ID'] == s_id] if 'Sample_ID' in df.columns else df

            if feat_col not in sub.columns:
                ax.text(0.5, 0.5, f"{feat_col}\nNot Found", ha='center', va='center', fontsize=11)
                ax.axis('off')
                continue

            vals = sub[feat_col].values
            valid = np.isfinite(vals)
            sub_valid = sub[valid]
            vals_valid = vals[valid]

            # Special forensic handling for S24 Redox
            if feat_col == 'Redox' and (s_id == 'S24-K21_273_3' or len(sub_valid) == 0):
                # Render tissue outline in neutral light gray
                all_px = sub['Centroid_X'].values
                all_py = sub['Centroid_Y'].values
                if len(all_px) > 40000:
                    idx_sub = np.random.choice(len(all_px), size=40000, replace=False)
                    all_px, all_py = all_px[idx_sub], all_py[idx_sub]

                ax.scatter(all_px, all_py, c='#e0e0e0', s=1.0, alpha=0.35, rasterized=True)
                ax.text(
                    0.5, 0.5,
                    "Redox Ratio Uncalibrated in S24\n(Excluded from Analysis)",
                    transform=ax.transAxes, ha='center', va='center',
                    fontsize=12, fontweight='bold', color='#c0392b',
                    bbox=dict(boxstyle="round,pad=0.5", fc="#fadbd8", ec="#c0392b", lw=2, alpha=0.95)
                )
                ax.set_title(f"{s_id} | {feat_title}", fontsize=11, fontweight='bold', pad=8)
                ax.set_xlabel("WSI Centroid X (px)", fontsize=9)
                ax.set_ylabel("WSI Centroid Y (px)", fontsize=9)
                ax.invert_yaxis()
                ax.set_aspect('equal')
                continue

            # Percentile clipping for high contrast
            vmin = float(np.percentile(vals_valid, p_low))
            vmax = float(np.percentile(vals_valid, p_high))
            if vmin == vmax:
                vmin -= 0.1
                vmax += 0.1

            # Subsample for responsive high-res plotting
            if len(sub_valid) > 60000:
                idx_sample = np.random.choice(len(sub_valid), size=60000, replace=False)
                px = sub_valid['Centroid_X'].values[idx_sample]
                py = sub_valid['Centroid_Y'].values[idx_sample]
                pv = vals_valid[idx_sample]
            else:
                px = sub_valid['Centroid_X'].values
                py = sub_valid['Centroid_Y'].values
                pv = vals_valid

            sc = ax.scatter(
                px, py, c=pv, s=1.2, cmap=cmap,
                vmin=vmin, vmax=vmax, alpha=0.75, rasterized=True
            )
            cbar = plt.colorbar(sc, ax=ax, fraction=0.035, pad=0.03)
            cbar.set_label(cbar_title, fontsize=8)
            cbar.ax.tick_params(labelsize=8)

            # Always save standalone colorbar for this optical/structural metric
            if col_idx == 0:
                save_standalone_colorbar(
                    cmap=cmap, vmin=vmin, vmax=vmax,
                    label=cbar_title,
                    out_dir=output_dir, filename=f"cbar_{feat_col}"
                )

            # Draw continuous tapered backbone trajectory (thin at cortex -> thick at medulla, no points)
            s_key = str(s_id)
            if sample_backbones is not None and s_key in sample_backbones:
                extended_backbone = sample_backbones[s_key]
            else:
                centers = []
                reg_names_present = []
                for reg_name in REGION_ORDER:
                    r_sub = sub[sub['Region_clean'] == reg_name]
                    if len(r_sub) > 0:
                        centers.append((float(r_sub['Centroid_X'].median()), float(r_sub['Centroid_Y'].median())))
                        reg_names_present.append(reg_name)
                centers_arr = np.array(centers)
                extended_backbone = compute_extended_boundary_anchors(sub, centers_arr, reg_names_present) if len(centers_arr) >= 2 else None

            if extended_backbone is not None and len(extended_backbone) >= 2:
                draw_tapered_gradient_spine(
                    ax, extended_backbone,
                    color='cyan', halo_color='black',
                    min_lw=1.2, max_lw=5.5, zorder=6
                )

            ax.set_title(f"{s_id} | {feat_title}", fontsize=11, fontweight='bold', pad=8)
            ax.set_xlabel("WSI Centroid X (px)", fontsize=9)
            ax.set_ylabel("WSI Centroid Y (px)", fontsize=9)
            ax.invert_yaxis()
            ax.set_aspect('equal')

    plt.tight_layout()
    composite_out = output_dir / "optical_structural_spatial_high_contrast.png"
    plt.savefig(composite_out, dpi=300)
    plt.close()
    print(f"Saved: {composite_out.name}")

    # Generate individual high-contrast maps
    for feat_col, feat_title, cbar_title in optical_metrics:
        plot_2d_feature_gradients(df, [feat_col], output_dir)


def plot_organized_chemical_heatmap(
    df: pd.DataFrame,
    gradient_df: pd.DataFrame,
    output_dir: Path,
    n_bins: int = 50,
    rho_min: float = 0.20,
    eta_min: float = 0.10
):
    """
    Generates biologically organized global chemical heatmaps along the Cortico-Medullary axis.
    Categories separated:
      1. Collagen Metrics
      2. Optical Redox & Lipid Ratios
      3. Lysophospholipids (Lyso-PL)
      4. Arachidonic Acid (20:4) Phospholipids
      5. Docosahexaenoic Acid (22:6) Phospholipids
      5. Phosphatidylserines (PS)
      6. Phosphatidylethanolamines (PE)
      7. Phosphatidylcholines (PC)
      8. PI / PA / PG Phospholipids
      9. VLC-PUFA Phospholipids (>=C42, >=6DB)
      10. Sphingolipids & Sulfatides
      11. Sphingomyelins (SM)
      12. Acylcarnitines (CAR)
      13. Cardiolipins (CL)
      14. Other Mass Spectrometry Ions (verified unknowns with |rho| >= 0.25)

    Features filtered to statistically significant gradients and sorted within category by rho.
    Outputs:
      - Annotated version: with feature text labels and category labels.
      - Crop-ready version: clean high-DPI plot without dense y-labels for paper sub-panel zooms.
      - Manifest CSV/Parquet: lookup table of row indices, categories, and statistics.
    """
    print("\nAssembling biologically organized chemical gradient heatmap...")

    # Classify all features
    g_df = gradient_df.copy()
    g_df['category'] = g_df['feature'].apply(classify_chemical_feature)

    CATEGORY_ORDER = [
        'Collagen Metrics',
        'Optical Redox',
        'Lipid Ratios',
        'Lysophospholipids (Lyso-PL)',
        'DHA (22:6) Phospholipids',
        'AA (20:4) Phospholipids',
        'Phosphatidylserines (PS)',
        'Phosphatidylethanolamines (PE)',
        'Phosphatidylcholines (PC)',
        'Phosphatidylinositols (PI)',
        'Phosphatidylglycerols (PG)',
        'Phosphatidic acids (PA)',
        'VLC-PUFA Phospholipids (>=C42, >=6DB)',
        'Glycosphingolipids (GlcCer)',
        'Sphingomyelins (SM)',
        'Acylcarnitines (CAR)',
        'Cardiolipins (CL)',
        'Other Mass Spectrometry Ions'
    ]

    selected_rows = []
    category_boundaries = []  # (start_row, end_row, cat_name)
    current_row = 0

    for cat in CATEGORY_ORDER:
        sub = g_df[g_df['category'] == cat].copy()
        if len(sub) == 0:
            continue

        if cat in ('Collagen Metrics', 'Optical Redox', 'Lipid Ratios'):
            # Always include all optical/structural metrics
            sel = sub
        elif cat == 'Other Mass Spectrometry Ions':
            # Only include high-confidence unknown ions with strong gradient
            cond = (
                (sub['mean_absolute_spearman_rho'] >= rho_min)
                & (sub['direction_concordance'] >= 0.5)
                & (sub['mean_fdr_q_value'] < 0.05)
            )
            sel = sub[cond].head(8)
        else:
            # Significant, directionally consistent monotonic gradients.
            cond = (
                (sub['mean_absolute_spearman_rho'] >= rho_min)
                & (sub['direction_concordance'] >= 0.5)
                & (sub['mean_fdr_q_value'] < 0.05)
            )
            sel = sub[cond]
            if len(sel) == 0:
                sel = sub.head(2)

        if len(sel) == 0:
            continue

        # Sort within category block by continuous Spearman rho (Cortex-enriched to Medulla-enriched)
        sel = sel.sort_values(by='mean_spearman_rho', ascending=True).copy()

        start_idx = current_row
        end_idx = current_row + len(sel)
        category_boundaries.append((start_idx, end_idx, cat))
        current_row = end_idx

        selected_rows.append(sel)

    if len(selected_rows) == 0:
        print("Warning: No features selected for organized heatmap.")
        return

    manifest_df = pd.concat(selected_rows, ignore_index=True)
    manifest_df['heatmap_row_idx'] = np.arange(len(manifest_df))
    ordered_features = manifest_df['feature'].tolist()
    print(f"Total curated features in organized heatmap: {len(ordered_features)} across {len(category_boundaries)} categories")

    # Resolve dataset root for annotation CSVs and build concise m/z + adduct labels
    dataset_root = output_dir.parent / "WSI_data" / "Dataset_Root"
    if not dataset_root.exists():
        dataset_root = Path(r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\WSI_data\Dataset_Root")
    mz_lookup = build_mz_adduct_lookup(dataset_root)
    mz_adduct_labels = [format_feature_mz_adduct(f, mz_lookup) for f in ordered_features]
    manifest_df['mz_adduct_label'] = mz_adduct_labels

    # Save manifest
    manifest_csv = output_dir / "cortico_medullary_organized_features_manifest.csv"
    manifest_parquet = output_dir / "cortico_medullary_organized_features_manifest.parquet"
    manifest_df.to_csv(manifest_csv, index=False)
    manifest_df.to_parquet(manifest_parquet, index=False)
    print(f"Saved: {manifest_csv.name}")

    # Bin the spatial coordinate [0.0, 1.0] into n_bins intervals
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    df_clean = df[df['spatial_cm_coordinate'].notna()].copy()
    df_clean['Depth_Bin'] = pd.cut(df_clean['spatial_cm_coordinate'], bins=bin_edges, labels=False, include_lowest=True)

    binned_means = df_clean.groupby('Depth_Bin', observed=False)[ordered_features].mean().T
    binned_means = binned_means.dropna(axis=1, how='all')

    # Min-max scale per feature row to [0, 1] for relative heatmap contrast
    row_min = binned_means.min(axis=1)
    row_max = binned_means.max(axis=1)
    heatmap_data = binned_means.sub(row_min, axis=0).div((row_max - row_min).replace(0, np.nan), axis=0)

    # --------------------------------------------------------------------------
    # Version 1: Full-Text Annotated Heatmap (Full lipid names & optical titles)
    # --------------------------------------------------------------------------
    fig_height = max(18, len(ordered_features) * 0.19)
    fig, ax = plt.subplots(figsize=(16, fig_height))

    sns.heatmap(
        heatmap_data, cmap='coolwarm', ax=ax,
        cbar_kws={'label': 'Relative Intensity [0 = Min across depth, 1 = Max across depth]', 'shrink': 0.35, 'pad': 0.08},
        yticklabels=ordered_features
    )

    # Styling ticks and labels
    ax.tick_params(axis='y', labelsize=8, left=True)
    bin_centers = np.linspace(0.0, 1.0, heatmap_data.shape[1])
    tick_indices = np.linspace(0, heatmap_data.shape[1] - 1, 6).astype(int)
    ax.set_xticks(tick_indices)
    ax.set_xticklabels([f"{bin_centers[t]:.1f}" for t in tick_indices], rotation=0, fontsize=10)

    # Draw dark horizontal category dividers (clean margins, no text tags)
    for cat_i, (s_idx, e_idx, cat_name) in enumerate(category_boundaries):
        ax.axhline(e_idx, color='#111111', linewidth=2.5, zorder=4)
        if s_idx > 0:
            ax.axhline(s_idx, color='#111111', linewidth=2.5, zorder=4)

    ax.set_title(
        f"Kidney Cortico-Medullary Biochemical & Structural Gradient Architecture\n"
        f"({len(ordered_features)} Features Curated Across {len(category_boundaries)} Classes)",
        fontsize=14, fontweight='bold', pad=20
    )
    ax.set_xlabel("Continuous Depth Axis (0.0 = Outer Cortex ------------> 1.0 = Inner Medulla)", fontsize=11, labelpad=12)
    ax.set_ylabel("Biochemically Grouped Features (Sorted by Spearman ρ within Class)", fontsize=11, labelpad=10)

    plt.tight_layout()
    annotated_out = output_dir / "cortico_medullary_organized_heatmap_annotated.png"
    plt.savefig(annotated_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {annotated_out.name}")

    # --------------------------------------------------------------------------
    # Version 2: Compact / Crop-Ready Heatmap (m/z & Adduct Ion Annotated)
    # --------------------------------------------------------------------------
    fig_clean, ax_c = plt.subplots(figsize=(15, max(15, len(ordered_features) * 0.16)))

    sns.heatmap(
        heatmap_data, cmap='coolwarm', ax=ax_c,
        cbar_kws={'label': 'Relative Intensity [0.0 = Min, 1.0 = Max]', 'shrink': 0.4, 'pad': 0.04},
        yticklabels=mz_adduct_labels
    )
    ax_c.tick_params(axis='y', labelsize=8, left=True, labelrotation=0)

    ax_c.set_xticks(tick_indices)
    ax_c.set_xticklabels([f"{bin_centers[t]:.1f}" for t in tick_indices], rotation=0, fontsize=11)

    # Dark horizontal category dividers
    for cat_i, (s_idx, e_idx, cat_name) in enumerate(category_boundaries):
        ax_c.axhline(e_idx, color='#111111', linewidth=2.5, zorder=4)
        if s_idx > 0:
            ax_c.axhline(s_idx, color='#111111', linewidth=2.5, zorder=4)

    ax_c.set_title(
        "Cortico-Medullary Gradient Transition Architecture (m/z & Adduct Ion Annotated)",
        fontsize=13, fontweight='bold', pad=15
    )
    ax_c.set_xlabel("Continuous Depth Axis (0.0 = Outer Cortex ----> 1.0 = Inner Medulla)", fontsize=11, labelpad=10)
    ax_c.set_ylabel(f"Curated Features (N = {len(ordered_features)})", fontsize=11)

    plt.tight_layout()
    crop_out = output_dir / "cortico_medullary_organized_heatmap_crop_ready.png"
    mz_out = output_dir / "cortico_medullary_organized_heatmap_mz_adduct.png"
    plt.savefig(crop_out, dpi=300, bbox_inches='tight')
    plt.savefig(mz_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {crop_out.name} and {mz_out.name}")

    # --------------------------------------------------------------------------
    # Version 3: Fully Unannotated Heatmap (Clean for sub-panel cropping)
    # --------------------------------------------------------------------------
    fig_unannot, ax_u = plt.subplots(figsize=(14, max(14, len(ordered_features) * 0.14)))

    sns.heatmap(
        heatmap_data, cmap='coolwarm', ax=ax_u,
        cbar_kws={'label': 'Relative Intensity [0.0 = Min, 1.0 = Max]', 'shrink': 0.4, 'pad': 0.04},
        yticklabels=False
    )

    ax_u.set_xticks(tick_indices)
    ax_u.set_xticklabels([f"{bin_centers[t]:.1f}" for t in tick_indices], rotation=0, fontsize=11)

    for cat_i, (s_idx, e_idx, cat_name) in enumerate(category_boundaries):
        ax_u.axhline(e_idx, color='#111111', linewidth=2.5, zorder=4)
        if s_idx > 0:
            ax_u.axhline(s_idx, color='#111111', linewidth=2.5, zorder=4)

    ax_u.set_title(
        "Cortico-Medullary Gradient Transition Architecture (Unannotated)",
        fontsize=13, fontweight='bold', pad=15
    )
    ax_u.set_xlabel("Continuous Depth Axis (0.0 = Outer Cortex ----> 1.0 = Inner Medulla)", fontsize=11, labelpad=10)
    ax_u.set_ylabel(f"Curated Features (N = {len(ordered_features)})", fontsize=11)

    plt.tight_layout()
    unannot_out = output_dir / "cortico_medullary_organized_heatmap_unannotated.png"
    plt.savefig(unannot_out, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {unannot_out.name}")

    # Always save standalone colorbar for the organized heatmap
    save_standalone_colorbar(
        cmap='coolwarm', vmin=0.0, vmax=1.0,
        label='Relative Intensity [0 = Min, 1 = Max]',
        out_dir=output_dir, filename='cbar_organized_heatmap_coolwarm'
    )


def plot_all_features_split_heatmaps(
    df: pd.DataFrame,
    gradient_df: pd.DataFrame,
    output_dir: Path,
    max_features_per_heatmap: int = 160,
    n_bins: int = 50
):
    """
    Renders ALL 469 features across the continuous Cortico-Medullary axis with feature names,
    split across multiple paginated heatmaps (<= 160 features each) without category grouping,
    sorted strictly by gradient magnitude (Spearman rho from Cortex-enriched to Medulla-enriched).
    """
    print(f"\nGenerating complete multi-panel heatmaps for ALL {len(gradient_df)} features...")
    out_sub = output_dir / "all_features_heatmaps"
    os.makedirs(out_sub, exist_ok=True)

    # Sort all features strictly by Spearman rho (from most Cortex-enriched -> most Medulla-enriched)
    # Sort all features strictly by continuous spatial Spearman rho (from most Cortex-enriched -> most Medulla-enriched)
    g_sorted = gradient_df.sort_values(by='mean_spearman_rho', ascending=True).reset_index(drop=True)
    all_features = [f for f in g_sorted['feature'] if f in df.columns]

    # Bin continuous spatial depth into intervals
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    df_clean = df[df['spatial_cm_coordinate'].notna()].copy()
    df_clean['Depth_Bin'] = pd.cut(df_clean['spatial_cm_coordinate'], bins=bin_edges, labels=False, include_lowest=True)

    binned_means = df_clean.groupby('Depth_Bin', observed=False)[all_features].mean().T
    binned_means = binned_means.dropna(axis=1, how='all')

    # Min-max scale per feature row to [0, 1]
    row_min = binned_means.min(axis=1)
    row_max = binned_means.max(axis=1)
    scaled_data = binned_means.sub(row_min, axis=0).div((row_max - row_min).replace(0, np.nan), axis=0)

    # Split into chunks of max_features_per_heatmap (e.g. 157, 156, 156 for 469 total)
    total_feats = len(all_features)
    n_pages = int(np.ceil(total_feats / max_features_per_heatmap))

    for page_idx in range(n_pages):
        start_i = page_idx * max_features_per_heatmap
        end_i = min(total_feats, (page_idx + 1) * max_features_per_heatmap)
        chunk_features = all_features[start_i:end_i]
        chunk_data = scaled_data.loc[chunk_features]

        # Figure sizing: ~0.18 inches per feature row gives crisp, legible text
        fig_h = max(14, len(chunk_features) * 0.18)
        fig, ax = plt.subplots(figsize=(16, fig_h))

        sns.heatmap(
            chunk_data, cmap='coolwarm', ax=ax,
            cbar_kws={'label': 'Relative Intensity [0 = Min, 1 = Max]', 'shrink': 0.35, 'pad': 0.06},
            yticklabels=chunk_features
        )

        ax.tick_params(axis='y', labelsize=8, left=True)
        bin_centers = np.linspace(0.0, 1.0, chunk_data.shape[1])
        tick_indices = np.linspace(0, chunk_data.shape[1] - 1, 6).astype(int)
        ax.set_xticks(tick_indices)
        ax.set_xticklabels([f"{bin_centers[t]:.1f}" for t in tick_indices], rotation=0, fontsize=10)

        # First and last continuous spatial rho values in this chunk for title context
        rho_start = g_sorted.loc[g_sorted['feature'] == chunk_features[0], 'mean_spearman_rho'].values[0]
        rho_end = g_sorted.loc[g_sorted['feature'] == chunk_features[-1], 'mean_spearman_rho'].values[0]

        ax.set_title(
            f"Cortico-Medullary Continuous Gradient Heatmap (Part {page_idx + 1}/{n_pages})\n"
            f"Features {start_i + 1} to {end_i} of {total_feats} | Sorted by Spearman rho: [{rho_start:+.3f} to {rho_end:+.3f}]",
            fontsize=13, fontweight='bold', pad=15
        )
        ax.set_xlabel("Continuous Depth Axis (0.0 = Outer Cortex Edge ----> 1.0 = Inner Medulla)", fontsize=11, labelpad=10)
        ax.set_ylabel(f"Features (N = {len(chunk_features)})", fontsize=11, labelpad=10)

        plt.tight_layout()
        out_png = out_sub / f"all_features_gradient_heatmap_part_{page_idx + 1}_of_{n_pages}.png"
        plt.savefig(out_png, dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved: all_features_heatmaps/{out_png.name}")


# ==============================================================================
# 6. MAIN DRIVER
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="Project cells onto the CM spine and screen per-sample monotonic gradients."
    )
    parser.add_argument("--input", type=str, default=DEFAULT_INPUT_PARQUET, help="Path to input processed parquet")
    parser.add_argument("--output-dir", type=str, default=DEFAULT_OUTPUT_DIR, help="Output directory")
    parser.add_argument("--no-robust", action="store_true", help="Disable per-sample robust scaling")
    parser.add_argument("--skip-plots", action="store_true", help="Skip generating visualization figures")
    parser.add_argument("--pixel-size-um", type=float, default=0.65, help="Physical pixel resolution in µm/px (default: 0.65)")
    parser.add_argument("--min-valid-cells", type=int, default=30, help="Minimum cells for a sample-feature correlation")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    os.makedirs(out_dir, exist_ok=True)

    print("=" * 80)
    print("  Kidney Cortico-Medullary Spatial Gradient Screening Pipeline")
    print("=" * 80)
    print(f"Input file:       {args.input}")
    print(f"Output dir:       {out_dir}")
    print("Analysis unit:   one Sample_ID at a time")
    print("=" * 80)

    t_all = time.time()
    df_raw = pd.read_parquet(args.input)
    print(f"Loaded {df_raw.shape[0]:,d} rows x {df_raw.shape[1]} columns")
    pixel_size_column_present = 'pixel_size_um' in df_raw.columns
    if not pixel_size_column_present:
        df_raw['pixel_size_um'] = float(args.pixel_size_um)
        print(f"Added pixel_size_um={args.pixel_size_um} from --pixel-size-um")

    # Step 1 & 2: Dataset Preparation & Spatial Axis Modeling
    df_prep, features = prepare_gradient_dataset(df_raw, normalize_robust=not args.no_robust)
    print(f"Features for screening: {len(features)}")

    print("\nComputing spatial centers of mass and 1D continuous backbone coordinates...")
    df_proj, sample_backbones = compute_spatial_centers_and_projection(df_prep, pixel_size_um=args.pixel_size_um)

    # Step 3: Statistical Trend Screening, keeping samples independent.
    gradient_df = run_sample_gradient_screening(
        df_proj, features, min_valid=args.min_valid_cells
    )

    # Save statistical ranking results
    parquet_out = out_dir / "cortico_medullary_sample_gradient_ranking.parquet"
    csv_out = out_dir / "cortico_medullary_sample_gradient_ranking.csv"
    gradient_df.to_parquet(parquet_out, index=False)
    gradient_df.to_csv(csv_out, index=False)

    # Save complete projected cell-level dataset with distances and Canonical_Region
    cells_parquet_out = out_dir / "cortico_medullary_projected_cells.parquet"
    cells_csv_out = out_dir / "cortico_medullary_projected_cells.csv"
    if 'pixel_size_um' not in df_proj.columns:
        df_proj['pixel_size_um'] = float(args.pixel_size_um)
    df_proj.to_parquet(cells_parquet_out, index=False)

    df_proj.to_csv(cells_csv_out, index=False)

    uid_report = validate_uids(df_raw, df_proj)
    if uid_report["status"] != "match":
        print(f"UID validation report: {uid_report['status']}")
        print(json.dumps(uid_report, indent=2))
    else:
        print("UID validation report: match")

    config = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "script": "spatial_gradient_analysis.py",
        "spline_version": CM_SPLINE_VERSION,
        "parameters": {
            "input": str(Path(args.input).resolve()),
            "output_dir": str(out_dir.resolve()),
            "normalize_robust": not args.no_robust,
            "skip_plots": args.skip_plots,
            "pixel_size_um_argument": args.pixel_size_um,
            "min_valid_cells": args.min_valid_cells,
            "n_milestones": 10000,
            "distance_column": "spatial_cm_coordinate",
            "spline_boundary_method": "regional median centers extended to outer and inner boundaries",
            "signed_lateral_distance_convention": SIGNED_LATERAL_DISTANCE_CONVENTION,
        },
        "pixel_size": {
            "input_pixel_size_um_column_present": pixel_size_column_present,
            "output_pixel_size_um_added_from_argument": not pixel_size_column_present,
        },
        "uid_validation": uid_report,
        "row_counts": {
            "input": int(len(df_raw)),
            "prepared": int(len(df_prep)),
            "projected": int(len(df_proj)),
        },
    }
    config_out = out_dir / "config.json"
    config_out.write_text(json.dumps(config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n" + "=" * 80)
    print(f"Statistical Screening Complete in {time.time() - t_all:.2f}s!")
    print(f"  Feature Ranking: {parquet_out.name} & {csv_out.name}")
    print(f"  Projected Cells: {cells_parquet_out.name} & {cells_csv_out.name}")
    print(f"  Run Configuration: {config_out.name}")
    print("=" * 80)

    print("\n>>> Strongest per-sample monotonic gradients:")
    print(gradient_df.head(15).to_string(index=False))

    # Step 4: Visualizations
    if not args.skip_plots:
        t_plot = time.time()
        print("\n" + "=" * 80)
        print("  Generating spline backbone and gradient heatmap")
        print("=" * 80)

        # 1. 2D Anatomical Backbone with Centers of Mass
        plot_spatial_anatomical_backbone(df_proj, out_dir, sample_backbones=sample_backbones)

        heatmap_ranking = summarize_sample_gradients(gradient_df)
        plot_gradient_heatmap(df_proj, heatmap_ranking, out_dir, n_bins=50)
        plot_organized_chemical_heatmap(
            df_proj,
            heatmap_ranking,
            out_dir,
            n_bins=50,
        )
        plot_all_features_split_heatmaps(
            df_proj,
            heatmap_ranking,
            out_dir,
            max_features_per_heatmap=160,
            n_bins=50,
        )

        print(f"All Visualizations Generated in {time.time() - t_plot:.2f}s!")
        print("=" * 80)


if __name__ == "__main__":
    main()
