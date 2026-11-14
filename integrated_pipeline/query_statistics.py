"""
query_statistics.py
-------------------
Flexible query and exploration script for statistical outputs generated in:
    C:\\Users\\jvill\\OneDrive - UC San Diego\\integrated_pipeline\\WSI_data\\statistics_outputs

Features:
  1. Overview mode: displays high-level counts and rankings of significant findings across datasets,
     features, and metrics when no specific filter is given.
  2. Metric & Chemical Class query: filter by specific metrics or biological classes using regex
     classification (e.g. VLC-PUFA, AA, DHA, Lyso-PL, Sphingomyelins, Collagen, Redox, etc.).
  3. Feature query: filter by group_by (e.g. Label, Region, VISIUM_cell_identity, VISIUM_cell_state, FIB, FTU),
     facet/facet_name (e.g. Cluster9, inner cortex), or cross-feature comparisons.
  4. Direction & Effect Size reporting: reports Cliff's delta, magnitude, % diff, median difference,
     direction (Higher in A vs B), FDR q-value, and uncorrected p-values.
  5. Exporting: optionally save queried significant results to CSV or Excel.

Can be run as a CLI tool or imported as a Python module/function.
"""

import os
import sys
import re
import argparse
from pathlib import Path
from typing import List, Optional, Union, Dict, Tuple
import pandas as pd
import numpy as np

DEFAULT_BASE_DIR = r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\statistics_outputs"


# ==============================================================================
# 1. BIOLOGICAL & CHEMICAL REGEX CLASSIFICATION (Shared with Spatial Gradient)
# ==============================================================================

def parse_lipid_structure(feature_name: str) -> Tuple[Optional[int], Optional[int]]:
    """
    Extracts total carbon number and total double bonds from a lipid ion name.
    Handles single-tail (e.g. 'PC 40:6') and dual-tail (e.g. 'PE 18:0_22:5') annotations.
    """
    f_clean = str(feature_name).strip()

    # 1. Single tail or summed composition: (PC|PE|PI|PG|PA|PS|SM|CAR) (O-)?40:6
    m1 = re.search(r'\b(?:PC|PE|PI|PG|PA|PS|SM|CAR|CL|LPC|LPE|LPI|LPS|LPG|LPA|PEtOH)\s*(?:O-)?(\d+):(\d+)', f_clean)
    if m1:
        return int(m1.group(1)), int(m1.group(2))

    # 2. Dual-tail notation: 18:0_22:5 or 18:1/22:6
    m2 = re.search(r'\b(?:PC|PE|PI|PG|PA|PS)\s*(?:O-)?(\d+):(\d+)[_/](\d+):(\d+)', f_clean)
    if m2:
        total_c = int(m2.group(1)) + int(m2.group(3))
        total_db = int(m2.group(2)) + int(m2.group(4))
        return total_c, total_db

    # 3. Fallback for free fatty acids or standalone chain: 40:6
    m3 = re.search(r'\b(\d{2}):(\d+)\b', f_clean)
    if m3:
        return int(m3.group(1)), int(m3.group(2))

    return None, None


def classify_chemical_feature(
    feature_name: str,
    min_vlc_carbons: int = 40,
    min_vlc_db: int = 4
) -> str:
    """
    Categorizes mass spectrometry ions and optical metrics into biological classes:
    - VLC-PUFA Phospholipids (>= min_vlc_carbons, >= min_vlc_db)
    - AA (20:4) Phospholipids
    - DHA (22:6) Phospholipids
    - Lysophospholipids (Lyso-PL)
    - Phosphatidylcholines (PC)
    - Phosphatidylethanolamines (PE)
    - Phosphatidylserines (PS)
    - Phosphatidylinositols (PI)
    - Phosphatidylglycerols (PG)
    - Phosphatidic acids (PA)
    - Sphingomyelins (SM)
    - Glycosphingolipids (GlcCer)
    - Cardiolipins (CL)
    - Acylcarnitines (CAR)
    - Collagen Metrics
    - Optical Redox
    - Lipid Ratios
    - Other
    """
    f_clean = str(feature_name).strip()
    f_lower = f_clean.lower()

    if any(k in f_lower for k in ['collagen_thickness', 'collagen_coherence']):
        return 'Collagen Metrics'
    if any(k in f_lower for k in ['redox']):
        return 'Optical Redox'
    if any(k in f_lower for k in ['lipid_unsaturation', 'lipid_to_protein']):
        return 'Lipid Ratios'
    if re.match(r'^(LPC|LPE|LPI|LPS|LPG|LPA)\b', f_clean):
        return 'Lysophospholipids (Lyso-PL)'

    # Extract carbons & double bonds
    carbons, db = parse_lipid_structure(f_clean)

    # Very Long Chain PUFAs (configurable, default: >= C40 and >= 4 double bonds)
    if carbons is not None and db is not None:
        if carbons >= min_vlc_carbons and db >= min_vlc_db:
            return 'VLC-PUFA'

    if '22:6' in f_clean:
        return 'DHA (22:6) Phospholipids'
    if '20:4' in f_clean:
        return 'AA (20:4) Phospholipids'

    # Phospholipid classes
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

    # Sphingo / Carnitine / Cardiolipin
    if re.match(r'^(SHexCer|HexCer|SHeCer|GM)\b', f_clean):
        return 'Glycosphingolipids (GlcCer)'
    if re.match(r'^SM\b', f_clean):
        return 'Sphingomyelins (SM)'
    if re.match(r'^CAR\b', f_clean):
        return 'Acylcarnitines (CAR)'
    if re.match(r'^CL\b', f_clean):
        return 'Cardiolipins (CL)'

    return 'Other'


def add_chemical_annotations(
    df: pd.DataFrame,
    min_vlc_carbons: int = 40,
    min_vlc_db: int = 4
) -> pd.DataFrame:
    """Adds 'chemical_class', 'total_carbons', and 'double_bonds' columns to the dataframe."""
    item_col = "item" if "item" in df.columns else ("Metric" if "Metric" in df.columns else None)
    if not item_col or df.empty:
        return df

    out = df.copy()
    unique_items = out[item_col].dropna().unique()
    
    class_map = {
        item: classify_chemical_feature(item, min_vlc_carbons=min_vlc_carbons, min_vlc_db=min_vlc_db)
        for item in unique_items
    }
    struct_map = {
        item: parse_lipid_structure(item)
        for item in unique_items
    }

    out["chemical_class"] = out[item_col].map(class_map)
    out["total_carbons"] = out[item_col].map(lambda x: struct_map[x][0] if x in struct_map else np.nan)
    out["double_bonds"] = out[item_col].map(lambda x: struct_map[x][1] if x in struct_map else np.nan)

    return out


# ==============================================================================
# 2. DATA LOADING & FILTERING ENGINE
# ==============================================================================

def load_statistics_data(
    base_dir: str = DEFAULT_BASE_DIR,
    target_tests: Optional[List[str]] = None,
    dataset_filters: Optional[List[str]] = None,
    prefer_parquet: bool = True
) -> Dict[str, pd.DataFrame]:
    """
    Loads statistics datasets from the directory.
    Default tests: ['dunns_posthoc_fdr_cliffs_delta', 'kruskal_wallis_results']
    """
    if target_tests is None:
        target_tests = ['dunns_posthoc_fdr_cliffs_delta', 'kruskal_wallis_results']

    base_path = Path(base_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Base statistics directory not found: {base_dir}")

    results = {}
    
    # Subdirectories correspond to analysis contexts
    subdirs = [d for d in base_path.iterdir() if d.is_dir()]
    if dataset_filters:
        dataset_filters_lower = [f.lower() for f in dataset_filters]
        subdirs = [d for d in subdirs if any(f in d.name.lower() for f in dataset_filters_lower)]

    for subdir in subdirs:
        analysis_context = subdir.name
        for test_name in target_tests:
            df = None
            parquet_path = subdir / f"{test_name}.parquet"
            csv_path = subdir / f"{test_name}.csv"

            if prefer_parquet and parquet_path.exists():
                try:
                    df = pd.read_parquet(parquet_path)
                except Exception as e:
                    print(f"Warning: Failed to load {parquet_path}: {e}. Trying CSV...")
            
            if df is None and csv_path.exists():
                try:
                    df = pd.read_csv(csv_path)
                except Exception as e:
                    print(f"Warning: Failed to load {csv_path}: {e}")

            if df is not None:
                df["analysis_context"] = analysis_context
                # Ensure facet column is cleanly represented
                if "facet_name" not in df.columns:
                    df["facet_name"] = np.nan
                if "facet_col" not in df.columns:
                    df["facet_col"] = np.nan

                key = f"{analysis_context}::{test_name}"
                results[key] = df

    return results


def query_significant_results(
    data_dict: Dict[str, pd.DataFrame],
    alpha: float = 0.05,
    use_fdr: bool = True,
    metrics: Optional[List[str]] = None,
    metric_pattern: Optional[str] = None,
    chemical_class: Optional[Union[str, List[str]]] = None,
    min_vlc_carbons: int = 40,
    min_vlc_db: int = 4,
    groups: Optional[List[str]] = None,
    group_mode: str = "any",
    comparison_pattern: Optional[str] = None,
    group_by: Optional[Union[str, List[str]]] = None,
    facets: Optional[List[str]] = None,
    facet_col: Optional[Union[str, List[str]]] = None,
    min_cliffs_delta: Optional[float] = None,
    effect_magnitudes: Optional[List[str]] = None,
    test_type: str = "dunns_posthoc_fdr_cliffs_delta"
) -> pd.DataFrame:
    """
    Query significant results matching criteria across loaded data.
    """
    matched_dfs = []

    for key, df in data_dict.items():
        if test_type and test_type not in key:
            continue

        dff = df.copy()

        # Significance filter
        if test_type == "dunns_posthoc_fdr_cliffs_delta":
            pval_col = "q_fdr_bh" if (use_fdr and "q_fdr_bh" in dff.columns) else "pval_raw"
            if pval_col in dff.columns:
                dff = dff[dff[pval_col] < alpha]
        elif test_type == "kruskal_wallis_results":
            pval_col = "p_unc"
            if pval_col in dff.columns:
                dff = dff[dff[pval_col] < alpha]
        elif "Van_Elteren_p" in dff.columns:
            pval_col = "Van_Elteren_p"
            dff = dff[dff[pval_col] < alpha]

        if dff.empty:
            continue

        # Add chemical annotations
        dff = add_chemical_annotations(dff, min_vlc_carbons=min_vlc_carbons, min_vlc_db=min_vlc_db)

        # Filter by Chemical / Biological Class (e.g. 'VLC-PUFA', 'Lyso-PL', 'AA (20:4)')
        if chemical_class:
            c_list = [chemical_class] if isinstance(chemical_class, str) else chemical_class
            c_patterns = [c.lower() for c in c_list]
            # Match either exact name or substring in chemical_class
            mask = dff["chemical_class"].astype(str).str.lower().apply(
                lambda val: any(pat in val for pat in c_patterns)
            )
            dff = dff[mask]

        if dff.empty:
            continue

        # Filter by Metric / item
        item_col = "item" if "item" in dff.columns else ("Metric" if "Metric" in dff.columns else None)
        if item_col:
            if metrics:
                metrics_lower = [m.lower() for m in metrics]
                dff = dff[dff[item_col].astype(str).str.lower().isin(metrics_lower)]
            elif metric_pattern:
                pattern_list = [p.lower() for p in metric_pattern]
                dff = dff[dff[item_col].astype(str).str.lower().apply(
                    lambda val: any(pat in val for pat in pattern_list)
                )]
        if dff.empty:
            continue

        # Filter by group_by (feature type, e.g., 'Label', 'Region', 'VISIUM_cell_identity', 'FTU')
        if group_by:
            gb_list = [group_by] if isinstance(group_by, str) else group_by
            gb_lower = [g.lower() for g in gb_list]
            if "group_by" in dff.columns:
                dff = dff[dff["group_by"].astype(str).str.lower().isin(gb_lower)]

        # Filter by specific groups in comparison (e.g., 'Cluster9', 'reference', 'degenerative')
        if groups:
            groups_lower = [g.lower() for g in groups]
            if "group_A" in dff.columns and "group_B" in dff.columns:
                in_A = dff["group_A"].astype(str).str.lower().isin(groups_lower)
                in_B = dff["group_B"].astype(str).str.lower().isin(groups_lower)
                if group_mode == "both":
                    mask = in_A & in_B
                else:
                    mask = in_A | in_B
                dff = dff[mask]

        # Filter by comparison substring/regex (e.g., 'cortex')
        if comparison_pattern:
            comp_masks = []
            if "comparison" in dff.columns:
                comp_masks.append(dff["comparison"].astype(str).str.contains(comparison_pattern, case=False, na=False))
            if "group_A" in dff.columns:
                comp_masks.append(dff["group_A"].astype(str).str.contains(comparison_pattern, case=False, na=False))
            if "group_B" in dff.columns:
                comp_masks.append(dff["group_B"].astype(str).str.contains(comparison_pattern, case=False, na=False))
            if comp_masks:
                dff = dff[pd.concat(comp_masks, axis=1).any(axis=1)]

        # Filter by facet_col (e.g., 'Label', 'Region', 'FTU')
        if facet_col:
            fc_list = [facet_col] if isinstance(facet_col, str) else facet_col
            fc_lower = [f.lower() for f in fc_list]
            if "facet_col" in dff.columns:
                dff = dff[dff["facet_col"].astype(str).str.lower().isin(fc_lower)]

        # Filter by facets / facet_name (e.g., 'Cluster9', 'inner cortex')
        if facets:
            facets_lower = [f.lower() for f in facets]
            facet_masks = []
            if "facet_name" in dff.columns:
                facet_masks.append(dff["facet_name"].astype(str).str.lower().isin(facets_lower))
            if "facet" in dff.columns:
                facet_masks.append(dff["facet"].astype(str).str.lower().isin(facets_lower))
            for col in ["Label", "Region", "FTU"]:
                if col in dff.columns:
                    facet_masks.append(dff[col].astype(str).str.lower().isin(facets_lower))
            
            if facet_masks:
                combined_mask = pd.concat(facet_masks, axis=1).any(axis=1)
                dff = dff[combined_mask]

        # Filter by effect size (Cliffs Delta)
        if min_cliffs_delta is not None and "cliffs_delta" in dff.columns:
            dff = dff[dff["cliffs_delta"].abs() >= min_cliffs_delta]

        if effect_magnitudes and "effect_size_magnitude" in dff.columns:
            mags_lower = [m.lower() for m in effect_magnitudes]
            dff = dff[dff["effect_size_magnitude"].astype(str).str.lower().isin(mags_lower)]

        if not dff.empty:
            matched_dfs.append(dff)

    if not matched_dfs:
        return pd.DataFrame()

    out = pd.concat(matched_dfs, ignore_index=True)

    # Add intuitive direction column if posthoc test
    if "cliffs_delta" in out.columns and "group_A" in out.columns and "group_B" in out.columns:
        def get_direction(row):
            cd = row.get("cliffs_delta", np.nan)
            a = row.get("group_A", "A")
            b = row.get("group_B", "B")
            if pd.isna(cd) or cd == 0:
                return "Equal"
            return f"Higher in {a}" if cd > 0 else f"Higher in {b}"
        out["direction"] = out.apply(get_direction, axis=1)

    return out


# ==============================================================================
# 3. OVERVIEW & DISPLAY FORMATTING
# ==============================================================================

def display_overview(
    data_dict: Dict[str, pd.DataFrame],
    alpha: float = 0.05,
    use_fdr: bool = True,
    min_vlc_carbons: int = 40,
    min_vlc_db: int = 4
):
    """
    Prints a structured global overview of significant results across all statistical runs,
    including chemical class breakdowns.
    """
    print("\n" + "=" * 95)
    print(f"📊 STATISTICAL RESULTS OVERVIEW (Threshold: p < {alpha}, {'FDR-adjusted q_fdr_bh' if use_fdr else 'Raw pval'})")
    print("=" * 95)

    summary_rows = []
    posthoc_dfs = []

    for key, df in data_dict.items():
        ctx, test = key.split("::")
        if test == "dunns_posthoc_fdr_cliffs_delta":
            pcol = "q_fdr_bh" if (use_fdr and "q_fdr_bh" in df.columns) else "pval_raw"
            sig_mask = df[pcol] < alpha
            sig_df = df[sig_mask].copy()
            sig_df["analysis_context"] = ctx
            sig_df = add_chemical_annotations(sig_df, min_vlc_carbons=min_vlc_carbons, min_vlc_db=min_vlc_db)
            posthoc_dfs.append(sig_df)

            n_total = len(df)
            n_sig = len(sig_df)
            n_metrics = sig_df["item"].nunique() if ("item" in sig_df.columns and not sig_df.empty) else 0
            
            large_effect = (sig_df["effect_size_magnitude"].str.lower() == "large").sum() if "effect_size_magnitude" in sig_df.columns else 0

            summary_rows.append({
                "Analysis Context": ctx,
                "Total Pairs Tested": n_total,
                "Significant Pairs": n_sig,
                "Sig %": f"{(n_sig / n_total * 100):.1f}%" if n_total > 0 else "0%",
                "Unique Sig Metrics": n_metrics,
                "Large Effects": large_effect
            })

    if summary_rows:
        sum_df = pd.DataFrame(summary_rows)
        print("\n[1] Summary Across Analysis Contexts:")
        print(sum_df.to_string(index=False))

    if posthoc_dfs:
        all_sig = pd.concat(posthoc_dfs, ignore_index=True)

        print("\n[2] Significant Findings by Chemical / Biological Class:")
        class_summary = (
            all_sig.groupby("chemical_class")
            .agg(
                significant_pairs=("item", "count"),
                unique_metrics=("item", "nunique"),
                max_abs_delta=("cliffs_delta", lambda x: f"{x.abs().max():.3f}" if "cliffs_delta" in x else "N/A")
            )
            .sort_values(by="significant_pairs", ascending=False)
        )
        print(class_summary.to_string())

        print("\n[3] Top 10 Metrics with Highest Count of Significant Differences:")
        top_metrics = (
            all_sig.groupby(["item", "chemical_class"])
            .agg(
                sig_count=("item", "count"),
                max_abs_delta=("cliffs_delta", lambda x: f"{x.abs().max():.3f}" if "cliffs_delta" in x else "N/A")
            )
            .sort_values(by="sig_count", ascending=False)
            .head(10)
        )
        print(top_metrics.to_string())

        print("\n[4] Breakdown by Group / Feature Comparisons:")
        if "group_by" in all_sig.columns:
            gb_summary = all_sig.groupby(["analysis_context", "group_by"]).size().reset_index(name="significant_pairs")
            print(gb_summary.to_string(index=False))

    print("\n" + "=" * 95)
    print("💡 Query specific metrics, features, or chemical classes (e.g. --chemical-class VLC-PUFA)")
    print("=" * 95 + "\n")


def format_results_table(df: pd.DataFrame, max_rows: int = 50) -> pd.DataFrame:
    """Selects and formats key statistical and biological columns for clear tabular viewing."""
    key_cols = [
        "analysis_context",
        "item",
        "chemical_class",
        "group_by",
        "facet_name",
        "group_A",
        "group_B",
        "direction",
        "cliffs_delta",
        "effect_size_magnitude",
        "diff",
        "pct_diff",
        "q_fdr_bh",
        "pval_raw"
    ]
    present_cols = [c for c in key_cols if c in df.columns]
    display_df = df[present_cols].copy()

    # Format numeric columns
    if "cliffs_delta" in display_df.columns:
        display_df["cliffs_delta"] = display_df["cliffs_delta"].map(lambda x: f"{x:.3f}" if pd.notnull(x) else "")
    if "diff" in display_df.columns:
        display_df["diff"] = display_df["diff"].map(lambda x: f"{x:.4g}" if pd.notnull(x) else "")
    if "pct_diff" in display_df.columns:
        display_df["pct_diff"] = display_df["pct_diff"].map(lambda x: f"{x:.1f}%" if pd.notnull(x) else "")
    if "q_fdr_bh" in display_df.columns:
        display_df["q_fdr_bh"] = display_df["q_fdr_bh"].map(lambda x: f"{x:.3e}" if pd.notnull(x) else "")
    if "pval_raw" in display_df.columns:
        display_df["pval_raw"] = display_df["pval_raw"].map(lambda x: f"{x:.3e}" if pd.notnull(x) else "")

    return display_df.head(max_rows)


# ==============================================================================
# 4. CLI PARSER & ENTRYPOINT
# ==============================================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Query and explore significant statistical outputs (p < 0.05, effect sizes, biological classes)."
    )
    parser.add_argument(
        "--base-dir",
        type=str,
        default=DEFAULT_BASE_DIR,
        help="Path to statistics_outputs directory"
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=0.05,
        help="Significance threshold (default: 0.05)"
    )
    parser.add_argument(
        "--raw-p",
        action="store_true",
        help="Use uncorrected pval_raw instead of FDR q_fdr_bh"
    )
    parser.add_argument(
        "--metric",
        nargs="+",
        help="Exact metric name(s) to query (e.g., 'LPE 18:2 (-H)')"
    )
    parser.add_argument(
        "--metric-pattern",
        type=str,
        help="Substring or regex pattern for metric (e.g., 'LPE', 'PC', '504')"
    )
    parser.add_argument(
        "--chemical-class",
        nargs="+",
        help="Biological/lipid class (e.g. VLC-PUFA, 'AA (20:4)', Lyso-PL, SM, PC, PE, Collagen, Redox)"
    )
    parser.add_argument(
        "--min-vlc-carbons",
        type=int,
        default=40,
        help="Minimum carbon threshold for VLC-PUFA classification (default: 40)"
    )
    parser.add_argument(
        "--min-vlc-db",
        type=int,
        default=4,
        help="Minimum double bonds for VLC-PUFA classification (default: 4)"
    )
    parser.add_argument(
        "--group-by",
        nargs="+",
        help="Filter by feature grouping (e.g. Label, Region, VISIUM_cell_identity, VISIUM_cell_state, FIB, FTU)"
    )
    parser.add_argument(
        "--facet-col",
        nargs="+",
        help="Filter by facet feature type (e.g. Label, Region, FTU)"
    )
    parser.add_argument(
        "--facets",
        nargs="+",
        help="Filter by specific facet/subgroup name (e.g. Cluster9, 'inner cortex', 'Glom')"
    )
    parser.add_argument(
        "--groups",
        nargs="+",
        help="Filter by group names in comparison (e.g. 'Cluster9', 'reference', 'degenerative')"
    )
    parser.add_argument(
        "--group-mode",
        choices=["any", "both"],
        default="any",
        help="Whether 'any' (at least one) or 'both' groups in comparison must match --groups"
    )
    parser.add_argument(
        "--comparison-pattern",
        type=str,
        help="Substring or regex pattern for comparison column (e.g., 'cortex', 'Glom')"
    )
    parser.add_argument(
        "--min-cliffs-delta",
        type=float,
        help="Filter for minimum absolute effect size (Cliff's Delta)"
    )
    parser.add_argument(
        "--effect-magnitude",
        nargs="+",
        choices=["Large", "Medium", "Small", "Negligible"],
        help="Filter by effect size qualitative magnitude"
    )
    parser.add_argument(
        "--context",
        nargs="+",
        help="Filter by analysis directory name (e.g. 'label_region', 'VISIUM_cell_identity')"
    )
    parser.add_argument(
        "--test-type",
        type=str,
        default="dunns_posthoc_fdr_cliffs_delta",
        choices=["dunns_posthoc_fdr_cliffs_delta", "kruskal_wallis_results", "stratified_replicate_wilcoxon"],
        help="Statistical test to query (default: dunns_posthoc_fdr_cliffs_delta)"
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=50,
        help="Maximum rows to print to console (default: 50)"
    )
    parser.add_argument(
        "--export-csv",
        type=str,
        help="Export full matched query results to a CSV file"
    )
    parser.add_argument(
        "--overview",
        action="store_true",
        help="Force printing global overview regardless of filters"
    )

    return parser.parse_args()


def main():
    args = parse_args()

    use_fdr = not args.raw_p
    has_filter = any([
        args.metric,
        args.metric_pattern,
        args.chemical_class,
        args.group_by,
        args.facet_col,
        args.facets,
        args.groups,
        args.comparison_pattern,
        args.min_cliffs_delta is not None,
        args.effect_magnitude,
        args.context
    ])

    print(f"\n📂 Loading statistical outputs from:\n   {args.base_dir}")
    data = load_statistics_data(
        base_dir=args.base_dir,
        target_tests=[args.test_type],
        dataset_filters=args.context
    )

    if not data:
        print("❌ No data loaded. Please verify the base path or context filter.")
        return

    # If no filters supplied, or if --overview requested, print comprehensive summary
    if not has_filter or args.overview:
        display_overview(
            data,
            alpha=args.alpha,
            use_fdr=use_fdr,
            min_vlc_carbons=args.min_vlc_carbons,
            min_vlc_db=args.min_vlc_db
        )
        if not has_filter:
            return

    # Execute specific query
    print(f"\n🔍 Executing query with filters:")
    if args.metric:
        print(f"   • Metrics: {args.metric}")
    if args.metric_pattern:
        print(f"   • Metric Pattern: '{args.metric_pattern}'")
    if args.chemical_class:
        print(f"   • Chemical Class: {args.chemical_class}")
    if args.group_by:
        print(f"   • group_by: {args.group_by}")
    if args.facet_col:
        print(f"   • facet_col: {args.facet_col}")
    if args.facets:
        print(f"   • facets: {args.facets}")
    if args.groups:
        print(f"   • comparison groups: {args.groups} (mode: {args.group_mode})")
    if args.comparison_pattern:
        print(f"   • comparison pattern: '{args.comparison_pattern}'")
    if args.min_cliffs_delta:
        print(f"   • min |Cliff's Delta|: {args.min_cliffs_delta}")
    if args.effect_magnitude:
        print(f"   • Effect Magnitude: {args.effect_magnitude}")
    print(f"   • Threshold: p < {args.alpha} ({'FDR q_fdr_bh' if use_fdr else 'Raw pval'})\n")

    filtered_df = query_significant_results(
        data_dict=data,
        alpha=args.alpha,
        use_fdr=use_fdr,
        metrics=args.metric,
        metric_pattern=args.metric_pattern,
        chemical_class=args.chemical_class,
        min_vlc_carbons=args.min_vlc_carbons,
        min_vlc_db=args.min_vlc_db,
        groups=args.groups,
        group_mode=args.group_mode,
        comparison_pattern=args.comparison_pattern,
        group_by=args.group_by,
        facets=args.facets,
        facet_col=args.facet_col,
        min_cliffs_delta=args.min_cliffs_delta,
        effect_magnitudes=args.effect_magnitude,
        test_type=args.test_type
    )

    total_matches = len(filtered_df)
    print(f"✅ Found {total_matches:,} significant pairwise results matching your criteria.")

    if total_matches > 0:
        display_table = format_results_table(filtered_df, max_rows=args.max_rows)
        print("\n" + display_table.to_string(index=False))

        if total_matches > args.max_rows:
            print(f"\n... (showing first {args.max_rows} of {total_matches:,} rows)")

        if args.export_csv:
            out_path = Path(args.export_csv)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            filtered_df.to_csv(out_path, index=False)
            print(f"\n💾 Full results successfully exported to: {out_path.resolve()}")


if __name__ == "__main__":
    main()
