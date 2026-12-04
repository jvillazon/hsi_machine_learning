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

DEFAULT_BASE_DIR = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/AF_FTU_statistics_output"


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
    Default tests: ['dunns_posthoc_fdr_by_cliffs_delta', 'kruskal_wallis_results']
    """
    if target_tests is None:
        target_tests = ['dunns_posthoc_fdr_by_cliffs_delta', 'kruskal_wallis_results']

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
            if test_name == "dunns_posthoc_fdr_by_cliffs_delta":
                candidates = ["dunns_posthoc_fdr_by_cliffs_delta", "dunns_posthoc_fdr_cliffs_delta"]
            elif test_name == "dunns_posthoc_fdr_cliffs_delta":
                candidates = ["dunns_posthoc_fdr_cliffs_delta", "dunns_posthoc_fdr_by_cliffs_delta"]
            else:
                candidates = [test_name]

            for cand in candidates:
                parquet_path = subdir / f"{cand}.parquet"
                csv_path = subdir / f"{cand}.csv"

                if prefer_parquet and parquet_path.exists():
                    try:
                        df = pd.read_parquet(parquet_path)
                        break
                    except Exception as e:
                        print(f"Warning: Failed to load {parquet_path}: {e}. Trying CSV...")
                
                if df is None and csv_path.exists():
                    try:
                        df = pd.read_csv(csv_path)
                        break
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


def _resolve_pval_col(df: pd.DataFrame, use_fdr: bool = True) -> str:
    if use_fdr:
        if "q_fdr_by" in df.columns:
            return "q_fdr_by"
        if "q_fdr_bh" in df.columns:
            return "q_fdr_bh"
    return "pval_raw"


def query_significant_results(
    data_dict: Union[Dict[str, pd.DataFrame], pd.DataFrame],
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
    test_type: str = "dunns_posthoc_fdr_by_cliffs_delta",
    analysis_context: Optional[Union[str, List[str]]] = None,
    filter_both_zero: bool = False,
) -> pd.DataFrame:
    """
    Query significant results matching criteria across loaded data.
    """
    if isinstance(data_dict, pd.DataFrame):
        context = (
            str(data_dict["analysis_context"].iloc[0])
            if "analysis_context" in data_dict.columns and not data_dict.empty
            else (analysis_context if isinstance(analysis_context, str) else "custom")
        )
        data_dict = {f"{context}::{test_type}": data_dict}

    matched_dfs = []

    for key, df in data_dict.items():
        if test_type and test_type not in key:
            continue

        dff = df.copy()
        if filter_both_zero and "median(A)" in dff.columns and "median(B)" in dff.columns:
            dff = dff[~((dff["median(A)"] == 0) & (dff["median(B)"] == 0))]
        if analysis_context:
            context_values = (
                [analysis_context]
                if isinstance(analysis_context, str)
                else analysis_context
            )
            context_lower = [str(value).lower() for value in context_values]
            context_name = str(
                dff["analysis_context"].iloc[0]
                if "analysis_context" in dff.columns and not dff.empty
                else key.split("::", 1)[0]
            ).lower()
            if not any(
                value == context_name or value in context_name
                for value in context_lower
            ):
                continue

        # Significance filter (alpha >= 1.0 or None disables p-value filtering, e.g. for majority summaries)
        if alpha is not None and alpha < 1.0:
            if test_type in ["dunns_posthoc_fdr_by_cliffs_delta", "dunns_posthoc_fdr_cliffs_delta"]:
                pval_col = _resolve_pval_col(dff, use_fdr=use_fdr)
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


def query_directional_majority(
    data_dict: Dict[str, pd.DataFrame],
    target_groups: Union[str, List[str]],
    direction: str = "higher",
    majority_threshold: float = 0.80,
    alpha: float = 0.05,
    use_fdr: bool = True,
    min_cliffs_delta: Optional[float] = None,
    analysis_context: Optional[Union[str, List[str]]] = None,
    **query_filters,
) -> pd.DataFrame:
    """
    Find items/groups directionally significant against a majority of peers.

    The query first retrieves all pairwise rows (including nonsignificant rows)
    so missing or nonsignificant comparisons count against the majority. It then
    reports one row per item, analysis context, facet, and target group.

    ``target_groups`` are values of ``group_A``/``group_B`` such as ``"Glom"``.
    ``direction`` must be ``"higher"``, ``"lower"``, or ``"any"``.
    Additional filters are passed to ``query_significant_results``.
    """
    if direction not in {"higher", "lower", "any"}:
        raise ValueError("direction must be 'higher', 'lower', or 'any'.")
    if not 0 < majority_threshold <= 1:
        raise ValueError("majority_threshold must be in the interval (0, 1].")

    targets = (
        [target_groups] if isinstance(target_groups, str) else list(target_groups)
    )
    target_lower = {str(value).lower() for value in targets}
    all_pairs = query_significant_results(
        data_dict=data_dict,
        alpha=1.0,
        use_fdr=use_fdr,
        groups=targets,
        group_mode="any",
        analysis_context=analysis_context,
        **query_filters,
    )
    if all_pairs.empty:
        return pd.DataFrame()

    rows = []
    for _, row in all_pairs.iterrows():
        group_a = str(row.get("group_A", ""))
        group_b = str(row.get("group_B", ""))
        a_is_target = group_a.lower() in target_lower
        b_is_target = group_b.lower() in target_lower
        if a_is_target == b_is_target:
            continue

        target = group_a if a_is_target else group_b
        counterpart = group_b if a_is_target else group_a
        delta = pd.to_numeric(row.get("cliffs_delta"), errors="coerce")
        if pd.isna(delta):
            continue
        target_delta = float(delta if a_is_target else -delta)
        fdr_val = row.get("q_fdr_by") if row.get("q_fdr_by") is not None else row.get("q_fdr_bh")
        p_value = (
            pd.to_numeric(fdr_val, errors="coerce")
            if use_fdr
            else pd.to_numeric(row.get("pval_raw"), errors="coerce")
        )
        significant = bool(pd.notna(p_value) and p_value < alpha)
        if min_cliffs_delta is not None:
            significant = significant and abs(target_delta) >= min_cliffs_delta

        rows.append({
            "analysis_context": row.get("analysis_context"),
            "item": row.get("item"),
            "facet_col": row.get("facet_col"),
            "facet_name": row.get("facet_name"),
            "target_group": target,
            "counterpart_group": counterpart,
            "target_cliffs_delta": target_delta,
            "q_fdr_by": row.get("q_fdr_by"),
            "q_fdr_bh": row.get("q_fdr_bh"),
            "pval_raw": row.get("pval_raw"),
            "target_is_significantly_higher": significant and target_delta > 0,
            "target_is_significantly_lower": significant and target_delta < 0,
        })

    directed = pd.DataFrame(rows)
    if directed.empty:
        return directed

    group_cols = [
        "analysis_context", "item", "facet_col", "facet_name", "target_group"
    ]
    summaries = []
    for keys, group in directed.groupby(group_cols, dropna=False):
        higher = group["target_is_significantly_higher"]
        lower = group["target_is_significantly_lower"]
        higher_fraction = float(higher.mean())
        lower_fraction = float(lower.mean())
        higher_majority = higher_fraction >= majority_threshold
        lower_majority = lower_fraction >= majority_threshold
        if direction == "higher" and not higher_majority:
            continue
        if direction == "lower" and not lower_majority:
            continue
        if direction == "any" and not (higher_majority or lower_majority):
            continue

        summary = dict(zip(group_cols, keys))
        summary.update({
            "n_counterparts": int(len(group)),
            "n_significantly_higher": int(higher.sum()),
            "fraction_significantly_higher": higher_fraction,
            "n_significantly_lower": int(lower.sum()),
            "fraction_significantly_lower": lower_fraction,
            "majority_direction": (
                "higher" if higher_majority and not lower_majority
                else "lower" if lower_majority and not higher_majority
                else "mixed"
            ),
            "counterparts": ", ".join(sorted(group["counterpart_group"].unique())),
        })
        summaries.append(summary)

    return pd.DataFrame(summaries).sort_values(
        ["analysis_context", "item", "target_group"]
    ).reset_index(drop=True)


def generic_directional_comparison_summary(
    data,
    target_groups,
    counterpart_groups=None,
    *,
    direction="any",
    majority_threshold=0.80,
    group_by="Label",
    facet_col=None,
    facets=None,
    metric_pattern=None,
    analysis_context=None,
    alpha=0.05,
    use_fdr=True,
    min_cliffs_delta=0.147,
    filter_both_zero=False,
):
    """
    Summarize directional pairwise comparisons from a target-group perspective.

    Pairwise detail is canonicalized as target versus counterpart:
    ``group_A`` is always the target, ``group_B`` is always the counterpart,
    and target-oriented effects are positive when the target is higher and
    negative when the target is lower.
    """
    if isinstance(target_groups, str):
        target_groups = [target_groups]
    if isinstance(counterpart_groups, str):
        counterpart_groups = [counterpart_groups]
    elif counterpart_groups is not None and len(counterpart_groups) == 0:
        counterpart_groups = None
    if direction not in {"higher", "lower", "any"}:
        raise ValueError("direction must be 'higher', 'lower', or 'any'")
    if not 0 < majority_threshold <= 1:
        raise ValueError("majority_threshold must be in (0, 1]")

    target_lookup = {
        str(value).strip().lower(): str(value)
        for value in target_groups
    }

    pairs = query_significant_results(
        data_dict=data,
        alpha=1.0,
        use_fdr=use_fdr,
        groups=target_groups,
        group_mode="any",
        group_by=group_by,
        metric_pattern=metric_pattern,
        analysis_context=analysis_context,
        facet_col=facet_col,
        facets=facets,
        test_type="dunns_posthoc_fdr_by_cliffs_delta",
        filter_both_zero=filter_both_zero,
    )
    if pairs.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    counterpart_lookup = None
    if counterpart_groups is not None:
        counterpart_lookup = {
            str(value).strip().lower()
            for value in counterpart_groups
        }

    detail_rows = []
    for _, row in pairs.iterrows():
        raw_group_a = str(row.get("group_A", "")).strip()
        raw_group_b = str(row.get("group_B", "")).strip()
        raw_a_lower = raw_group_a.lower()
        raw_b_lower = raw_group_b.lower()

        if raw_a_lower in target_lookup:
            target = target_lookup[raw_a_lower]
            counterpart = raw_group_b
            target_is_a = True
        elif raw_b_lower in target_lookup:
            target = target_lookup[raw_b_lower]
            counterpart = raw_group_a
            target_is_a = False
        else:
            continue

        if (
            counterpart_lookup is not None
            and counterpart.strip().lower() not in counterpart_lookup
        ):
            continue

        raw_delta = pd.to_numeric(
            pd.Series([row.get("cliffs_delta")]),
            errors="coerce",
        ).iloc[0]
        target_delta = (
            float(raw_delta)
            if target_is_a
            else -float(raw_delta)
            if pd.notna(raw_delta)
            else np.nan
        )

        raw_diff = pd.to_numeric(
            pd.Series([row.get("diff")]),
            errors="coerce",
        ).iloc[0]
        if pd.notna(raw_diff):
            target_diff = float(raw_diff) if target_is_a else -float(raw_diff)
        else:
            raw_median_a = pd.to_numeric(
                pd.Series([row.get("median(A)")]),
                errors="coerce",
            ).iloc[0]
            raw_median_b = pd.to_numeric(
                pd.Series([row.get("median(B)")]),
                errors="coerce",
            ).iloc[0]
            if target_is_a:
                target_median = raw_median_a
                counterpart_median = raw_median_b
            else:
                target_median = raw_median_b
                counterpart_median = raw_median_a
            target_diff = (
                float(target_median - counterpart_median)
                if pd.notna(target_median) and pd.notna(counterpart_median)
                else np.nan
            )

        fdr_val = row.get("q_fdr_by") if row.get("q_fdr_by") is not None else row.get("q_fdr_bh")
        p_value = pd.to_numeric(
            pd.Series([
                fdr_val
                if use_fdr
                else row.get("pval_raw")
            ]),
            errors="coerce",
        ).iloc[0]
        raw_p = pd.to_numeric(
            pd.Series([row.get("pval_raw")]),
            errors="coerce",
        ).iloc[0]

        if target_is_a:
            target_median = row.get("median(A)")
            counterpart_median = row.get("median(B)")
            target_n = row.get("N(A)")
            counterpart_n = row.get("N(B)")
        else:
            target_median = row.get("median(B)")
            counterpart_median = row.get("median(A)")
            target_n = row.get("N(B)")
            counterpart_n = row.get("N(A)")

        canonical = row.to_dict()
        canonical.update({
            "original_group_A": raw_group_a,
            "original_group_B": raw_group_b,
            "original_cliffs_delta": float(raw_delta)
            if pd.notna(raw_delta)
            else np.nan,
            "original_median_diff": float(raw_diff)
            if pd.notna(raw_diff)
            else np.nan,
            "group_A": target,
            "group_B": counterpart,
            "A": target,
            "B": counterpart,
            "N(A)": target_n,
            "N(B)": counterpart_n,
            "median(A)": target_median,
            "median(B)": counterpart_median,
            "comparison": f"{target} vs {counterpart}",
            "cliffs_delta": target_delta,
            "diff": target_diff,
            "target_group": target,
            "counterpart_group": counterpart,
            "target_cliffs_delta": target_delta,
            "target_median_diff": target_diff,
            "pval_raw": raw_p,
            "p_value_for_direction": p_value,
        })
        detail_rows.append(canonical)

    detail = pd.DataFrame(detail_rows)
    if detail.empty:
        return pd.DataFrame(), pd.DataFrame(), pd.DataFrame()

    detail["is_significant"] = (
        detail["p_value_for_direction"].notna()
        & detail["p_value_for_direction"].lt(alpha)
        & detail["target_cliffs_delta"].abs().ge(min_cliffs_delta)
    )
    detail["pair_direction"] = np.where(
        detail["target_cliffs_delta"] > 0,
        "higher",
        np.where(detail["target_cliffs_delta"] < 0, "lower", "equal"),
    )

    grouping_columns = [
        "item",
        "target_group",
        "analysis_context",
        "facet_col",
        "facet_name",
    ]
    majority_rows = []

    for keys, group in detail.groupby(grouping_columns, dropna=False):
        n_total = int(group["counterpart_group"].nunique())
        n_higher = int(
            (
                group["is_significant"]
                & (group["pair_direction"] == "higher")
            ).sum()
        )
        n_lower = int(
            (
                group["is_significant"]
                & (group["pair_direction"] == "lower")
            ).sum()
        )
        fraction_higher = n_higher / n_total if n_total else 0.0
        fraction_lower = n_lower / n_total if n_total else 0.0

        if direction == "higher":
            qualifies = fraction_higher >= majority_threshold
            majority_direction = "higher"
        elif direction == "lower":
            qualifies = fraction_lower >= majority_threshold
            majority_direction = "lower"
        else:
            qualifies = (
                fraction_higher >= majority_threshold
                or fraction_lower >= majority_threshold
            )
            if fraction_higher >= majority_threshold:
                majority_direction = "higher"
            elif fraction_lower >= majority_threshold:
                majority_direction = "lower"
            else:
                majority_direction = "mixed"

        if qualifies:
            majority_rows.append({
                **dict(zip(grouping_columns, keys)),
                "majority_direction": majority_direction,
                "n_total_comparisons": n_total,
                "n_significantly_higher": n_higher,
                "n_significantly_lower": n_lower,
                "fraction_significantly_higher": fraction_higher,
                "fraction_significantly_lower": fraction_lower,
            })

    majority = pd.DataFrame(majority_rows)
    if majority.empty:
        return majority, detail, detail[
            ~detail["is_significant"]
        ].copy()

    merge_columns = [
        "_merge_item",
        "_merge_target",
        "_merge_context",
        "_merge_facet_col",
        "_merge_facet_name",
    ]

    def norm(value):
        return str(value).strip().lower() if pd.notna(value) else ""

    detail["_merge_item"] = detail["item"].map(norm)
    detail["_merge_target"] = detail["target_group"].map(norm)
    detail["_merge_context"] = detail["analysis_context"].map(norm)
    detail["_merge_facet_col"] = detail["facet_col"].map(norm)
    detail["_merge_facet_name"] = detail["facet_name"].map(norm)

    majority["_merge_item"] = majority["item"].map(norm)
    majority["_merge_target"] = majority["target_group"].map(norm)
    majority["_merge_context"] = majority["analysis_context"].map(norm)
    majority["_merge_facet_col"] = majority["facet_col"].map(norm)
    majority["_merge_facet_name"] = majority["facet_name"].map(norm)

    detail = detail.merge(
        majority[
            merge_columns
            + [
                "majority_direction",
                "n_total_comparisons",
                "n_significantly_higher",
                "n_significantly_lower",
                "fraction_significantly_higher",
                "fraction_significantly_lower",
            ]
        ],
        on=merge_columns,
        how="inner",
    ).drop(columns=merge_columns)

    detail["follows_majority"] = (
        detail["is_significant"]
        & (detail["pair_direction"] == detail["majority_direction"])
    )
    detail["is_contrary"] = (
        detail["is_significant"]
        & (detail["pair_direction"] != detail["majority_direction"])
        & detail["pair_direction"].isin(["higher", "lower"])
    )
    detail["is_nonsignificant_or_below_effect"] = ~detail["is_significant"]
    detail["comparison_status"] = np.select(
        [
            detail["follows_majority"],
            detail["is_contrary"],
        ],
        [
            "majority_direction",
            "contrary_direction",
        ],
        default="nonsignificant_or_below_effect",
    )

    summary_rows = []
    summary_group_columns = grouping_columns + ["majority_direction"]
    for keys, group in detail.groupby(summary_group_columns, dropna=False):
        key_values = dict(zip(summary_group_columns, keys))
        following = group[group["follows_majority"]].copy()
        contrary = group[group["is_contrary"]].copy()
        weaker = group[group["is_nonsignificant_or_below_effect"]].copy()
        if following.empty:
            continue

        smallest_delta_row = following.loc[
            following["target_cliffs_delta"].abs().idxmin()
        ]
        valid_diffs = following[following["target_median_diff"].notna()]
        if valid_diffs.empty:
            smallest_diff = np.nan
            smallest_diff_comparison = None
        else:
            smallest_diff_row = valid_diffs.loc[
                valid_diffs["target_median_diff"].abs().idxmin()
            ]
            smallest_diff = smallest_diff_row["target_median_diff"]
            smallest_diff_comparison = smallest_diff_row["comparison"]
        weakest_q_row = following.loc[
            following["p_value_for_direction"].idxmax()
        ]

        summary_rows.append({
            **key_values,
            "n_total_comparisons": int(group["counterpart_group"].nunique()),
            "n_following_majority": int(len(following)),
            "n_contrary": int(len(contrary)),
            "n_nonsignificant_or_below_effect": int(len(weaker)),
            "fraction_following_majority": len(following) / len(group),
            "following_comparisons": "; ".join(
                sorted(following["comparison"].unique())
            ),
            "contrary_comparisons": "; ".join(
                sorted(contrary["comparison"].unique())
            ) or "(None)",
            "nonqualifying_comparisons": "; ".join(
                sorted(weaker["comparison"].unique())
            ) or "(None)",
            "minimum_abs_cliffs_delta": float(
                abs(smallest_delta_row["target_cliffs_delta"])
            ),
            "minimum_directional_cliffs_delta": float(
                smallest_delta_row["target_cliffs_delta"]
            ),
            "weakest_cliffs_delta_comparison":
                smallest_delta_row["comparison"],
            "minimum_median_diff": (
                float(smallest_diff)
                if pd.notna(smallest_diff)
                else np.nan
            ),
            "minimum_abs_median_diff": (
                float(abs(smallest_diff))
                if pd.notna(smallest_diff)
                else np.nan
            ),
            "smallest_median_diff_comparison": smallest_diff_comparison,
            "weakest_q_value": float(
                weakest_q_row["p_value_for_direction"]
            ),
            "weakest_q_comparison": weakest_q_row["comparison"],
        })

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values(
            ["analysis_context", "item", "target_group", "facet_name"]
        ).reset_index(drop=True)

    contrary_pairs = detail[
        detail["is_contrary"]
        | detail["is_nonsignificant_or_below_effect"]
    ].copy()
    detail = detail.sort_values(
        ["analysis_context", "item", "target_group", "counterpart_group"],
        na_position="last",
    ).reset_index(drop=True)
    contrary_pairs = contrary_pairs.sort_values(
        ["analysis_context", "item", "target_group", "counterpart_group"],
        na_position="last",
    ).reset_index(drop=True)

    return summary, detail, contrary_pairs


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
    print(f"📊 STATISTICAL RESULTS OVERVIEW (Threshold: p < {alpha}, {'FDR-adjusted' if use_fdr else 'Raw pval'})")
    print("=" * 95)

    summary_rows = []
    posthoc_dfs = []

    for key, df in data_dict.items():
        ctx, test = key.split("::")
        if test in ["dunns_posthoc_fdr_by_cliffs_delta", "dunns_posthoc_fdr_cliffs_delta"]:
            pcol = _resolve_pval_col(df, use_fdr=use_fdr)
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
        "q_fdr_by",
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
    if "q_fdr_by" in display_df.columns:
        display_df["q_fdr_by"] = display_df["q_fdr_by"].map(lambda x: f"{x:.3e}" if pd.notnull(x) else "")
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
        help="Use uncorrected pval_raw instead of FDR"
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
        default="dunns_posthoc_fdr_by_cliffs_delta",
        choices=["dunns_posthoc_fdr_by_cliffs_delta", "dunns_posthoc_fdr_cliffs_delta", "kruskal_wallis_results", "stratified_replicate_wilcoxon"],
        help="Statistical test to query (default: dunns_posthoc_fdr_by_cliffs_delta)"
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
    print(f"   • Threshold: p < {args.alpha} ({'FDR-adjusted' if use_fdr else 'Raw pval'})\n")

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
