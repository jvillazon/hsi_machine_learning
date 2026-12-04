#!/usr/bin/env python3
"""
Identify variables/groups (A) that are statistically (and biologically, when
Cliff's delta is available) significantly HIGHER or LOWER than >= 80% (or a
configurable threshold) of their paired comparison groups (B) for each item
and/or (item, facet) pair in post-hoc results (.csv or .parquet).

Supports both parametric (Games-Howell) and nonparametric (Dunn's post-hoc with
BY-FDR and Cliff's delta) outputs, and can also provide a pair-level overview
of significant pairs.
"""

import argparse
import os
from typing import Iterable, Optional, Tuple, Union

import numpy as np
import pandas as pd


DEFAULT_CLIFFS_DELTA_THRESH = 0.147


def _resolve_p_column(df: pd.DataFrame, p_col: str = "auto") -> str:
    """Resolve which p-value / FDR-adjusted q-value column to use."""
    if p_col != "auto":
        if p_col not in df.columns:
            raise ValueError(f"Requested p-value column '{p_col}' not found in columns: {list(df.columns)}")
        return p_col

    for candidate in ("q_fdr_by", "q_fdr_bh", "pval", "pval_raw"):
        if candidate in df.columns:
            return candidate
    raise ValueError("No p-value/q-value column found (expected one of q_fdr_by, q_fdr_bh, pval, pval_raw).")


def _resolve_direction_column(df: pd.DataFrame, direction_by: str = "auto") -> str:
    """Resolve which signed metric determines higher/lower direction."""
    if direction_by != "auto":
        if direction_by not in df.columns:
            raise ValueError(f"Requested direction column '{direction_by}' not found in columns.")
        return direction_by

    if "cliffs_delta" in df.columns and df["cliffs_delta"].notna().any():
        return "cliffs_delta"
    if "diff" in df.columns:
        return "diff"
    raise ValueError("No direction column found (expected 'cliffs_delta' or 'diff').")


def load_results(path: str) -> pd.DataFrame:
    """Load parametric or nonparametric post-hoc results (.csv or .parquet)."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"File not found: {path}")

    lower_path = path.lower()
    if lower_path.endswith(".csv"):
        df = pd.read_csv(path, low_memory=False)
    elif lower_path.endswith(".parquet"):
        df = pd.read_parquet(path)
    else:
        raise ValueError(f"Unsupported file type: {path} (expected .csv or .parquet)")

    numeric_cols = (
        "pval",
        "pval_raw",
        "q_fdr_bh",
        "q_fdr_by",
        "diff",
        "cliffs_delta",
        "mean(A)",
        "mean(B)",
        "median(A)",
        "median(B)",
    )
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "diff" not in df.columns:
        if "mean(A)" in df.columns and "mean(B)" in df.columns:
            df["diff"] = df["mean(A)"] - df["mean(B)"]
        elif "median(A)" in df.columns and "median(B)" in df.columns:
            df["diff"] = df["median(A)"] - df["median(B)"]

    return df


def load_games_howell_results(csv_path: str) -> pd.DataFrame:
    """Backwards-compatible alias for load_results()."""
    return load_results(csv_path)


def _apply_filters(
    df: pd.DataFrame,
    item_filter: Optional[Union[str, Iterable[str]]] = None,
    facet_filter: Optional[str] = None,
) -> Tuple[pd.DataFrame, bool]:
    """Filter DataFrame by item substrings and optional facet."""
    data = df.copy()

    if item_filter is not None:
        if isinstance(item_filter, str):
            item_terms = [item_filter.lower()]
        else:
            item_terms = [str(item).lower() for item in item_filter]
        item_series = data["item"].astype(str).str.lower()
        mask = pd.Series(False, index=data.index)
        for term in item_terms:
            mask = mask | item_series.str.contains(term, regex=False, na=False)
        data = data[mask]

    has_facets = "facet" in data.columns and data["facet"].notna().any()
    if facet_filter is not None:
        if "facet" not in data.columns:
            data = data.iloc[0:0]
        else:
            data = data[data["facet"].astype(str) == str(facet_filter)]

    return data, has_facets


def _build_directed_comparisons(
    data: pd.DataFrame,
    has_facets: bool,
    alpha: float,
    p_col: str,
    min_cliffs_delta: Optional[float],
    direction_col: str,
) -> pd.DataFrame:
    """Vectorized expansion of pairwise rows into directed X -> Y comparisons."""
    has_cliffs = "cliffs_delta" in data.columns and data["cliffs_delta"].notna().any()
    use_cliffs_gate = has_cliffs and (min_cliffs_delta is not None) and (min_cliffs_delta > 0)

    p_vals = data[p_col]
    is_stat_sig = p_vals.notna() & (p_vals < alpha)

    if use_cliffs_gate:
        delta_vals = data["cliffs_delta"]
        is_bio_sig = delta_vals.notna() & (delta_vals.abs() >= min_cliffs_delta)
        is_qualifying = is_stat_sig & is_bio_sig
    else:
        delta_vals = data["cliffs_delta"] if "cliffs_delta" in data.columns else np.nan
        is_bio_sig = pd.Series(True, index=data.index)
        is_qualifying = is_stat_sig

    dir_vals = data[direction_col]
    diff_vals = data["diff"] if "diff" in data.columns else np.nan
    facet_vals = data["facet"].fillna("All") if has_facets else "All"

    a_col = data["A"].astype(str)
    b_col = data["B"].astype(str)

    forward = pd.DataFrame({
        "item": data["item"],
        "facet": facet_vals,
        "variable": a_col,
        "counterpart": b_col,
        "diff": diff_vals,
        "pval": p_vals,
        "cliffs_delta": delta_vals,
        "dir_metric": dir_vals,
        "is_stat_sig": is_stat_sig,
        "is_bio_sig": is_bio_sig,
        "is_qualifying": is_qualifying,
        "is_higher": is_qualifying & (dir_vals > 0),
        "is_lower": is_qualifying & (dir_vals < 0),
        "is_ns": ~is_qualifying,
    })

    reverse = pd.DataFrame({
        "item": data["item"],
        "facet": facet_vals,
        "variable": b_col,
        "counterpart": a_col,
        "diff": -diff_vals if isinstance(diff_vals, pd.Series) else np.nan,
        "pval": p_vals,
        "cliffs_delta": -delta_vals if isinstance(delta_vals, pd.Series) else np.nan,
        "dir_metric": -dir_vals,
        "is_stat_sig": is_stat_sig,
        "is_bio_sig": is_bio_sig,
        "is_qualifying": is_qualifying,
        "is_higher": is_qualifying & (dir_vals < 0),
        "is_lower": is_qualifying & (dir_vals > 0),
        "is_ns": ~is_qualifying,
    })

    return pd.concat([forward, reverse], ignore_index=True)


def analyze_directional_significance(
    df: pd.DataFrame,
    alpha: float = 0.05,
    majority_thresh: float = 0.80,
    item_filter: Optional[Union[str, Iterable[str]]] = None,
    facet_filter: Optional[str] = None,
    p_col: str = "auto",
    min_cliffs_delta: Optional[float] = DEFAULT_CLIFFS_DELTA_THRESH,
    direction_by: str = "auto",
) -> pd.DataFrame:
    """
    For every unique item (and item-facet pair if faceted), analyze each variable X
    against all paired variables Y to determine:
    1. If X is significantly HIGHER than >= majority_thresh of paired variables
    2. If X is significantly LOWER than >= majority_thresh of paired variables
    3. Which variables X is NOT significantly different from (failing FDR or Cliff's delta)
    """
    data, has_facets = _apply_filters(df, item_filter=item_filter, facet_filter=facet_filter)
    if data.empty:
        print("Warning: No records found matching the given filters.")
        return pd.DataFrame()

    resolved_p_col = _resolve_p_column(data, p_col)
    resolved_dir_col = _resolve_direction_column(data, direction_by)

    long_df = _build_directed_comparisons(
        data=data,
        has_facets=has_facets,
        alpha=alpha,
        p_col=resolved_p_col,
        min_cliffs_delta=min_cliffs_delta,
        direction_col=resolved_dir_col,
    )

    group_cols = ["item", "facet", "variable"] if has_facets else ["item", "variable"]
    results = []

    for keys, group in long_df.groupby(group_cols, sort=True):
        if has_facets:
            item_val, facet_val, var_val = keys
        else:
            item_val, var_val = keys
            facet_val = "All"

        total_pairs = group["counterpart"].nunique()
        if total_pairs == 0:
            continue

        higher_rows = group[group["is_higher"]]
        lower_rows = group[group["is_lower"]]
        ns_rows = group[group["is_ns"]]
        stat_only_rows = group[group["is_stat_sig"] & (~group["is_bio_sig"])]

        n_higher = len(higher_rows)
        n_lower = len(lower_rows)
        n_ns = len(ns_rows)

        frac_higher = n_higher / total_pairs
        frac_lower = n_lower / total_pairs
        frac_ns = n_ns / total_pairs

        is_majority_higher = frac_higher >= majority_thresh
        is_majority_lower = frac_lower >= majority_thresh
        is_majority_sig = (n_higher + n_lower) / total_pairs >= majority_thresh

        status = "None"
        if is_majority_higher:
            status = "Significantly Higher"
        elif is_majority_lower:
            status = "Significantly Lower"
        elif is_majority_sig:
            status = "Significantly Mixed"

        sig_higher_list = higher_rows["counterpart"].tolist()
        sig_lower_list = lower_rows["counterpart"].tolist()
        ns_list = ns_rows["counterpart"].tolist()
        stat_only_list = stat_only_rows["counterpart"].tolist()

        qual_rows = group[group["is_qualifying"]]
        min_abs_delta = (
            float(qual_rows["cliffs_delta"].abs().min())
            if not qual_rows.empty and qual_rows["cliffs_delta"].notna().any()
            else np.nan
        )
        weakest_p = float(qual_rows["pval"].max()) if not qual_rows.empty and qual_rows["pval"].notna().any() else np.nan

        results.append({
            "item": item_val,
            "facet": facet_val,
            "variable": var_val,
            "status": status,
            "is_majority_higher": is_majority_higher,
            "is_majority_lower": is_majority_lower,
            "is_majority_any": (is_majority_higher or is_majority_lower),
            "total_pairs": total_pairs,
            "n_higher": n_higher,
            "frac_higher": frac_higher,
            "n_lower": n_lower,
            "frac_lower": frac_lower,
            "n_not_sig": n_ns,
            "frac_not_sig": frac_ns,
            "n_stat_sig_negligible": len(stat_only_rows),
            "min_abs_cliffs_delta": min_abs_delta,
            "weakest_p_or_q": weakest_p,
            "sig_higher_than": ", ".join(sig_higher_list) if sig_higher_list else "(None)",
            "sig_lower_than": ", ".join(sig_lower_list) if sig_lower_list else "(None)",
            "not_significant_with": ", ".join(ns_list) if ns_list else "(None)",
            "stat_sig_negligible_effect_with": ", ".join(stat_only_list) if stat_only_list else "(None)",
        })

    return pd.DataFrame(results)


def summarize_significant_pairs(
    df: pd.DataFrame,
    alpha: float = 0.05,
    item_filter: Optional[Union[str, Iterable[str]]] = None,
    facet_filter: Optional[str] = None,
    p_col: str = "auto",
    min_cliffs_delta: Optional[float] = DEFAULT_CLIFFS_DELTA_THRESH,
) -> Tuple[pd.DataFrame, dict]:
    """
    Filter pairwise results by p/q-value and Cliff's delta thresholds and return
    (filtered_pairs_df, overview_stats_dict).
    """
    data, _ = _apply_filters(df, item_filter=item_filter, facet_filter=facet_filter)
    if data.empty:
        return pd.DataFrame(), {"total_pairs": 0}

    resolved_p_col = _resolve_p_column(data, p_col)
    has_cliffs = "cliffs_delta" in data.columns and data["cliffs_delta"].notna().any()
    use_cliffs_gate = has_cliffs and (min_cliffs_delta is not None) and (min_cliffs_delta > 0)

    stat_sig_mask = data[resolved_p_col].notna() & (data[resolved_p_col] < alpha)
    if use_cliffs_gate:
        bio_sig_mask = data["cliffs_delta"].notna() & (data["cliffs_delta"].abs() >= min_cliffs_delta)
        sig_mask = stat_sig_mask & bio_sig_mask
    else:
        sig_mask = stat_sig_mask

    sig_df = data[sig_mask].copy()
    mag_counts = (
        sig_df["effect_size_magnitude"].value_counts(dropna=False).to_dict()
        if "effect_size_magnitude" in sig_df.columns
        else {}
    )

    stats = {
        "total_pairs": len(data),
        "stat_sig_pairs": int(stat_sig_mask.sum()),
        "qualifying_pairs": len(sig_df),
        "p_col": resolved_p_col,
        "min_cliffs_delta": min_cliffs_delta if use_cliffs_gate else None,
        "effect_size_counts": mag_counts,
        "unique_items_with_sig": int(sig_df["item"].nunique()) if "item" in sig_df.columns and not sig_df.empty else 0,
    }
    return sig_df, stats


def main():
    default_csv = "/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/final_filtered_analysis_output/Region_Label_statistics_output/dunns_posthoc_fdr_by_cliffs_delta.parquet"
    default_output_dir = os.path.join(
        os.path.dirname(default_csv),
        "directional_significance_" + os.path.splitext(os.path.basename(default_csv))[0],
    )

    parser = argparse.ArgumentParser(
        description="Analyze directional significance (with optional BY-FDR & Cliff's delta gating) in post-hoc results."
    )
    parser.add_argument("--csv", type=str, default=default_csv, help="Path to post-hoc .csv or .parquet file")
    parser.add_argument("--item", nargs="+", default=None, help="Filter for item substring(s) (e.g. --item Redox 'CAR 18:1')")
    parser.add_argument("--facet", type=str, default=None, help="Filter for a specific facet (e.g. 'Label=Cluster9')")
    parser.add_argument("--alpha", type=float, default=0.05, help="Significance threshold alpha (default: 0.05)")
    parser.add_argument("--thresh", type=float, default=0.80, help="Majority threshold fraction (default: 0.80 for 80%%)")
    parser.add_argument("--p_col", type=str, default="auto", help="p/q column to gate on (default: auto -> q_fdr_by > q_fdr_bh > pval)")
    parser.add_argument(
        "--min_cliffs_delta",
        type=float,
        default=DEFAULT_CLIFFS_DELTA_THRESH,
        help=f"Minimum |cliffs_delta| threshold when available (default: {DEFAULT_CLIFFS_DELTA_THRESH}; pass 0 to disable)",
    )
    parser.add_argument(
        "--direction_by",
        type=str,
        default="auto",
        choices=["auto", "cliffs_delta", "diff"],
        help="Metric used to determine higher/lower direction (default: auto)",
    )
    parser.add_argument("--pairs_overview", action="store_true", help="Print a pair-level significance overview and save filtered pairs CSV")
    parser.add_argument("--output_dir", type=str, default=default_output_dir, help="Directory to save summary CSV files")
    parser.add_argument("--show_all", action="store_true", help="Show all variables regardless of whether they meet the majority threshold")

    args = parser.parse_args()
    min_delta = None if args.min_cliffs_delta is not None and args.min_cliffs_delta <= 0 else args.min_cliffs_delta

    print(f"Loading data from: {args.csv}")
    try:
        df = load_results(args.csv)
    except Exception as e:
        print(f"Error loading file: {e}")
        return

    print(f"Total pairwise records: {len(df)}")
    print(f"Unique items in dataset: {df['item'].nunique() if 'item' in df.columns else 1}")

    if args.pairs_overview:
        sig_pairs_df, pair_stats = summarize_significant_pairs(
            df,
            alpha=args.alpha,
            item_filter=args.item,
            facet_filter=args.facet,
            p_col=args.p_col,
            min_cliffs_delta=min_delta,
        )
        print("\n" + "=" * 110)
        print("PAIR-LEVEL SIGNIFICANCE OVERVIEW")
        print("=" * 110)
        print(f"  p/q column used       : {pair_stats.get('p_col')} (< {args.alpha})")
        print(f"  Cliff's delta gate    : {pair_stats.get('min_cliffs_delta')}")
        print(f"  Filtered total pairs  : {pair_stats.get('total_pairs', 0)}")
        print(f"  Statistically sig.    : {pair_stats.get('stat_sig_pairs', 0)}")
        print(f"  Qualifying pairs      : {pair_stats.get('qualifying_pairs', 0)}")
        print(f"  Unique items w/ sig.  : {pair_stats.get('unique_items_with_sig', 0)}")
        if pair_stats.get("effect_size_counts"):
            print(f"  Effect magnitudes     : {pair_stats['effect_size_counts']}")

    full_results = analyze_directional_significance(
        df,
        alpha=args.alpha,
        majority_thresh=args.thresh,
        item_filter=args.item,
        facet_filter=args.facet,
        p_col=args.p_col,
        min_cliffs_delta=min_delta,
        direction_by=args.direction_by,
    )

    if full_results.empty:
        print("No results found.")
        return

    display_df = full_results if args.show_all else full_results[full_results["is_majority_any"]]

    thresh_pct = int(args.thresh * 100)
    print("\n" + "=" * 110)
    print(f"VARIABLES STATISTICALLY SIGNIFICANT ACROSS >= {thresh_pct}% OF PAIRS (HIGHER OR LOWER)")
    print("=" * 110)

    if display_df.empty:
        print(f"No variables met the >= {thresh_pct}% majority threshold.")
    else:
        for (item_val, facet_val), group_df in display_df.groupby(["item", "facet"]):
            facet_str = f" | Facet: {facet_val}" if facet_val != "All" else ""
            print(f"\n>>> Item: {item_val}{facet_str}")
            print("-" * 110)
            for _, r in group_df.iterrows():
                direction_label = f"[{r['status'].upper()}]"
                higher_pct = f"{r['frac_higher']*100:.1f}% ({r['n_higher']}/{r['total_pairs']})"
                lower_pct = f"{r['frac_lower']*100:.1f}% ({r['n_lower']}/{r['total_pairs']})"
                ns_pct = f"{r['frac_not_sig']*100:.1f}% ({r['n_not_sig']}/{r['total_pairs']})"

                print(f"  * Variable: {r['variable']:<25} {direction_label}")
                print(f"    - Sig Higher Than: {higher_pct:<18} -> {r['sig_higher_than']}")
                print(f"    - Sig Lower Than:  {lower_pct:<18} -> {r['sig_lower_than']}")
                print(f"    - Not Sig With:    {ns_pct:<18} -> {r['not_significant_with']}")
                print()

    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
        all_out_path = os.path.join(args.output_dir, "all_variable_significance_summary.csv")
        full_results.to_csv(all_out_path, index=False)
        print(f"\n[Saved full summary to]: {all_out_path}")

        majority_out_path = os.path.join(args.output_dir, f"majority_{thresh_pct}pct_significant_variables.csv")
        full_results[full_results["is_majority_any"]].to_csv(majority_out_path, index=False)
        print(f"[Saved >= {thresh_pct}% majority variables to]: {majority_out_path}")

        if args.pairs_overview:
            pairs_out_path = os.path.join(args.output_dir, "significant_pairs_filtered.csv")
            sig_pairs_df.to_csv(pairs_out_path, index=False)
            print(f"[Saved filtered significant pairs to]: {pairs_out_path}")


if __name__ == "__main__":
    main()
