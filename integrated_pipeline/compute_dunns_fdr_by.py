#!/usr/bin/env python3
"""
compute_dunns_fdr_by.py

Computes Benjamini-Yekutieli (BY) FDR-adjusted p-values from pval_raw for Dunn's post-hoc tests
across all subfolders in final_filtered_analysis_output.

Preserves the exact grouping used to compute fdr_bh (['item', 'facet'] if faceted, else ['item']).
Adds:
    - q_fdr_by
    - q_fdr_by_formatted
Updates:
    - pval (set to q_fdr_by)
    - pval_formatted (set to q_fdr_by_formatted)
    - significance (recalculated with p_to_stars)
    - is_significant (pval < alpha)
    - is_biologically_significant ((pval < alpha) & (|cliffs_delta| >= min_cliffs_delta))
Keeps:
    - q_fdr_bh
    - q_fdr_bh_formatted

Saves:
    - dunns_posthoc_fdr_by_cliffs_delta.csv
    - dunns_posthoc_fdr_by_cliffs_delta.parquet
"""

import sys
import os
import glob
import time
from pathlib import Path
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

# Add repository root to path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))

from core.nonparametric_stats import format_p_value, p_to_stars

DEFAULT_BASE = Path("/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/AF_FTU_statistics_output")
ALPHA = 0.05
MIN_CLIFFS_DELTA = 0.147


def process_subfolder(subdir: Path, alpha: float = ALPHA, min_cliffs_delta: float = MIN_CLIFFS_DELTA):
    csv_in = subdir / "dunns_posthoc_fdr_cliffs_delta.csv"
    if not csv_in.exists():
        print(f"  [Skip] {subdir.name}: no dunns_posthoc_fdr_cliffs_delta.csv found.")
        return None

    # Load original CSV
    df = pd.read_csv(csv_in)
    n_rows = len(df)
    
    # Determine exact grouping matching the original calculation
    has_facet = "facet" in df.columns and df["facet"].notna().any()
    group_cols = ["item", "facet"] if has_facet else ["item"]

    # Compute BY FDR per group
    pvals = df["pval_raw"].values
    q_by_vals = np.empty(n_rows, dtype=float)
    groups = df.groupby(group_cols, sort=False)

    for _, idxs in groups.indices.items():
        sub_p = pvals[idxs]
        # Handle nan / edge cases if any
        valid_mask = np.isfinite(sub_p)
        q_temp = np.full(len(sub_p), np.nan)
        if valid_mask.any():
            _, q_adj, _, _ = multipletests(sub_p[valid_mask], alpha=alpha, method="fdr_by")
            q_temp[valid_mask] = q_adj
        q_by_vals[idxs] = q_temp

    # Assign new and updated columns
    df["q_fdr_by"] = q_by_vals
    df["q_fdr_by_formatted"] = df["q_fdr_by"].apply(format_p_value)
    
    # Update pval, pval_formatted, significance, and boolean significance flags based on BY
    df["pval"] = df["q_fdr_by"]
    df["pval_formatted"] = df["q_fdr_by_formatted"]
    df["significance"] = df["pval"].apply(p_to_stars)
    df["is_significant"] = df["pval"] < alpha
    df["is_biologically_significant"] = (df["pval"] < alpha) & (df["cliffs_delta"].abs() >= min_cliffs_delta)

    # Reorder columns: insert q_fdr_by & q_fdr_by_formatted right after q_fdr_bh_formatted
    cols = list(df.columns)
    cols.remove("q_fdr_by")
    cols.remove("q_fdr_by_formatted")
    if "q_fdr_bh_formatted" in cols:
        insert_idx = cols.index("q_fdr_bh_formatted") + 1
    elif "q_fdr_bh" in cols:
        insert_idx = cols.index("q_fdr_bh") + 1
    else:
        insert_idx = cols.index("pval_raw") + 1
    cols.insert(insert_idx, "q_fdr_by")
    cols.insert(insert_idx + 1, "q_fdr_by_formatted")
    df = df[cols]

    # Save to new CSV and Parquet
    csv_out = subdir / "dunns_posthoc_fdr_by_cliffs_delta.csv"
    parquet_out = subdir / "dunns_posthoc_fdr_by_cliffs_delta.parquet"

    df.to_csv(csv_out, index=False)
    df.to_parquet(parquet_out, index=False)

    sig_bh = (df["q_fdr_bh"] < alpha).sum()
    sig_by = df["is_significant"].sum()
    bio_bh = ((df["q_fdr_bh"] < alpha) & (df["cliffs_delta"].abs() >= min_cliffs_delta)).sum()
    bio_by = df["is_biologically_significant"].sum()

    print(f"  ✓ {subdir.name:45s} | {n_rows:6d} rows | Sig BH->BY: {sig_bh} -> {sig_by} | BioSig BH->BY: {bio_bh} -> {bio_by}")
    return {
        "subfolder": subdir.name,
        "rows": n_rows,
        "sig_bh": sig_bh,
        "sig_by": sig_by,
        "bio_bh": bio_bh,
        "bio_by": bio_by
    }


def main():
    base_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_BASE
    if not base_dir.exists():
        print(f"Error: Base directory {base_dir} does not exist.")
        sys.exit(1)

    subdirs = sorted([d for d in base_dir.iterdir() if d.is_dir()])
    print(f"\nProcessing {len(subdirs)} subfolders in {base_dir}...\n")
    
    t0 = time.time()
    results = []
    for s in subdirs:
        res = process_subfolder(s)
        if res:
            results.append(res)
            
    elapsed = time.time() - t0
    print(f"\nDone! Processed {len(results)} folders ({sum(r['rows'] for r in results):,} total rows) in {elapsed:.2f}s.\n")


if __name__ == "__main__":
    main()
