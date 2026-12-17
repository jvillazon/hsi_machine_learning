#!/usr/bin/env python3
"""
Sequential batch runner for custom group statistical comparisons.
Waits for the currently running process (PID 40420) to finish,
then sequentially executes:
1. VISIUM_cell_identity across Label (Conditioned by cluster)
2. VISIUM_cell_state across Label (Conditioned by cluster)
3. FIB across Label (Conditioned by cluster)
"""

import os
import sys
import time
from pathlib import Path
try:
    import psutil
except ImportError:
    psutil = None
import pandas as pd

# Add repo root and pipeline dir to sys.path
PIPELINE_DIR = Path(__file__).resolve().parent
REPO_ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(PIPELINE_DIR))

from calculate_group_statistics import (
    run_group_statistics_pipeline,
    DEFAULT_DATA_PATH,
    ALPHA,
    MIN_CLIFFS_DELTA,
    STATS_MODE,
    NORMALIZE_PER_SAMPLE
)

BASE_OUTPUT_DIR =r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\final_filtered_analysis_output_12_16_26"

STROMAL_NEIGHBORHOOD_DIR = r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\interstitial_lineage_neighborhood_output"
STROMAL_STATS_OUT_DIR = os.path.join(STROMAL_NEIGHBORHOOD_DIR, "group_statistics")
STROMAL_METABOLITES_PARQUET = os.path.join(
    STROMAL_NEIGHBORHOOD_DIR, "interstitial_dilated_polygons_50um_quantified_metabolites.parquet"
)
STROMAL_COLLAGEN_PARQUET = os.path.join(
    STROMAL_NEIGHBORHOOD_DIR, "interstitial_dilated_polygons_50um_quantified_collagen.parquet"
)
STROMAL_DENSITIES_PARQUET = os.path.join(
    STROMAL_NEIGHBORHOOD_DIR, "interstitial_dilated_polygons_50um_quantified_densities.parquet"
)

JOBS = [

    {
        "name": "Label_across_Region",
        "group_cols": ["Label","Region"],
        "folder_name": "Label_Region_statistics_output",
        "clean_col": "Label"
    },
    {
        "name": "Region_across_Label",
        "group_cols": ["Region","Label"],
        "folder_name": "Region_Label_statistics_output",
        "clean_col": "Label"
    },
        {
        "name": "Label_global",
        "group_cols": ["Label"],
        "folder_name": "Label_statistics_output",
        "clean_col": "Label"
    },

        {
        "name": "lineage_top1_across_Label",
        "group_cols": ["lineage_top1", "Label"],
        "folder_name": "lineage_top1_Label_statistics_output",
        "clean_col": "lineage_top1"
    },
    {
        "name": "lineage_top1_global",
        "group_cols": ["lineage_top1"],
        "folder_name": "lineage_top1_statistics_output",
        "clean_col": "lineage_top1"
    },

    # # ------------------------------------------------------------------
    # # Stromal (INTERSTITIAL) 50 um Neighborhood Polygons:
    # #   1) Robust-normalized metabolites + optical ratios
    # #   2) Physical collagen thickness & coherence
    # #   3) Physical area, anchor count, and Cluster1-Cluster26 densities
    # # ------------------------------------------------------------------
    # {
    #     "name": "Stromal_Metabolites_Label_global",
    #     "data_path": STROMAL_METABOLITES_PARQUET,
    #     "base_output_dir": STROMAL_STATS_OUT_DIR,
    #     "group_cols": ["Label"],
    #     "folder_name": "metabolites_Label_statistics_output",
    #     "clean_col": "Label",
    # },
    # {
    #     "name": "Stromal_Metabolites_Label_across_Region",
    #     "data_path": STROMAL_METABOLITES_PARQUET,
    #     "base_output_dir": STROMAL_STATS_OUT_DIR,
    #     "group_cols": ["Label", "Region"],
    #     "folder_name": "metabolites_Label_Region_statistics_output",
    #     "clean_col": "Label",
    # },
    # {
    #     "name": "Stromal_Metabolites_Region_across_Label",
    #     "data_path": STROMAL_METABOLITES_PARQUET,
    #     "base_output_dir": STROMAL_STATS_OUT_DIR,
    #     "group_cols": ["Region", "Label"],
    #     "folder_name": "metabolites_Region_Label_statistics_output",
    #     "clean_col": "Label",
    # },
    # {
    #     "name": "Stromal_Collagen_Label_global",
    #     "data_path": STROMAL_COLLAGEN_PARQUET,
    #     "base_output_dir": STROMAL_STATS_OUT_DIR,
    #     "group_cols": ["Label"],
    #     "folder_name": "collagen_Label_statistics_output",
    #     "clean_col": "Label",
    # },
    # {
    #     "name": "Stromal_Collagen_Label_across_Region",
    #     "data_path": STROMAL_COLLAGEN_PARQUET,
    #     "base_output_dir": STROMAL_STATS_OUT_DIR,
    #     "group_cols": ["Label", "Region"],
    #     "folder_name": "collagen_Label_Region_statistics_output",
    #     "clean_col": "Label",
    # },
    # {
    #     "name": "Stromal_Collagen_Region_across_Label",
    #     "data_path": STROMAL_COLLAGEN_PARQUET,
    #     "base_output_dir": STROMAL_STATS_OUT_DIR,
    #     "group_cols": ["Region", "Label"],
    #     "folder_name": "collagen_Region_Label_statistics_output",
    #     "clean_col": "Label",
    # },
    # {
    #     "name": "Stromal_Densities_Label_global",
    #     "data_path": STROMAL_DENSITIES_PARQUET,
    #     "base_output_dir": STROMAL_STATS_OUT_DIR,
    #     "group_cols": ["Label"],
    #     "folder_name": "densities_Label_statistics_output",
    #     "clean_col": "Label",
    # },
    # {
    #     "name": "Stromal_Densities_Label_across_Region",
    #     "data_path": STROMAL_DENSITIES_PARQUET,
    #     "base_output_dir": STROMAL_STATS_OUT_DIR,
    #     "group_cols": ["Label", "Region"],
    #     "folder_name": "densities_Label_Region_statistics_output",
    #     "clean_col": "Label",
    # },
    # {
    #     "name": "Stromal_Densities_Region_across_Label",
    #     "data_path": STROMAL_DENSITIES_PARQUET,
    #     "base_output_dir": STROMAL_STATS_OUT_DIR,
    #     "group_cols": ["Region", "Label"],
    #     "folder_name": "densities_Region_Label_statistics_output",
    #     "clean_col": "Label",
    # },
]


# def wait_for_process(pid: int):
#     """Waits until the specified PID terminates."""
#     if pid is None:
#         return
#     if not psutil.pid_exists(pid):
#         print(f"[Info] PID {pid} is not running or already finished.")
#         return
#     try:
#         proc = psutil.Process(pid)
#         print(f"[Wait] Waiting for PID {pid} ({proc.name()}) to finish current run...")
#         while proc.is_running():
#             try:
#                 status = proc.status()
#                 if status == psutil.STATUS_ZOMBIE:
#                     break
#             except (psutil.NoSuchProcess, psutil.AccessDenied):
#                 break
#             time.sleep(5)
#     except (psutil.NoSuchProcess, psutil.AccessDenied):
#         pass
#     print(f"[Complete] PID {pid} has finished!")


def main():
    print("=" * 90)
    print("BATCH GROUP STATISTICS QUEUE MANAGER")
    print("=" * 90)

    default_data_path = r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\gradient-analysis_output-final_processed\enriched_cells_rois-k5_processed_12_09_26.parquet"
    dataset_cache = {}

    def _load_dataset(data_path: str) -> pd.DataFrame:
        if data_path in dataset_cache:
            return dataset_cache[data_path]
        print(f"\nLoading dataset: {data_path}")
        t0 = time.time()
        if data_path.endswith(".parquet"):
            df_loaded = pd.read_parquet(data_path)
        elif data_path.endswith(".csv"):
            df_loaded = pd.read_csv(data_path)
        else:
            raise ValueError(f"Unsupported file format: {data_path}")
        print(f"Loaded {len(df_loaded):,} rows x {len(df_loaded.columns)} columns in {time.time()-t0:.2f}s")
        dataset_cache[data_path] = df_loaded
        return df_loaded

    # Process each job in sequence
    for i, job in enumerate(JOBS, 1):
        data_path = job.get("data_path", default_data_path)
        df_master = _load_dataset(data_path)
        base_out = job.get("base_output_dir", BASE_OUTPUT_DIR)
        out_dir = os.path.join(base_out, job["folder_name"])
        clean_col = job["clean_col"]

        print("\n" + "#" * 90)
        print(f"JOB {i}/{len(JOBS)}: {job['name']}")
        print(f"  Data Path:        {data_path}")
        print(f"  Group Columns:    {job['group_cols']}")
        print(f"  Output Directory: {out_dir}")
        print("#" * 90)

        # Filter out unannotated / empty string values for the primary comparison column
        s = df_master[clean_col].astype(str).str.strip()
        # Filter out values
        exclude_from_clean_col = ["", "nan", "None", "NA"]
        if clean_col == "lineage_top1":
            exclude_from_clean_col.extend(["unmatched_in_spot", "out_of_range"])
        valid_mask = df_master[clean_col].notna() & (~s.isin(exclude_from_clean_col))
        df_job = df_master[valid_mask].copy()
        print(f"  Filtered '{clean_col}' from {len(df_master):,} down to {len(df_job):,} annotated rows.")

        job_t0 = time.time()
        run_group_statistics_pipeline(
            df=df_job,
            group_cols=job["group_cols"],
            combine_two_groups=False,
            alpha=ALPHA,
            min_cliffs_delta=MIN_CLIFFS_DELTA,
            mode=STATS_MODE,
            output_dir=out_dir,
            normalize_method=NORMALIZE_PER_SAMPLE
        )
        print(f"\n>>> JOB {i} ({job['name']}) COMPLETED in {time.time()-job_t0:.2f}s <<<")

    print("\n" + "=" * 90)
    print("ALL BATCH GROUP STATISTICS JOBS SUCCESSFULLY COMPLETED!")
    print("=" * 90)


if __name__ == "__main__":
    main()

