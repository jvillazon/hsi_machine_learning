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
import psutil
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

BASE_OUTPUT_DIR = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/gradient-analysis_output"
WAIT_PID = None

JOBS = [
    # {
    #     "name": "VISIUM_cell_identity_across_Label",
    #     "group_cols": ["VISIUM_cell_identity", "Label"],
    #     "folder_name": "VISIUM_cell_identity_Label_statistics_output",
    #     "clean_col": "VISIUM_cell_identity"
    # },
    # {
    #     "name": "VISIUM_cell_state_across_Label",
    #     "group_cols": ["VISIUM_cell_state", "Label"],
    #     "folder_name": "VISIUM_cell_state_Label_statistics_output",
    #     "clean_col": "VISIUM_cell_state"
    # },
    # {
    #     "name": "FIB_across_Label",
    #     "group_cols": ["FIB", "Label"],
    #     "folder_name": "FIB_Label_statistics_output",
    #     "clean_col": "FIB"
    # },
    # {
    #     "name": "VISIUM_cell_identity_across_Region",
    #     "group_cols": ["VISIUM_cell_identity", "Region"],
    #     "folder_name": "VISIUM_cell_identity_Region_statistics_output",
    #     "clean_col": "VISIUM_cell_identity"
    # },
    # {
    #     "name": "Region_across_VISIUM_cell_identity",
    #     "group_cols": ["Region", "VISIUM_cell_identity"],
    #     "folder_name": "Region_VISIUM_cell_identity_statistics_output",
    #     "clean_col": "Region"
    # },
    # {
    #     "name": "FTU_across_Region",
    #     "group_cols": ["FTU", "Region"],
    #     "folder_name": "FTU_Region_statistics_output",
    #     "clean_col": "FTU"
    # },
    # {
    #     "name": "Region_across_FTU",
    #     "group_cols": ["Region","FTU"],
    #     "folder_name": "Region_FTU_statistics_output",
    #     "clean_col": "Region"
    # },
    # {
    #     "name": "VISIUM_cell_identity_global",
    #     "group_cols": ["VISIUM_cell_identity"],
    #     "folder_name": "VISIUM_cell_identity_statistics_output",
    #     "clean_col": "VISIUM_cell_identity"
    # },
    # {
    #     "name": "FTU_global",
    #     "group_cols": ["FTU"],
    #     "folder_name": "FTU_statistics_output",
    #     "clean_col": "FTU"
    # },
    # {
    #     "name": "FIB_global",
    #     "group_cols": ["FIB"],
    #     "folder_name": "FIB_statistics_output",
    #     "clean_col": "FIB"
    # },
    # {
    #     "name": "Label_across_Region",
    #     "group_cols": ["Label","Region"],
    #     "folder_name": "Label_Region_statistics_output",
    #     "clean_col": "Label"
    # },
    # {
    #     "name": "Region_across_Label",
    #     "group_cols": ["Region","Label"],
    #     "folder_name": "Region_Label_statistics_output",
    #     "clean_col": "Region"
    # }

    {
        "name": "Unit_global",
        "group_cols": ["unit"],
        "folder_name": "unit_statistics_output",
        "clean_col": "unit"
    },
    #     {
    #     "name": "Label_global",
    #     "group_cols": ["Label"],
    #     "folder_name": "Label_statistics_output",
    #     "clean_col": "Label"
    # },
        {
        "name": "Group_global",
        "group_cols": ["group"],
        "folder_name": "group_statistics_output",
        "clean_col": "group"
    },
            {
        "name": "Region_across_Group",
        "group_cols": ["Region", "group"],
        "folder_name": "Region_group_statistics_output",
        "clean_col": "Region"
    },
                {
        "name": "Region_across_Unit",
        "group_cols": ["Region", "unit"],
        "folder_name": "Region_unit_statistics_output",
        "clean_col": "Region"
    },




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

    DEFAULT_DATA_PATH = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/WSI_data/Dataset_Root/rois-FIB-DN-ftu-glom-all/rois-FIB-DN-ftu-glom-all_processed.parquet"


    # Load dataset
    print(f"\nLoading master parquet: {DEFAULT_DATA_PATH}")
    t0 = time.time()
    if DEFAULT_DATA_PATH.endswith(".parquet"):
        df_master = pd.read_parquet(DEFAULT_DATA_PATH)
    elif DEFAULT_DATA_PATH.endswith(".csv"):
        df_master = pd.read_csv(DEFAULT_DATA_PATH)
    else:
        raise ValueError(f"Unsupported file format: {DEFAULT_DATA_PATH}")
    print(f"Loaded {len(df_master):,} rows x {len(df_master.columns)} columns in {time.time()-t0:.2f}s")

    #Process each job in sequence
    for i, job in enumerate(JOBS, 1):
        group_cols = job["group_cols"]
        out_dir = os.path.join(BASE_OUTPUT_DIR, job["folder_name"])
        clean_col = job["clean_col"]

        print("\n" + "#" * 90)
        print(f"JOB {i}/{len(JOBS)}: {job['name']}")
        print(f"  Group Columns:  {job['group_cols']}")
        print(f"  Output Directory: {out_dir}")
        print("#" * 90)

        # Filter out unannotated / empty string values for the primary comparison column
        s = df_master[clean_col].astype(str).str.strip()
        valid_mask = df_master[clean_col].notna() & (~s.isin(["", "nan", "None", "NA"]))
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

