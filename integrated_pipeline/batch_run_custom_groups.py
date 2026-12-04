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

<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
BASE_OUTPUT_DIR = r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\HSI_data\HSI_SAM_statistics_output"
=======
BASE_OUTPUT_DIR = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/AF_FTU_statistics_output"
>>>>>>> 34417b92ceedbb9d62793544f74f591a469a547b
=======
BASE_OUTPUT_DIR = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/AF_FTU_statistics_output"
>>>>>>> 34417b92ceedbb9d62793544f74f591a469a547b
=======
BASE_OUTPUT_DIR = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/AF_FTU_statistics_output"
>>>>>>> 34417b92ceedbb9d62793544f74f591a469a547b
WAIT_PID = None

JOBS = [


    # {
    #     "name": "Region_across_VISIUM_cell_identity",
    #     "group_cols": ["Region", "VISIUM_cell_identity"],
    #     "folder_name": "Region_VISIUM_cell_identity_statistics_output",
    #     "clean_col": "VISIUM_cell_identity"
    # },
    # {
    #     "name": "VISIUM_cell_state_across_VISIUM_cell_identity",
    #     "group_cols": ["VISIUM_cell_state", "VISIUM_cell_identity"],
    #     "folder_name": "VISIUM_cell_state_VISIUM_cell_identity_statistics_output",
    #     "clean_col": "VISIUM_cell_state"
    # },

    # {
    #     "name": "Region_across_FTU",
    #     "group_cols": ["Region","FTU"],
    #     "folder_name": "Region_FTU_statistics_output",
    #     "clean_col": "FTU"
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
    #     "clean_col": "Label"
    # },

    # {
    #     "name": "Unit_global",
    #     "group_cols": ["unit"],
    #     "folder_name": "unit_statistics_output",
    #     "clean_col": "unit"
    # },
    #     {
    #     "name": "Label_global",
    #     "group_cols": ["Label"],
    #     "folder_name": "Label_statistics_output",
    #     "clean_col": "Label"
    # },
    #     {
    #     "name": "Group_global",
    #     "group_cols": ["group"],
    #     "folder_name": "group_statistics_output",
    #     "clean_col": "group"
    # },
    #         {
    #     "name": "Region_across_Group",
    #     "group_cols": ["Region", "group"],
    #     "folder_name": "Region_group_statistics_output",
    #     "clean_col": "group"
    # },
    #             {
    #     "name": "Region_across_Unit",
    #     "group_cols": ["Region", "unit"],
    #     "folder_name": "Region_unit_statistics_output",
    #     "clean_col": "unit"
    # },
    # {
    #     "name": "Unit_across_Region",
    #     "group_cols": ["unit","Region"],
    #     "folder_name": "unit_Region_statistics_output",
    #     "clean_col": "unit"
    # },

    # {
    #     "name": "FIB_across_Label",
    #     "group_cols": ["FIB", "Label"],
    #     "folder_name": "FIB_Label_statistics_output",
    #     "clean_col": "FIB"
    # },
    #     {
    #     "name": "Label_across_VISIUM_cell_identity",
    #     "group_cols": ["Label", "VISIUM_cell_identity"],
    #     "folder_name": "Label_VISIUM_cell_identity_statistics_output",
    #     "clean_col": "VISIUM_cell_identity"
    # },
    # {
    #     "name": "VISIUM_cell_identity_across_Label",
    #     "group_cols": ["VISIUM_cell_identity", "Label"],
    #     "folder_name": "VISIUM_cell_identity_Label_statistics_output",
    #     "clean_col": "VISIUM_cell_identity"
    # },
        {
        "name": "lineage_top1_global",
        "group_cols": ["lineage_top1"],
        "folder_name": "lineage_top1_statistics_output",
        "clean_col": "lineage_top1"
    },
<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
        {
        "name": "Group_global",
        "group_cols": ["group"],
        "folder_name": "Group_statistics_output",
        "clean_col": "group"
    },
            {
        "name": "Unit_global",
        "group_cols": ["unit"],
        "folder_name": "Unit_statistics_output",
        "clean_col": "unit"
    },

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
=======
    


>>>>>>> 34417b92ceedbb9d62793544f74f591a469a547b
=======
    


>>>>>>> 34417b92ceedbb9d62793544f74f591a469a547b
=======
    


>>>>>>> 34417b92ceedbb9d62793544f74f591a469a547b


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

<<<<<<< HEAD
<<<<<<< HEAD
<<<<<<< HEAD
    # 1. Wait for current run to finish
    wait_for_process(WAIT_PID)

    # Give OS a moment to flush files
    time.sleep(3)

    DEFAULT_DATA_PATH = r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\HSI_data\data_processed_srs_outputs\hsi_images_roi_metrics.parquet"
=======
    DEFAULT_DATA_PATH = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/af_ftu-gradient-analysis_output/enriched_rois-k5.parquet"
>>>>>>> 34417b92ceedbb9d62793544f74f591a469a547b
=======
    DEFAULT_DATA_PATH = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/af_ftu-gradient-analysis_output/enriched_rois-k5.parquet"
>>>>>>> 34417b92ceedbb9d62793544f74f591a469a547b
=======
    DEFAULT_DATA_PATH = r"/Users/jorgevillazon/Library/CloudStorage/OneDrive-UCSanDiego/integrated_pipeline/WSI_data/af_ftu-gradient-analysis_output/enriched_rois-k5.parquet"
>>>>>>> 34417b92ceedbb9d62793544f74f591a469a547b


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

