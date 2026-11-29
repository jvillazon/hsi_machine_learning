import numpy as np
import pandas as pd

from integrated_pipeline.spatial_gradient_analysis import (
    generic_spatial_gradient_summary,
    generic_ftu_trajectory_screen,
    screen_ftu_trajectory,
)


def make_projected_data():
    rows = []
    for sample_id in ("S1", "S2"):
        for counterpart in ("A", "B"):
            for i in range(40):
                rows.append({
                    "Sample_ID": sample_id,
                    "Label": "Glom",
                    "Region": "inner cortex",
                    "counterpart": counterpart,
                    "spatial_cm_coordinate": i / 39,
                    "SHexCer 40:2;2O (-H)": i / 39,
                    "PC 48:10 (-CH3)": 1 - i / 39,
                    "unrelated_metric": float(i % 2),
                })
    return pd.DataFrame(rows)


def test_target_only_metric_filter_and_detail():
    df = make_projected_data()

    summary, detail, deviating = generic_spatial_gradient_summary(
        df,
        target_col="Label",
        target_values=["Glom"],
        metric_pattern=["SHexCer|PC"],
        min_valid=30,
        min_abs_rho=0.30,
        majority_threshold=0.80,
    )

    assert set(detail["feature"]) == {
        "SHexCer 40:2;2O (-H)",
        "PC 48:10 (-CH3)",
    }
    assert detail["Sample_ID"].nunique() == 2
    assert summary["feature"].nunique() == 2
    assert (summary["n_samples"] == 2).all()
    assert detail["fdr_q_value"].notna().all()
    assert deviating.empty or set(deviating["feature"]).issubset(set(detail["feature"]))


def test_counterpart_filter_runs_separate_subsets():
    df = make_projected_data()

    summary, detail, deviating = generic_spatial_gradient_summary(
        df,
        target_col="Label",
        target_values="Glom",
        counterpart_col="counterpart",
        counterpart_values=["A"],
        feature_cols=["SHexCer 40:2;2O (-H)"],
        min_valid=30,
        alpha=0.05,
        use_fdr=True,
    )

    assert set(detail["counterpart_value"]) == {"A"}
    assert set(summary["counterpart_value"]) == {"A"}
    assert np.array_equal(
        detail["n_valid_cells"].to_numpy(),
        np.array([40, 40]),
    )


def test_ftu_trajectory_screen_has_separate_fdr_columns():
    rows = []
    for sample_id in ("S1", "S2"):
        for ftu in ("Glom", "TAL", "PT"):
            for instance in range(1, 21):
                spatial = (instance - 1) / 19
                if ftu == "Glom":
                    feature = spatial
                elif ftu in ("TAL", "PT"):
                    feature = 1 - spatial
                else:
                    feature = 0.5
                rows.append({
                    "Sample_ID": sample_id,
                    "FTU": ftu,
                    "FTU instance": f"{ftu}-{instance}",
                    "spatial_cm_coordinate": spatial,
                    "Feature A": feature,
                    "Feature B": float(instance % 3),
                })

    df = pd.DataFrame(rows)
    strong, detail, profile, instance_df = generic_ftu_trajectory_screen(
        df,
        target_ftus=["Glom"],
        counterpart_ftus=["TAL", "PT"],
        feature_cols=["Feature A", "Feature B"],
        min_target_instances=4,
        min_counterpart_instances=10,
    )

    assert len(instance_df) == 120
    assert set(detail["feature"]) == {"Feature A", "Feature B"}
    assert "q_fdr_target" in detail.columns
    assert "q_fdr_counterpart" in detail.columns
    assert "q_fdr_specificity" in detail.columns
    assert set(profile["target_ftu"]) == {"Glom"}


def test_ftu_trajectory_screen_stratified_by_sample():
    rows = []
    # S1: coordinates [0.0, 0.5]; S2: coordinates [0.5, 1.0] (different baseline coordinate offsets)
    for sample_id, base_coord in [("S1", 0.0), ("S2", 0.5)]:
        for ftu in ("Glom", "TAL"):
            for instance in range(1, 15):
                spatial = base_coord + (instance - 1) / 30.0
                if ftu == "Glom":
                    feat_concordant = spatial * 2
                else:
                    feat_concordant = -spatial * 2
                
                rows.append({
                    "Sample_ID": sample_id,
                    "FTU": ftu,
                    "FTU instance": f"{ftu}-{instance}",
                    "spatial_cm_coordinate": spatial,
                    "Feat_Concordant": feat_concordant,
                    "Feat_S1_Only": spatial if sample_id == "S1" else np.nan,
                })

    df = pd.DataFrame(rows)

    # Test stratified by sample (default)
    strong, detail, profile, instance_df = generic_ftu_trajectory_screen(
        df,
        target_ftus=["Glom"],
        counterpart_ftus=["TAL"],
        feature_cols=["Feat_Concordant", "Feat_S1_Only"],
        min_target_instances=4,
        min_counterpart_instances=5,
        stratify_by_sample=True,
    )

    assert "is_concordant" in detail.columns
    assert "sample_presence" in detail.columns
    assert "n_samples_evaluated" in detail.columns

    concordant_row = detail[detail["feature"] == "Feat_Concordant"].iloc[0]
    assert bool(concordant_row["is_concordant"]) is True
    assert concordant_row["sample_presence"] == "replicated_across_samples"
    assert concordant_row["n_samples_evaluated"] == 2
    assert concordant_row["rho_target"] > 0.9

    s1_row = detail[detail["feature"] == "Feat_S1_Only"].iloc[0]
    assert s1_row["sample_presence"] == "S1_only"
    assert s1_row["n_samples_evaluated"] == 1

    # Test pooled mode (stratify_by_sample=False)
    _, detail_pooled, _, _ = generic_ftu_trajectory_screen(
        df,
        target_ftus=["Glom"],
        counterpart_ftus=["TAL"],
        feature_cols=["Feat_Concordant"],
        min_target_instances=4,
        min_counterpart_instances=5,
        stratify_by_sample=False,
    )
    assert "is_concordant" not in detail_pooled.columns


def test_screen_ftu_trajectory_universal():
    # 1. Test Assay 1 format (pre-segmented with 'Label')
    rows_roi = []
    for sample_id in ("S1", "S2"):
        for ftu in ("Glom", "TAL"):
            for i in range(10):
                spatial = i / 9.0
                rows_roi.append({
                    "Sample_ID": sample_id,
                    "Label": ftu,
                    "spatial_cm_coordinate": spatial,
                    "Feat_1": spatial * 3.0 if ftu == "Glom" else 1.0 - spatial * 3.0,
                    "Feat_2": 1.0 - spatial * 2.0,
                    "Feat_S1_Only": spatial if sample_id == "S1" else np.nan,
                })
    df_roi = pd.DataFrame(rows_roi)

    # Single-sample run on Assay 1 with counterpart matching
    res_s1 = screen_ftu_trajectory(
        df_roi, target="Glom", sample_filter="S1", include_counterparts=True, min_instances=4
    )
    assert len(res_s1) > 0
    assert "spearman_rho" in res_s1.columns
    assert "q_fdr_bh" in res_s1.columns
    assert "rho_counterpart" in res_s1.columns
    assert "delta_rho" in res_s1.columns
    assert "n_target_instances" in res_s1.columns
    assert "n_counterpart_instances" in res_s1.columns

    # Multi-sample run on Assay 1
    res_both, per_sample_dfs = screen_ftu_trajectory(
        df_roi,
        target="Glom",
        sample_filter=None,
        include_counterparts=False,
        min_instances=4,
        return_per_sample=True,
    )
    assert "mean_rho" in res_both.columns
    assert "meta_q_fdr_bh" in res_both.columns
    assert "is_concordant" in res_both.columns
    assert "qval_S1" in res_both.columns
    assert "direction_S1" in res_both.columns
    assert (res_both["is_concordant"] == True).all()
    assert "S1" in per_sample_dfs
    assert "S2" in per_sample_dfs
    assert "q_fdr_bh" in per_sample_dfs["S1"].columns

    # 2. Test Assay 2 format (single-cells with 'FTU' and 'FTU instance')
    rows_cells = []
    for sample_id in ("S1", "S2"):
        for ftu in ("Glom", "TAL"):
            for inst in range(1, 10):
                spatial = inst / 10.0
                # 3 cells per instance
                for c in range(3):
                    rows_cells.append({
                        "Sample_ID": sample_id,
                        "FTU": ftu,
                        "FTU instance": f"{ftu}-{inst}",
                        "spatial_cm_coordinate": spatial,
                        "Feat_1": spatial + np.random.normal(0, 0.01),
                    })
    df_cells = pd.DataFrame(rows_cells)

    res_cells = screen_ftu_trajectory(df_cells, target="Glom", sample_filter=None, min_instances=4)
    assert len(res_cells) > 0
    assert "mean_rho" in res_cells.columns
    assert "is_concordant" in res_cells.columns
    assert res_cells.iloc[0]["mean_rho"] > 0.8
    assert "n_target_instances" in res_cells.columns
    assert "n_target_cells" in res_cells.columns


def test_spatially_matched_counterparts():
    """Verify that match_counterparts correctly restricts counterparts to target depth / tiers."""
    rows = []
    # Glomeruli strictly in cortex (spatial 0.0 to 0.3, Tier 1)
    for i in range(10):
        spatial = 0.05 + 0.02 * i
        rows.append({
            "Sample_ID": "S1",
            "FTU": "Glom",
            "FTU instance": f"Glom-{i}",
            "Anatomical_Tier": "Tier 1",
            "spatial_cm_coordinate": spatial,
            "Feature_A": spatial * 2.0,
        })
    # Counterparts: 5 in cortex (spatial 0.05 to 0.25, Tier 1) and 15 in medulla (spatial 0.5 to 0.9, Tier 3)
    for i in range(5):
        spatial = 0.06 + 0.03 * i
        rows.append({
            "Sample_ID": "S1",
            "FTU": "TAL",
            "FTU instance": f"TAL-cortex-{i}",
            "Anatomical_Tier": "Tier 1",
            "spatial_cm_coordinate": spatial,
            "Feature_A": 1.0 - spatial,
        })
    for i in range(15):
        spatial = 0.5 + 0.02 * i
        rows.append({
            "Sample_ID": "S1",
            "FTU": "TAL",
            "FTU instance": f"TAL-medulla-{i}",
            "Anatomical_Tier": "Tier 3",
            "spatial_cm_coordinate": spatial,
            "Feature_A": 1.0 - spatial,
        })

    df = pd.DataFrame(rows)

    # 1. Unmatched (whole tissue: should have 20 counterparts)
    res_none = screen_ftu_trajectory(
        df, target="Glom", sample_filter="S1", include_counterparts=True, match_counterparts="none"
    )
    assert res_none.iloc[0]["n_counterpart_instances"] == 20

    # 2. Coordinate bounded (should only include the 5 cortical counterparts within Glom [0.05, 0.23])
    res_bound = screen_ftu_trajectory(
        df, target="Glom", sample_filter="S1", include_counterparts=True, match_counterparts="coordinate_bounds"
    )
    assert res_bound.iloc[0]["n_counterpart_instances"] == 5

    # 3. Tier bounded (should only include the 5 cortical counterparts in Tier 1)
    res_tier = screen_ftu_trajectory(
        df, target="Glom", sample_filter="S1", include_counterparts=True, match_counterparts="tier"
    )
    assert res_tier.iloc[0]["n_counterpart_instances"] == 5

    # 4. Multi-sample coordinate matching
    # Duplicate df for S2
    df_s2 = df.copy()
    df_s2["Sample_ID"] = "S2"
    df_multi = pd.concat([df, df_s2], ignore_index=True)

    res_multi = screen_ftu_trajectory(
        df_multi, target="Glom", sample_filter=None, include_counterparts=True, match_counterparts="coordinate_bounds"
    )
    assert "n_counterpart_instances" in res_multi.columns
    assert "n_counterpart_cells" in res_multi.columns
    assert "n_target_instances" in res_multi.columns
    assert "n_target_cells" in res_multi.columns
    assert "meta_z_specificity" in res_multi.columns
    assert "median_cliffs_delta" in res_multi.columns
    assert res_multi.iloc[0]["n_counterpart_instances"] == 10  # 5 per sample * 2 samples
