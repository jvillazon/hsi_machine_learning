

from query_statistics import load_statistics_data, query_significant_results
# Load cached parquet/csv outputs
data = load_statistics_data()
# Query significant results
sig_df = query_significant_results(
    data_dict=data,
    alpha=0.05,
    use_fdr=True,                    # Use Benjamini-Hochberg FDR q-values
    metric_pattern=[
        "CL",
        "SM",
        "Redox",
        "Lipid",
        "Collagen",
    ],
    facets=[
        "Glom",
        # "Cluster2",
        # "Cluster3",
        # "Cluster4",
        # "Cluster5",
        # "Cluster6",
        # "Cluster7",
        # "Cluster8",
        # "Cluster9",
        # "Cluster10",
        # "Cluster11",
        # "Cluster13",
        # "Cluster14",
        # "Cluster15",
        # "Cluster16",
        # "Cluster17",
        # "Cluster18",
        # "Cluster19",
        # "Cluster20",
        # "Cluster21",
        # "Cluster22",
        # "Cluster23",
        # "Cluster24",
        # "Cluster25",
        # "Cluster26"
    ],            # Subgroup / region / cluster
    group_by='Region',
    groups=[
        'inner cortex',
        'outer cortex',
        ],
    group_mode='both',
    min_cliffs_delta=0.1             # Filter by effect size
)
# Display key columns
print(sig_df[["analysis_context", "item", "direction", "cliffs_delta", "q_fdr_bh", "is_biologically_significant"]])
print('done')