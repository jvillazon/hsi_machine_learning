#!/usr/bin/env python3
"""Transform projected cell ROI vertices using wsireg JSON registrations."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
import numpy as np

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from core.wsireg_transform import transform_wsireg_points


DEFAULT_INPUT = (
    r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data"
    r"\gradient-analysis_output\cortico_medullary_projected_cells.parquet"
)

SAMPLE_TRANSFORMS = {
    "S21-K21_198_3": (
        r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\CODEX"
        r"\K21_198_3-Clusters_to_postAF.wsireg\Transformations"
        r"\K21_198_3-Clusters-transformed_to_K21_198_3_DAPI_Masks_transformations.json"
    ),
    "S24-K21_273_3": (
        r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\CODEX"
        r"\K21_273_3-Clusters_to_postAF.wsireg\Transformations"
        r"\K21_273_3-Clusters-transformed_to_K21_273_3_DAPI_Masks_transformations.json"
    ),
}


def transform_vertices_json(
    vertices_json: str,
    transform_json: str,
    source_pixel_size_um: float = 0.65,
    target_pixel_size_um: float = 0.65,
) -> str:
    vertices = json.loads(vertices_json)
    transformed = transform_wsireg_points(
        vertices,
        transform_json,
        source_pixel_size_um=source_pixel_size_um,
        target_pixel_size_um=target_pixel_size_um,
    )
    return json.dumps(transformed.tolist(), separators=(",", ":"))


def derive_polygon_geometry(
    vertex_groups: list[np.ndarray],
) -> tuple[list[str], list[str], np.ndarray, np.ndarray, np.ndarray]:
    """Derive JSON, WKT, centroid, and area from transformed polygon groups."""
    vertices_json: list[str] = []
    wkt_values: list[str] = []
    centroids = np.empty((len(vertex_groups), 2), dtype=np.float64)
    areas = np.empty(len(vertex_groups), dtype=np.float64)

    for index, points in enumerate(vertex_groups):
        if len(points) > 2 and np.allclose(points[0], points[-1]):
            points = points[:-1]

        closed_points = np.vstack([points, points[0]]) if len(points) >= 3 else points
        vertices_json.append(json.dumps(closed_points.tolist(), separators=(",", ":")))
        centroids[index] = np.mean(points, axis=0) if len(points) else (np.nan, np.nan)

        if len(points) >= 3:
            cross = (
                points[:, 0] * np.roll(points[:, 1], -1)
                - points[:, 1] * np.roll(points[:, 0], -1)
            )
            areas[index] = 0.5 * abs(float(np.sum(cross)))
            wkt_values.append(
                "POLYGON ((" + ", ".join(
                    f"{x:.3f} {y:.3f}" for x, y in closed_points
                ) + "))"
            )
        else:
            areas[index] = 0.0
            wkt_values.append("")

    return vertices_json, wkt_values, centroids[:, 0], centroids[:, 1], areas


def transform_projected_cells(
    input_path: str | Path,
    output_path: str | Path,
) -> pd.DataFrame:
    input_path = Path(input_path)
    output_path = Path(output_path)
    dataframe = pd.read_parquet(input_path)

    if "Vertices_JSON" not in dataframe.columns:
        raise ValueError("Input parquet must contain a Vertices_JSON column")
    if "Sample_ID" not in dataframe.columns:
        raise ValueError("Input parquet must contain a Sample_ID column")

    result = dataframe.copy(deep=True)
    result["Centroid_X"] = result["Centroid_X"].astype("float64")
    result["Centroid_Y"] = result["Centroid_Y"].astype("float64")
    result["Area_px"] = result["Area_px"].astype("float64")
    result["Vertices_JSON"] = result["Vertices_JSON"].astype("object")

    for sample_id, transform_json in SAMPLE_TRANSFORMS.items():
        mask = result["Sample_ID"].eq(sample_id)
        if not mask.any():
            continue
        print(f"Transforming {mask.sum():,} {sample_id} polygons")
        indices = np.flatnonzero(mask.to_numpy())
        source_groups = [
            np.asarray(json.loads(value), dtype=np.float64)
            for value in result.iloc[indices]["Vertices_JSON"].tolist()
        ]

        counts = np.fromiter((len(points) for points in source_groups), dtype=np.int64)
        flat_points = np.concatenate(source_groups, axis=0)
        transformed_points = transform_wsireg_points(
            flat_points,
            transform_json,
            source_pixel_size_um=0.65,
            target_pixel_size_um=0.65,
        )
        transformed_groups = [
            points.copy()
            for points in np.split(transformed_points, np.cumsum(counts)[:-1])
        ]

        vertices_json, wkt_values, centroid_x, centroid_y, areas = derive_polygon_geometry(
            transformed_groups
        )

        result.loc[indices, "Vertices_JSON"] = vertices_json
        result.loc[indices, "Centroid_X"] = centroid_x
        result.loc[indices, "Centroid_Y"] = centroid_y
        result.loc[indices, "Area_px"] = areas
        # if "Geometry_WKT" not in result.columns:
        #     result["Geometry_WKT"] = pd.Series("", index=result.index, dtype="object")
        # result.loc[indices, "Geometry_WKT"] = wkt_values

    result["Centroid_X"] = result["Centroid_X"].astype("float64")
    result["Centroid_Y"] = result["Centroid_Y"].astype("float64")
    result["Area_px"] = result["Area_px"].astype("float64")
    result["Vertices_JSON"] = result["Vertices_JSON"].astype("object")
    # result["Geometry_WKT"] = result["Geometry_WKT"].astype("object")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(output_path, index=False)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Transform only Vertices_JSON in the cortico-medullary projected cell parquet."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument(
        "--output",
        default=str(Path(DEFAULT_INPUT).with_name("cortico_medullary_projected_cells_wsireg-2.parquet")),
    )
    args = parser.parse_args()

    result = transform_projected_cells(args.input, args.output)
    print(f"Saved {len(result):,} rows to {args.output}")


if __name__ == "__main__":
    main()
