#!/usr/bin/env python3
"""Create FOV-local cell ROI rois from a whole-slide projected cell parquet."""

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

from core.roi_transform import (
    derive_polygon_geometry,
    filter_and_crop_polygon,
    load_i2r_transform,
    transform_coordinates,
)


DEFAULT_INPUT = (
    r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data"
    r"\gradient-analysis_output\cortico_medullary_projected_cells.parquet"
)
DEFAULT_FOV_ROOT = (
    r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline"
    r"\HSI_data\image_database"
)
DEFAULT_OUTPUT = (
    r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data"
    r"\gradient-analysis_output\cortico_medullary_fov_cell_affine-rois.parquet"
)

SAMPLE_PREFIXES = {
    "S21": "S21-K21_198_3",
    "S24": "S24-K21_273_3",
}


def find_fov_transform(fov_dir: Path) -> Path | None:
    """Find one visible Protein i2r JSON matching the exact FOV folder name."""
    prefix = f"Protein-{fov_dir.name}"
    matches = [
        path for path in fov_dir.iterdir()
        if path.is_file()
        and not path.name.startswith("._")
        and path.name.startswith(prefix)
        and path.name.endswith(".i2r.json")
    ]
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        raise RuntimeError(
            f"Ambiguous Protein i2r files in {fov_dir.name}: "
            + ", ".join(path.name for path in matches)
        )
    return None


def create_fov_cell_rois(
    input_path: str | Path,
    fov_root: str | Path,
    output_path: str | Path,
) -> tuple[pd.DataFrame, dict[str, int]]:
    input_path = Path(input_path)
    fov_root = Path(fov_root)
    output_path = Path(output_path)

    source = pd.read_parquet(input_path)
    if "Vertices_JSON" not in source.columns:
        raise ValueError("Input parquet must contain Vertices_JSON")
    if "Sample_ID" not in source.columns:
        raise ValueError("Input parquet must contain Sample_ID")
    if "UID" not in source.columns:
        raise ValueError("Input parquet must contain UID")

    output_rows: list[pd.Series] = []
    output_index: list = []
    stats = {
        "folders_scanned": 0,
        "folders_matched": 0,
        "folders_skipped": 0,
        "ambiguous_folders": 0,
        "source_polygons_considered": 0,
        "output_polygons": 0,
    }

    sample_cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    for sample_id in SAMPLE_PREFIXES.values():
        source_positions = np.flatnonzero(source["Sample_ID"].eq(sample_id).to_numpy())
        if len(source_positions) == 0:
            sample_cache[sample_id] = (source_positions, np.empty(0, dtype=np.int64), np.empty((0, 2), dtype=np.float64))
            continue
        polygon_groups = [
            np.asarray(json.loads(source.iloc[position]["Vertices_JSON"]), dtype=np.float64)
            for position in source_positions
        ]
        counts = np.fromiter((len(points) for points in polygon_groups), dtype=np.int64)
        flat_points = np.concatenate(polygon_groups, axis=0)
        sample_cache[sample_id] = (source_positions, counts, flat_points)

    for fov_dir in sorted(path for path in fov_root.iterdir() if path.is_dir()):
        stats["folders_scanned"] += 1
        try:
            transform_path = find_fov_transform(fov_dir)
        except RuntimeError as error:
            stats["ambiguous_folders"] += 1
            print(f"[SKIP] {error}")
            continue
        if transform_path is None:
            stats["folders_skipped"] += 1
            continue

        sample_prefix = next(
            (prefix for prefix in SAMPLE_PREFIXES if fov_dir.name.startswith(prefix)),
            None,
        )
        if sample_prefix is None:
            stats["folders_skipped"] += 1
            print(f"[SKIP] Could not map sample prefix for {fov_dir.name}")
            continue

        sample_id = SAMPLE_PREFIXES[sample_prefix]
        transform_info = load_i2r_transform(transform_path, use_inverse=True)
        matrix = transform_info.matrix
        target_shape = transform_info.target_shape
        if target_shape is None:
            stats["folders_skipped"] += 1
            print(f"[SKIP] No inverse moving image shape in {transform_path}")
            continue

        image_height = int(target_shape[0])
        image_width = int(target_shape[1])
        stats["folders_matched"] += 1

        source_positions, counts, flat_points = sample_cache[sample_id]
        stats["source_polygons_considered"] += len(source_positions)
        if len(source_positions) == 0:
            continue

        transformed_flat = transform_coordinates(flat_points, matrix)
        transformed_groups = np.split(
            transformed_flat,
            np.cumsum(counts)[:-1],
        )

        polygon_ids = np.repeat(
            np.arange(len(source_positions), dtype=np.int64),
            counts,
        )
        inside_vertex = (
            (transformed_flat[:, 0] >= 0.0)
            & (transformed_flat[:, 0] < float(image_width))
            & (transformed_flat[:, 1] >= 0.0)
            & (transformed_flat[:, 1] < float(image_height))
        )
        polygon_inside = np.bincount(
            polygon_ids,
            weights=inside_vertex.astype(np.float64),
            minlength=len(source_positions),
        ) > 0
        kept_local_positions = np.flatnonzero(polygon_inside)

        kept_for_fov = 0
        for local_position in kept_local_positions:
            position = source_positions[local_position]
            points = transformed_groups[local_position]
            pts = np.asarray(points, dtype=np.float64)
            retained = filter_and_crop_polygon(
                pts.tolist(),
                canvas_w=float(image_width),
                canvas_h=float(image_height),
                crop_mode="intersect",
            )
            if retained is None:
                continue

            closed_vertices, centroid_x, centroid_y, area, wkt = derive_polygon_geometry(
                retained,
                precision=3,
            )
            row = source.iloc[position].copy(deep=True)
            row["Image_Name"] = fov_dir.name
            row["Vertices_JSON"] = json.dumps(closed_vertices, separators=(",", ":"))
            row["Centroid_X"] = round(centroid_x, 3)
            row["Centroid_Y"] = round(centroid_y, 3)
            row["Area_px"] = round(area, 2)
            row["Geometry_WKT"] = wkt
            row["Image_Width"] = image_width
            row["Image_Height"] = image_height
            output_rows.append(row)
            output_index.append(row.name)
            kept_for_fov += 1

        stats["output_polygons"] += kept_for_fov
        print(
            f"[FOV] {fov_dir.name}: {kept_for_fov:,} retained "
            f"({image_width}x{image_height})"
        )

    if not output_rows:
        combined = source.iloc[0:0].copy(deep=True)
    else:
        combined = pd.DataFrame(output_rows, index=pd.Index(output_index, name=source.index.name))

    if "Image_Width" not in combined.columns:
        combined["Image_Width"] = pd.Series(dtype="int64")
    if "Image_Height" not in combined.columns:
        combined["Image_Height"] = pd.Series(dtype="int64")
    if "Geometry_WKT" not in combined.columns:
        combined["Geometry_WKT"] = pd.Series(dtype="object")

    combined["Centroid_X"] = combined["Centroid_X"].astype("float64")
    combined["Centroid_Y"] = combined["Centroid_Y"].astype("float64")
    combined["Area_px"] = combined["Area_px"].astype("float64")
    combined["Vertices_JSON"] = combined["Vertices_JSON"].astype("object")
    combined["Geometry_WKT"] = combined["Geometry_WKT"].astype("object")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    combined.to_parquet(output_path, index=True)
    return combined, stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create combined FOV-local cell ROI polygons from whole-slide projected cells."
    )
    parser.add_argument("--input", default=DEFAULT_INPUT)
    parser.add_argument("--fov-root", default=DEFAULT_FOV_ROOT)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    combined, stats = create_fov_cell_rois(
        args.input,
        args.fov_root,
        args.output,
    )
    print(f"[DONE] Saved {len(combined):,} FOV ROIs to {args.output}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
