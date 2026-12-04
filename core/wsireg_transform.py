"""Apply wsireg/elastix transform JSON sequences to 2D coordinate arrays."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path
from typing import Sequence

import numpy as np
import SimpleITK as sitk


def elastix_transform_to_simpleitk(tform: dict) -> sitk.Transform:
    """Convert one elastix parameter map into a SimpleITK transform."""
    transform_name = tform["Transform"][0]

    if transform_name == "EulerTransform":
        transform = sitk.Euler2DTransform()
        transform.SetFixedParameters([float(p) for p in tform["CenterOfRotationPoint"]])
        transform.SetParameters([float(p) for p in tform["TransformParameters"]])
        return transform

    if transform_name == "AffineTransform":
        transform = sitk.AffineTransform(2)
        transform.SetFixedParameters([float(p) for p in tform["CenterOfRotationPoint"]])
        transform.SetParameters([float(p) for p in tform["TransformParameters"]])
        return transform

    if transform_name == "BSplineTransform":
        transform = sitk.BSplineTransform(2, 3)
        transform.SetTransformDomainOrigin([float(p) for p in tform["Origin"]])
        transform.SetTransformDomainPhysicalDimensions([int(p) for p in tform["Size"]])
        transform.SetTransformDomainDirection([float(p) for p in tform["Direction"]])

        fixed_parameters = [int(p) for p in tform["GridSize"]]
        fixed_parameters += [float(p) for p in tform["GridOrigin"]]
        fixed_parameters += [float(p) for p in tform["GridSpacing"]]
        fixed_parameters += [float(p) for p in tform["GridDirection"]]
        transform.SetFixedParameters(fixed_parameters)
        transform.SetParameters([float(p) for p in tform["TransformParameters"]])
        return transform

    raise ValueError(f"Unsupported elastix transform: {transform_name}")


@lru_cache(maxsize=8)
def load_wsireg_composite_transform(json_path: str | Path) -> sitk.CompositeTransform:
    """Load a wsireg transformations JSON and build its forward composite transform."""
    path = Path(json_path)
    with path.open("r", encoding="utf-8") as handle:
        transform_data = json.load(handle)

    composite = sitk.CompositeTransform(2)
    stages = []
    for transform_maps in transform_data.values():
        if not isinstance(transform_maps, list):
            raise ValueError(f"Unexpected wsireg section in {path}")
        for transform_map in transform_maps:
            stages.append(transform_map)
    for transform_map in reversed(stages):
        composite.AddTransform(elastix_transform_to_simpleitk(transform_map))
    return composite


def transform_wsireg_points(
    points_xy_px: np.ndarray,
    json_path: str | Path,
    source_pixel_size_um: float = 0.65,
    target_pixel_size_um: float = 0.65,
) -> np.ndarray:
    """Transform source (x, y) pixel points using a wsireg forward transform."""
    points = np.asarray(points_xy_px, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 2:
        raise ValueError(f"Expected Nx2 points, got shape {points.shape}")
    if len(points) == 0:
        return points.copy()

    composite = load_wsireg_composite_transform(json_path)
    physical_points = points * float(source_pixel_size_um)
    transformed_physical = np.array(
        [composite.TransformPoint(tuple(point)) for point in physical_points],
        dtype=np.float64,
    )
    return transformed_physical / float(target_pixel_size_um)
