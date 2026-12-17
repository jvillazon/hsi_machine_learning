#!/usr/bin/env python3
"""
image_masking_updated.py
========================
Multi-scale geometry-dilated ROI quantifier.

Core Architecture (GeometryQuantifier):
- Converts physical dilation distances (in micrometers) to ROI coordinate pixels
  using the ROI table's pixel resolution (`dilation_px = int(dilation_um / resolution)`),
  defaulting to a resolution of 1.0 when not specified in the table or configuration.
- Supports two image alignment modes:
  * 'aligned': Value image shares the same coordinate grid as the ROI polygons.
    - `overlapping=False` (default): All ROIs are rasterized onto a shared 2D label
      canvas once per sample, expanded via Voronoi Euclidean distance transform, and
      aggregated with vectorized `np.lexsort` / `np.bincount`.
    - `overlapping=True`: Each ROI is rasterized independently in its own local
      bounding box so overlapping polygons do not overwrite each other, computing
      only the per-ROI median (or mean) over strictly positive finite pixels.
  * 'unaligned': Value image resides in a different coordinate space or resolution
    linked via a 3x3 affine/projective transformation matrix (.i2r.json). Each ROI
    polygon is dilated in native ROI space, projected into the target image space,
    and rasterized into flat 1D `(flat_roi_ids, flat_pixel_indices)` arrays, which
    naturally preserves overlapping ROIs.
- Quantifies per-ROI median (or mean) across strictly positive, finite pixels
  (`(val > 0) & np.isfinite(val)`).
"""

import os
import glob
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple, Optional, Any, Union

import numpy as np
import pandas as pd
import tifffile
import cv2
import scipy.ndimage as ndi


# ==============================================================================
# 1. CONFIGURATION & METADATA
# ==============================================================================

CONFIG = {
    # Root directory containing sample subdirectories
    'base_dir': r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\WSI_data\Dataset_Root",
    'samples': None,  # List of sample folder names (e.g. ['S21-K21_198_3', 'S24-K21_273_3']), or None to process all matching folders in base_dir
    'roi_file_pattern': "{sample_id}_enriched_cell_rois-k5.parquet",

    # Output destination for the concatenated multi-sample Parquet dataset
    'output_dir': r"C:\Users\jvill\OneDrive - UC San Diego\integrated_pipeline\WSI_data\WSI_data\Dataset_Root\rois-FIB-DN-ftu-glom-all",
    'output_filename': "cell_rois_collagen_12_09_06.parquet",
    'save_per_sample_parquet': False,
    'export_csv': True,

    # Default ROI coordinate space resolution (µm per pixel) if not present in the ROI table.
    'pixel_size_um': 1,

    # Physical dilation distances (µm) converted via int(dilation_um / resolution)
    'int_dilation_um': 2,
    'col_dilation_um': 20,

    # Set True when ROIs may overlap (uses independent local-bbox masks for aligned images)
    'overlapping': False,

    # Aggregation across positive finite pixels within each ROI ('median' or 'mean')
    'roi_pixel_agg': 'median',
    # Per-sample robust normalization ((x - median) / IQR) across non-NaN ROI medians
    'robust_normalize_per_sample': True,
    'skip_robust_norm_cols': ['Collagen_Thickness', 'Collagen_Coherence'],
}

# Optional sample-level experimental metadata attached during multi-sample processing
METADATA = {
    'S24-K21_273_3': {'condition': 'Reference'},
    'S21-K21_198_3': {'condition': 'Reference'},
}

# Scheduled value image configurations.
# Paths may contain {sample_dir}, {sample_id}, or {core_id} placeholders and glob wildcards (*).
VAL_CONFIGS = [
    # {
    #     'name': 'Negative_Ion',
    #     'type': 'unaligned',
    #     'image_path': r"{sample_dir}\values\*neg_ion.tiff",
    #     'annotations': r"{sample_dir}\annotations\neg_ion-annotations.csv",
    #     'transform_json': r"{sample_dir}\transform\*neg_ion*.i2r.json",
    #     'reverse_transform': True,
    #     'dilation_um': CONFIG['int_dilation_um'],
    #     'prefix': '',
    # },
    # {
    #     'name': 'Positive_Ion',
    #     'type': 'unaligned',
    #     'image_path': r"{sample_dir}\values\*pos_ion.tiff",
    #     'annotations': r"{sample_dir}\annotations\pos_ion-annotations.csv",
    #     'transform_json': r"{sample_dir}\transform\*pos_ion*.i2r.json",
    #     'reverse_transform': True,
    #     'dilation_um': CONFIG['int_dilation_um'],
    #     'prefix': '',
    # },
    # {
    #     'name': 'Redox_Ratio',
    #     'type': 'aligned',
    #     'image_path': r"{sample_dir}\values\*-Redox-ratio.ome.tif*",
    #     'annotations': {0: 'Redox'},
    #     'transform_json': None,
    #     'reverse_transform': False,
    #     'dilation_um': CONFIG['int_dilation_um'],
    #     'prefix': '',
    # },
    # {
    #     'name': 'Lipid_Unsaturation_Ratio',
    #     'type': 'aligned',
    #     'image_path': r"{sample_dir}\values\*-Lipid_Unsaturation-ratio.ome.tif*",
    #     'annotations': {0: 'Lipid_Unsaturation'},
    #     'transform_json': None,
    #     'reverse_transform': False,
    #     'dilation_um': CONFIG['int_dilation_um'],
    #     'prefix': '',
    # },
    # {
    #     'name': 'Lipid_to_Protein_Ratio',
    #     'type': 'aligned',
    #     'image_path': r"{sample_dir}\values\*-Lipid_to_Protein-ratio.ome.tif*",
    #     'annotations': {0: 'Lipid_to_Protein'},
    #     'transform_json': None,
    #     'reverse_transform': False,
    #     'dilation_um': CONFIG['int_dilation_um'],
    #     'prefix': '',
    # },
    {
        'name': 'Collagen_Thickness',
        'type': 'aligned',
        'image_path': r"{sample_dir}\values\*-Collagen_Thickness-collagen*tif*",
        'annotations': {0: 'Collagen_Thickness'},
        'transform_json': None,
        'reverse_transform': False,
        'dilation_um': CONFIG['col_dilation_um'],
        'prefix': '',
    },
    {
        'name': 'Collagen_Coherence',
        'type': 'aligned',
        'image_path': r"{sample_dir}\values\*-Collagen_Coherence-collagen*tif*",
        'annotations': {0: 'Collagen_Coherence'},
        'transform_json': None,
        'reverse_transform': False,
        'dilation_um': CONFIG['col_dilation_um'],
        'prefix': '',
    },
]


# ==============================================================================
# 2. RESOLUTION, ANNOTATION & TRANSFORMATION HELPERS
# ==============================================================================

def resolve_roi_resolution(df: pd.DataFrame, default_resolution: Optional[float] = None) -> float:
    """
    Determine the pixel resolution (µm/px) of the ROI coordinate space.
    Reads from the ROI DataFrame's resolution column if present; otherwise falls
    back to `default_resolution` (or 1.0 if unset).
    """
    col_map = {str(c).strip().lower(): c for c in df.columns}
    for candidate in ("pixel_size_um", "pixel_size", "resolution_um", "resolution"):
        if candidate in col_map:
            col_name = col_map[candidate]
            valid_vals = pd.to_numeric(df[col_name], errors='coerce').dropna()
            if len(valid_vals) > 0 and float(valid_vals.iloc[0]) > 0:
                return float(valid_vals.iloc[0])

    if default_resolution is not None and float(default_resolution) > 0:
        return float(default_resolution)

    return 1.0


def compute_dilation_pixels(
    dilation_um: Optional[float],
    resolution: float = 1.0,
    fallback_px: Optional[int] = None
) -> int:
    """
    Convert a physical dilation distance in micrometers to integer pixels in ROI space:
        dilation_px = int(dilation_um / resolution)
    """
    if dilation_um is not None:
        if dilation_um <= 0 or resolution <= 0:
            return 0
        return int(dilation_um / resolution)
    if fallback_px is not None:
        return max(0, int(fallback_px))
    return 0


def load_channel_annotations(annotations_source: Union[str, Dict, None], num_channels: int) -> Dict[int, str]:
    """
    Parse channel names from a dictionary or CSV file.
    Supports both headerless and headed two-column CSV files (name + numeric identifier)
    and disambiguates repeated channel labels so each channel receives a unique name.
    Returns mapping: {channel_idx: channel_name}.
    """
    if isinstance(annotations_source, dict):
        mapping = {}
        for k, v in annotations_source.items():
            try:
                idx = int(k)
                if isinstance(v, dict):
                    name = str(v.get('slice_name', v.get('name', f"Channel_{idx}")))
                else:
                    name = str(v)
                mapping[idx] = name
            except (ValueError, TypeError):
                continue
        for i in range(num_channels):
            if i not in mapping:
                mapping[i] = f"Channel_{i}"
        return mapping

    if isinstance(annotations_source, str) and os.path.exists(annotations_source):
        ext = os.path.splitext(annotations_source)[1].lower()
        if ext == '.csv':
            try:
                annot_df = pd.read_csv(annotations_source, header=None)
                if len(annot_df) > 0:
                    r0_vals = [str(x).strip().lower() for x in annot_df.iloc[0].values]
                    if any(h in r0_vals for h in ("mz", "m/z", "name", "annotation", "channel")):
                        annot_df = annot_df.iloc[1:].reset_index(drop=True)

                    if annot_df.shape[1] >= 2:
                        c0_num = pd.to_numeric(annot_df.iloc[:, 0], errors='coerce').notna().mean()
                        c1_num = pd.to_numeric(annot_df.iloc[:, 1], errors='coerce').notna().mean()
                        if c0_num > c1_num:
                            id_series = annot_df.iloc[:, 0].astype(str).str.strip()
                            name_series = annot_df.iloc[:, 1].astype(str).str.strip()
                        else:
                            name_series = annot_df.iloc[:, 0].astype(str).str.strip()
                            id_series = annot_df.iloc[:, 1].astype(str).str.strip()

                        base_names = name_series.tolist()
                        channel_ids = id_series.tolist()
                        name_counts = pd.Series(base_names).value_counts()

                        names = []
                        for nm, ch_id in zip(base_names, channel_ids):
                            if nm.lower() == "unknown" or name_counts.get(nm, 0) > 1:
                                names.append(f"{nm} ({ch_id})")
                            else:
                                names.append(nm)
                    else:
                        names = annot_df.iloc[:, 0].astype(str).str.strip().tolist()

                    mapping = {i: names[i] for i in range(min(num_channels, len(names)))}
                    for i in range(len(mapping), num_channels):
                        mapping[i] = f"Channel_{i}"
                    return mapping
            except Exception as e:
                print(f"[Warning] Could not load CSV annotations from '{annotations_source}': {e}")

    return {i: f"Channel_{i}" for i in range(num_channels)}


def load_affine_matrix(
    json_path: str,
    use_inverse: bool = True,
    reverse: Optional[bool] = None
) -> Tuple[np.ndarray, Optional[Tuple[int, int]]]:
    """
    Parse a 3x3 affine or projective transformation matrix from a JSON registration file.
    When `use_inverse=True`, loads `matrix_xy_px_inv` directly or inverts `matrix_xy_px`.
    """
    if reverse is not None:
        use_inverse = reverse

    try:
        from core.roi_transform import load_i2r_transform
        t_info = load_i2r_transform(json_path, use_inverse=use_inverse)
        return t_info.matrix, t_info.target_shape
    except ImportError:
        pass

    if not os.path.exists(json_path):
        raise FileNotFoundError(f"Transform JSON file not found: {json_path}")

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    target_shape = None
    if 'moving_paths' in data and len(data['moving_paths']) > 0 and use_inverse:
        mp = data['moving_paths'][0]
        if 'image_shape' in mp:
            target_shape = tuple(mp['image_shape'][:2])
    elif 'fixed_paths' in data and len(data['fixed_paths']) > 0 and not use_inverse:
        fp = data['fixed_paths'][0]
        if 'image_shape' in fp:
            target_shape = tuple(fp['image_shape'][:2])

    if use_inverse and 'matrix_xy_px_inv' in data:
        mat = np.array(data['matrix_xy_px_inv'], dtype=np.float64)
    elif 'matrix_xy_px' in data:
        mat = np.array(data['matrix_xy_px'], dtype=np.float64)
        if use_inverse:
            mat = np.linalg.inv(mat)
    elif 'matrix' in data or 'transform_matrix' in data:
        parsed_mat = data.get('matrix', data.get('transform_matrix'))
        mat = np.array(parsed_mat, dtype=np.float64)
        if mat.shape == (2, 3):
            mat = np.vstack([mat, [0.0, 0.0, 1.0]])
        if use_inverse:
            mat = np.linalg.inv(mat)
    else:
        raise ValueError(f"Could not find valid transformation matrix in: {json_path}")

    return mat, target_shape


# ==============================================================================
# 3. 3D MASK INSTANCE EXTRACTOR
# ==============================================================================

# ==============================================================================
# 3. MULTI-SCALE GEOMETRY-DILATED QUANTIFIER
# ==============================================================================

class GeometryQuantifier:
    """
    Quantifies multi-channel and single-channel value images across ROI polygons
    using physical micrometer dilations converted into ROI coordinate pixels.

    Caching Mechanisms:
    - `_aligned_base_canvas_cache`: Stores the un-dilated 2D integer label canvas
      for aligned images keyed by `(sample_key, canvas_h, canvas_w, n_rois)` so
      polygon rasterization occurs only once per sample canvas size.
    - `_aligned_dilated_cache`: Stores the active pixel mask and ROI IDs after
      Voronoi Euclidean distance transform dilation keyed by
      `(sample_key, canvas_h, canvas_w, n_rois, dilation_px)` so images sharing
      the same dilation radius reuse the dilated mask directly.
    - `_unaligned_index_cache`: Stores the flat 1D `(flat_roi_ids, flat_pixel_indices)`
      lookup arrays for unaligned images keyed by
      `(sample_key, abs_transform_json, use_inverse, target_h, target_w, n_rois, dilation_px)`.
    """

    def __init__(self, default_resolution: float = 1.0):
        self.default_resolution = float(default_resolution) if default_resolution and default_resolution > 0 else 1.0
        self._aligned_base_canvas_cache: Dict[Tuple, np.ndarray] = {}
        self._aligned_dilated_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}
        self._aligned_bbox_cache: Dict[Tuple, List[Optional[Tuple[int, int, int, int, np.ndarray]]]] = {}
        self._unaligned_index_cache: Dict[Tuple, Tuple[np.ndarray, np.ndarray]] = {}

    def clear_cache(self):
        """Clear all cached canvases and coordinate lookup arrays."""
        self._aligned_base_canvas_cache.clear()
        self._aligned_dilated_cache.clear()
        self._aligned_bbox_cache.clear()
        self._unaligned_index_cache.clear()

    @staticmethod
    def _resolve_sample_key(df: pd.DataFrame) -> str:
        for col in ("Sample_ID", "tissue_id", "sample_id"):
            if col in df.columns and len(df) > 0:
                return str(df[col].iloc[0])
        return f"df_{id(df)}"

    @staticmethod
    def _dilate_labeled_canvas(labels: np.ndarray, dilation_px: int, tile_size: int = 4096) -> np.ndarray:
        """
        Expand all labeled ROI boundaries simultaneously by `dilation_px` pixels
        using a Euclidean distance transform (Voronoi-like expansion) so neighboring
        ROIs do not overwrite each other.

        Uses tiled processing to prevent allocating multi-gigabyte index arrays
        on large whole-slide image canvases.
        """
        if dilation_px <= 0:
            return labels

        active = np.where(labels > 0)
        if len(active[0]) == 0:
            return labels

        y_min = max(0, int(active[0].min()) - dilation_px)
        y_max = min(labels.shape[0], int(active[0].max()) + dilation_px + 1)
        x_min = max(0, int(active[1].min()) - dilation_px)
        x_max = min(labels.shape[1], int(active[1].max()) + dilation_px + 1)

        sub_h = y_max - y_min
        sub_w = x_max - x_min

        # For smaller sub-canvases, compute in a single pass
        if sub_h * sub_w < tile_size * tile_size:
            sub = labels[y_min:y_max, x_min:x_max]
            dist, (idx_y, idx_x) = ndi.distance_transform_edt(sub == 0, return_indices=True)
            dilated_sub = sub.copy()
            mask = (dist > 0) & (dist <= dilation_px)
            dilated_sub[mask] = sub[idx_y[mask], idx_x[mask]]

            out = labels.copy()
            out[y_min:y_max, x_min:x_max] = dilated_sub
            return out

        # Tiled processing for large WSI canvases
        out = labels.copy()
        pad = dilation_px + 2

        for y0 in range(y_min, y_max, tile_size):
            y1 = min(y_max, y0 + tile_size)
            y0_pad = max(0, y0 - pad)
            y1_pad = min(labels.shape[0], y1 + pad)

            for x0 in range(x_min, x_max, tile_size):
                x1 = min(x_max, x0 + tile_size)
                x0_pad = max(0, x0 - pad)
                x1_pad = min(labels.shape[1], x1 + pad)

                tile_labels = labels[y0_pad:y1_pad, x0_pad:x1_pad]
                if not np.any(tile_labels > 0):
                    continue

                dist, (iy, ix) = ndi.distance_transform_edt(tile_labels == 0, return_indices=True)
                mask = (dist > 0) & (dist <= dilation_px)

                # Map back to [y0:y1, x0:x1] within the padded tile
                local_y0 = y0 - y0_pad
                local_y1 = local_y0 + (y1 - y0)
                local_x0 = x0 - x0_pad
                local_x1 = local_x0 + (x1 - x0)

                tile_mask = mask[local_y0:local_y1, local_x0:local_x1]
                if np.any(tile_mask):
                    tile_iy = iy[local_y0:local_y1, local_x0:local_x1]
                    tile_ix = ix[local_y0:local_y1, local_x0:local_x1]

                    target_slice = out[y0:y1, x0:x1]
                    valid_fill = tile_mask & (target_slice == 0)
                    target_slice[valid_fill] = tile_labels[tile_iy[valid_fill], tile_ix[valid_fill]]

        return out

    @staticmethod
    def _dilate_polygon_vertices(
        pts: np.ndarray,
        dilation_px: float,
        cx: Optional[float] = None,
        cy: Optional[float] = None
    ) -> np.ndarray:
        """
        Expand 2D polygon vertices radially outward from their centroid by `dilation_px`
        in the native ROI coordinate space.
        """
        if dilation_px <= 0 or len(pts) < 3:
            return pts
        if cx is None:
            cx = float(np.mean(pts[:, 0]))
        if cy is None:
            cy = float(np.mean(pts[:, 1]))
        center = np.array([cx, cy], dtype=np.float64)
        vecs = pts - center
        dists = np.linalg.norm(vecs, axis=1, keepdims=True)
        dists_safe = np.where(dists > 1e-6, dists, 1.0)
        return center + vecs * ((dists_safe + dilation_px) / dists_safe)

    @staticmethod
    def _transform_polygon_vertices(pts: np.ndarray, matrix_3x3: np.ndarray) -> np.ndarray:
        """Apply a 3x3 affine transformation matrix to an (N, 2) array of 2D vertices."""
        if len(pts) == 0:
            return pts
        homo = np.hstack([pts, np.ones((len(pts), 1), dtype=np.float64)])
        return (homo @ matrix_3x3.T)[:, :2]

    def _get_or_build_unaligned_index(
        self,
        df: pd.DataFrame,
        transform_json: str,
        use_inverse: bool,
        target_h: int,
        target_w: int,
        dilation_px: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build or retrieve cached 1D lookup arrays `(flat_roi_ids, flat_pixel_indices)`
        for an unaligned target image of dimensions `(target_h, target_w)`.

        Each ROI polygon is first dilated in its native coordinate space by `dilation_px`,
        transformed into the target image coordinate space via `transform_json`, and
        rasterized within its local bounding box so all target pixels covered by the
        ROI are recorded without neighboring ROIs overwriting each other.
        """
        sample_key = self._resolve_sample_key(df)
        abs_json = os.path.abspath(transform_json) if transform_json else ""
        n_rois = len(df)
        cache_key = (
            sample_key,
            abs_json,
            bool(use_inverse),
            int(target_h),
            int(target_w),
            int(n_rois),
            int(dilation_px)
        )

        if cache_key in self._unaligned_index_cache:
            print(f"  [Cache Hit] Reusing projected ROI-pixel index for {os.path.basename(abs_json)} (dilation={dilation_px} px)")
            return self._unaligned_index_cache[cache_key]

        t_build = time.time()
        transform_mat, _ = load_affine_matrix(transform_json, use_inverse=use_inverse)

        col_map = {str(c).strip().lower(): c for c in df.columns}
        x_col = next((col_map[c] for c in ["centroid_x", "centroid x", "x_centroid", "cx", "x"] if c in col_map), None)
        y_col = next((col_map[c] for c in ["centroid_y", "centroid y", "y_centroid", "cy", "y"] if c in col_map), None)
        v_col = next((col_map[c] for c in ["vertices_json", "vertices"] if c in col_map), None)

        if not v_col:
            raise ValueError("DataFrame must contain a 'Vertices_JSON' column for polygon dilation and transformation.")

        has_centroids = (x_col is not None and y_col is not None)
        cx_arr = pd.to_numeric(df[x_col], errors='coerce').values.astype(np.float64) if has_centroids else None
        cy_arr = pd.to_numeric(df[y_col], errors='coerce').values.astype(np.float64) if has_centroids else None

        roi_ids_chunks: List[np.ndarray] = []
        pixel_idx_chunks: List[np.ndarray] = []
        rois_in_bounds = 0

        for idx, v_entry in enumerate(df[v_col].values):
            try:
                pts_list = json.loads(v_entry) if isinstance(v_entry, str) else v_entry
                pts = np.asarray(pts_list, dtype=np.float64)
            except Exception:
                continue

            if pts.ndim != 2 or len(pts) < 3:
                continue

            cx = float(cx_arr[idx]) if (has_centroids and np.isfinite(cx_arr[idx])) else float(np.mean(pts[:, 0]))
            cy = float(cy_arr[idx]) if (has_centroids and np.isfinite(cy_arr[idx])) else float(np.mean(pts[:, 1]))

            # 1. Dilate polygon vertices in ROI coordinate space
            if dilation_px > 0:
                pts = self._dilate_polygon_vertices(pts, dilation_px, cx=cx, cy=cy)

            # 2. Transform dilated vertices into target image coordinate space
            pts_target = self._transform_polygon_vertices(pts, transform_mat)
            pts_round = np.round(pts_target).astype(np.int32)

            bbox_min_x = int(pts_round[:, 0].min())
            bbox_max_x = int(pts_round[:, 0].max())
            bbox_min_y = int(pts_round[:, 1].min())
            bbox_max_y = int(pts_round[:, 1].max())

            # Skip ROI if its transformed bounding box lies completely outside the target image
            if bbox_max_x < 0 or bbox_min_x >= target_w or bbox_max_y < 0 or bbox_min_y >= target_h:
                continue

            min_x = max(0, bbox_min_x)
            max_x = min(target_w - 1, bbox_max_x)
            min_y = max(0, bbox_min_y)
            max_y = min(target_h - 1, bbox_max_y)
            w = max_x - min_x + 1
            h = max_y - min_y + 1

            # 3. Rasterize within local bounding box to obtain covered target pixel coordinates
            if w == 1 and h == 1:
                rois_in_bounds += 1
                roi_ids_chunks.append(np.array([idx], dtype=np.int32))
                pixel_idx_chunks.append(np.array([min_y * target_w + min_x], dtype=np.int32))
            else:
                local_mask = np.zeros((h, w), dtype=np.uint8)
                local_pts = pts_round - [min_x, min_y]
                cv2.fillPoly(local_mask, [local_pts.reshape((-1, 1, 2))], 1)
                py, px = np.where(local_mask == 1)
                if len(py) == 0:
                    # Fallback to transformed centroid if polygon is thinner than a pixel center
                    c_target = self._transform_polygon_vertices(np.array([[cx, cy]], dtype=np.float64), transform_mat)[0]
                    cx_t = int(np.round(c_target[0]))
                    cy_t = int(np.round(c_target[1]))
                    if 0 <= cx_t < target_w and 0 <= cy_t < target_h:
                        rois_in_bounds += 1
                        roi_ids_chunks.append(np.array([idx], dtype=np.int32))
                        pixel_idx_chunks.append(np.array([cy_t * target_w + cx_t], dtype=np.int32))
                else:
                    rois_in_bounds += 1
                    roi_ids_chunks.append(np.full(len(py), idx, dtype=np.int32))
                    pixel_idx_chunks.append(((py + min_y) * target_w + (px + min_x)).astype(np.int32))

        if roi_ids_chunks:
            flat_roi_ids = np.concatenate(roi_ids_chunks)
            flat_pixel_indices = np.concatenate(pixel_idx_chunks)
        else:
            flat_roi_ids = np.empty(0, dtype=np.int32)
            flat_pixel_indices = np.empty(0, dtype=np.int32)

        print(
            f"  Projected & rasterized {rois_in_bounds:,d} / {n_rois:,d} ROIs "
            f"({len(flat_roi_ids):,d} ROI-pixel pairs) in {time.time() - t_build:.2f}s"
        )

        self._unaligned_index_cache[cache_key] = (flat_roi_ids, flat_pixel_indices)
        return flat_roi_ids, flat_pixel_indices

    @staticmethod
    def _aggregate_roi_values(
        roi_ids: np.ndarray,
        vals: np.ndarray,
        n_rois: int,
        agg: str = "median",
        one_based: bool = False,
    ) -> np.ndarray:
        """Vectorized per-ROI median (or mean) over positive finite pixel values."""
        out = np.full(n_rois, np.nan, dtype=np.float32)
        if len(roi_ids) == 0:
            return out
        ids0 = (roi_ids.astype(np.int64, copy=False) - 1) if one_based else roi_ids.astype(np.int64, copy=False)
        mode = str(agg or "median").strip().lower()
        if mode == "mean":
            counts = np.bincount(ids0, minlength=n_rois)
            sums = np.bincount(ids0, weights=vals, minlength=n_rois)
            return np.divide(sums, counts, out=out, where=counts > 0)
        if mode != "median":
            raise ValueError(f"Unsupported ROI pixel aggregation '{agg}'. Use 'median' or 'mean'.")

        order = np.lexsort((vals, ids0))
        s_ids = ids0[order]
        s_vals = vals[order]
        counts = np.bincount(s_ids, minlength=n_rois)
        nz = np.flatnonzero(counts > 0)
        if len(nz) == 0:
            return out
        starts = np.cumsum(counts) - counts
        i_lo = starts[nz] + (counts[nz] - 1) // 2
        i_hi = starts[nz] + counts[nz] // 2
        out[nz] = (0.5 * (s_vals[i_lo] + s_vals[i_hi])).astype(np.float32)
        return out

    def quantify_unaligned_image(
        self,
        df: pd.DataFrame,
        image_path: str,
        transform_json: str,
        annotations_source: Union[str, Dict, None],
        dilation_um: Optional[float] = None,
        dilation_px: Optional[int] = None,
        prefix: str = "",
        use_inverse: bool = True,
        agg: str = "median",
    ) -> pd.DataFrame:
        """
        Quantify an unaligned multi-channel or single-channel image by dilating ROI
        polygons in native ROI space, projecting them into the target image space via
        `transform_json`, and computing the median (or mean) of strictly positive
        finite pixels per ROI.
        """
        t0 = time.time()
        print(f"\n--- Quantifying Unaligned Image ({agg}): {os.path.basename(image_path)} ---")
        if not os.path.exists(image_path):
            print(f"[Warning] Image not found: {image_path}, skipping.")
            return df

        roi_res = resolve_roi_resolution(df, default_resolution=self.default_resolution)
        resolved_dilation_px = compute_dilation_pixels(dilation_um, resolution=roi_res, fallback_px=dilation_px)
        if dilation_um is not None:
            print(
                f"  ROI resolution: {roi_res:g} | "
                f"Dilation: {dilation_um:g} -> {resolved_dilation_px} px [int({dilation_um:g} / {roi_res:g})]"
            )
        else:
            print(f"  Dilation: {resolved_dilation_px} px")

        n_rois = len(df)
        with tifffile.TiffFile(image_path) as tif:
            num_channels = len(tif.pages)
            p0 = tif.pages[0].asarray()
            target_h, target_w = p0.shape[-2], p0.shape[-1]
            print(f"  Target image shape: {target_h} x {target_w} | Channels: {num_channels} | ROIs: {n_rois:,d}")

            flat_roi_ids, flat_pixel_indices = self._get_or_build_unaligned_index(
                df=df,
                transform_json=transform_json,
                use_inverse=use_inverse,
                target_h=target_h,
                target_w=target_w,
                dilation_px=resolved_dilation_px
            )

            channel_names = load_channel_annotations(annotations_source, num_channels)
            val_results = np.full((num_channels, n_rois), np.nan, dtype=np.float32)

            t_scan = time.time()
            if len(flat_roi_ids) > 0:
                for c in range(num_channels):
                    channel_flat = tif.pages[c].asarray().ravel()
                    sampled_vals = channel_flat[flat_pixel_indices]
                    valid_mask = (sampled_vals > 0) & np.isfinite(sampled_vals)
                    valid_roi_ids = flat_roi_ids[valid_mask]
                    valid_vals = sampled_vals[valid_mask].astype(np.float64, copy=False)
                    val_results[c] = self._aggregate_roi_values(
                        valid_roi_ids, valid_vals, n_rois=n_rois, agg=agg, one_based=False
                    )

            print(f"  Quantified {num_channels} channels ({agg} of positive finite pixels) in {time.time() - t_scan:.2f}s")

            new_cols = {}
            for c in range(num_channels):
                c_name = channel_names.get(c, f"Channel_{c}")
                col = f"{prefix}{c_name}"
                new_cols[col] = val_results[c]

            overlap_cols = [c for c in new_cols.keys() if c in df.columns]
            if overlap_cols:
                df = df.drop(columns=overlap_cols)
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

        print(f"Unaligned image quantification finished in {time.time() - t0:.2f}s")
        return df

    def _get_or_build_aligned_index(
        self,
        df: pd.DataFrame,
        canvas_h: int,
        canvas_w: int,
        dilation_px: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Build or retrieve cached `(active_mask, active_ids)` for an aligned image
        sharing the ROI coordinate space `(canvas_h, canvas_w)` and dilation radius `dilation_px`.
        """
        sample_key = self._resolve_sample_key(df)
        n_rois = len(df)
        base_key = (sample_key, int(canvas_h), int(canvas_w), int(n_rois))
        dil_key = (sample_key, int(canvas_h), int(canvas_w), int(n_rois), int(dilation_px))

        if dil_key in self._aligned_dilated_cache:
            print(f"  [Cache Hit] Reusing dilated aligned canvas for '{sample_key}' (dilation={dilation_px} px)")
            return self._aligned_dilated_cache[dil_key]

        if base_key in self._aligned_base_canvas_cache:
            print(f"  [Cache Hit] Reusing base rasterized polygon canvas for '{sample_key}'")
            base_canvas = self._aligned_base_canvas_cache[base_key]
        else:
            t_rast = time.time()
            base_canvas = np.zeros((canvas_h, canvas_w), dtype=np.int32)
            has_centroids = ("Centroid_X" in df.columns and "Centroid_Y" in df.columns)
            cx_vals = df["Centroid_X"].values if has_centroids else None
            cy_vals = df["Centroid_Y"].values if has_centroids else None

            for idx, v_entry in enumerate(df['Vertices_JSON'].values, start=1):
                pts = json.loads(v_entry) if isinstance(v_entry, str) else v_entry
                pts_arr = np.round(np.asarray(pts)).astype(np.int32).reshape((-1, 1, 2))
                cv2.fillPoly(base_canvas, [pts_arr], idx)
                if has_centroids:
                    cx = int(np.clip(np.round(cx_vals[idx - 1]), 0, canvas_w - 1))
                    cy = int(np.clip(np.round(cy_vals[idx - 1]), 0, canvas_h - 1))
                    if base_canvas[cy, cx] == 0:
                        base_canvas[cy, cx] = idx

            self._aligned_base_canvas_cache[base_key] = base_canvas
            print(f"  Rasterized {n_rois:,d} polygons on aligned canvas in {time.time() - t_rast:.2f}s")

        if dilation_px > 0:
            t_dil = time.time()
            label_canvas = self._dilate_labeled_canvas(base_canvas, dilation_px)
            print(f"  Dilated {n_rois:,d} ROIs by {dilation_px} px on aligned canvas in {time.time() - t_dil:.2f}s")
        else:
            label_canvas = base_canvas

        active_mask = label_canvas > 0
        active_ids = label_canvas[active_mask]
        self._aligned_dilated_cache[dil_key] = (active_mask, active_ids)
        return active_mask, active_ids

    def quantify_aligned_image(
        self,
        df: pd.DataFrame,
        image_path: str,
        annotations_source: Union[str, Dict, None],
        dilation_um: Optional[float] = None,
        dilation_px: Optional[int] = None,
        prefix: str = "",
        agg: str = "median",
    ) -> pd.DataFrame:
        """
        Quantify an aligned image stack sharing the ROI coordinate space using cached
        full-canvas polygon rasterization, Voronoi EDT dilation, and vectorized per-ROI
        median (or mean) over strictly positive finite pixels.
        """
        t0 = time.time()
        print(f"\n--- Quantifying Aligned Image ({agg}): {os.path.basename(image_path)} ---")
        if not os.path.exists(image_path):
            print(f"[Warning] Image not found: {image_path}, skipping.")
            return df

        roi_res = resolve_roi_resolution(df, default_resolution=self.default_resolution)
        resolved_dilation_px = compute_dilation_pixels(dilation_um, resolution=roi_res, fallback_px=dilation_px)
        if dilation_um is not None:
            print(
                f"  ROI resolution: {roi_res:g} | "
                f"Dilation: {dilation_um:g} -> {resolved_dilation_px} px [int({dilation_um:g} / {roi_res:g})]"
            )
        else:
            print(f"  Dilation: {resolved_dilation_px} px")

        with tifffile.TiffFile(image_path) as tif:
            num_channels = len(tif.pages)
            page0 = tif.pages[0]
            canvas_h, canvas_w = page0.shape[-2], page0.shape[-1]
            n_rois = len(df)
            print(f"  Aligned canvas shape: {canvas_h} x {canvas_w} | Channels: {num_channels}")

            active_mask, active_ids = self._get_or_build_aligned_index(
                df=df,
                canvas_h=canvas_h,
                canvas_w=canvas_w,
                dilation_px=resolved_dilation_px
            )

            channel_names = load_channel_annotations(annotations_source, num_channels)
            val_results = np.full((num_channels, n_rois), np.nan, dtype=np.float32)

            t_scan = time.time()
            for c in range(num_channels):
                slice_arr = tif.pages[c].asarray()
                active_vals = slice_arr[active_mask]
                pos_finite = (active_vals > 0) & np.isfinite(active_vals)
                valid_ids = active_ids[pos_finite]
                valid_vals = active_vals[pos_finite].astype(np.float64, copy=False)
                val_results[c] = self._aggregate_roi_values(
                    valid_ids, valid_vals, n_rois=n_rois, agg=agg, one_based=True
                )

            print(f"  Quantified {num_channels} channels ({agg} of positive finite pixels) in {time.time() - t_scan:.2f}s")

            new_cols = {}
            for c in range(num_channels):
                c_name = channel_names.get(c, f"Channel_{c}")
                col = f"{prefix}{c_name}"
                new_cols[col] = val_results[c]

            overlap_cols = [c for c in new_cols.keys() if c in df.columns]
            if overlap_cols:
                df = df.drop(columns=overlap_cols)
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

        print(f"Aligned image quantification finished in {time.time() - t0:.2f}s")
        return df

    def _get_or_build_aligned_overlapping_crops(
        self,
        df: pd.DataFrame,
        canvas_h: int,
        canvas_w: int,
        dilation_px: int,
    ) -> List[Optional[Tuple[int, int, int, int, np.ndarray]]]:
        """Cache per-ROI local bounding-box boolean masks for overlapping aligned ROIs."""
        sample_key = self._resolve_sample_key(df)
        cache_key = (sample_key, int(canvas_h), int(canvas_w), len(df), int(dilation_px))
        if cache_key in self._aligned_bbox_cache:
            return self._aligned_bbox_cache[cache_key]

        roi_crops: List[Optional[Tuple[int, int, int, int, np.ndarray]]] = []
        for v_entry in df['Vertices_JSON'].values:
            try:
                pts_list = json.loads(v_entry) if isinstance(v_entry, str) else v_entry
                pts = np.asarray(pts_list, dtype=np.float64)
                if pts.ndim != 2 or len(pts) < 3:
                    roi_crops.append(None)
                    continue
            except Exception:
                roi_crops.append(None)
                continue

            pts_use = self._dilate_polygon_vertices(pts, dilation_px) if dilation_px > 0 else pts
            pts_r = np.round(pts_use).astype(np.int32)
            x0 = max(0, int(pts_r[:, 0].min()))
            x1 = min(canvas_w - 1, int(pts_r[:, 0].max()))
            y0 = max(0, int(pts_r[:, 1].min()))
            y1 = min(canvas_h - 1, int(pts_r[:, 1].max()))
            if x1 < x0 or y1 < y0:
                roi_crops.append(None)
                continue
            lmask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
            cv2.fillPoly(lmask, [(pts_r - [x0, y0]).reshape((-1, 1, 2))], 1)
            roi_crops.append((y0, y1 + 1, x0, x1 + 1, lmask.astype(bool)))

        self._aligned_bbox_cache[cache_key] = roi_crops
        return roi_crops

    def quantify_aligned_overlapping(
        self,
        df: pd.DataFrame,
        image_path: str,
        annotations_source: Union[str, Dict, None],
        dilation_um: Optional[float] = None,
        dilation_px: Optional[int] = None,
        prefix: str = "",
        agg: str = "median",
    ) -> pd.DataFrame:
        """
        Quantify an aligned image stack for potentially overlapping ROIs using
        independent local bounding-box masks, computing only the per-ROI median
        (or mean) over strictly positive finite pixels.
        """
        t0 = time.time()
        mode = str(agg or "median").strip().lower()
        if mode not in ("median", "mean"):
            raise ValueError(f"Unsupported ROI pixel aggregation '{agg}'. Use 'median' or 'mean'.")

        print(f"\n--- Quantifying Overlapping Aligned Image ({mode}): {os.path.basename(image_path)} ---")
        if not os.path.exists(image_path):
            print(f"[Warning] Image not found: {image_path}, skipping.")
            return df

        roi_res = resolve_roi_resolution(df, default_resolution=self.default_resolution)
        resolved_dilation_px = compute_dilation_pixels(dilation_um, resolution=roi_res, fallback_px=dilation_px)

        with tifffile.TiffFile(image_path) as tif:
            num_channels = len(tif.pages)
            page0 = tif.pages[0]
            canvas_h, canvas_w = page0.shape[-2], page0.shape[-1]
            n_rois = len(df)
            roi_crops = self._get_or_build_aligned_overlapping_crops(
                df=df, canvas_h=canvas_h, canvas_w=canvas_w, dilation_px=resolved_dilation_px
            )
            channel_names = load_channel_annotations(annotations_source, num_channels)
            val_results = np.full((num_channels, n_rois), np.nan, dtype=np.float32)

            t_scan = time.time()
            for c in range(num_channels):
                img_2d = page0.asarray() if c == 0 else tif.pages[c].asarray()
                out_c = val_results[c]
                for r_i, crop_spec in enumerate(roi_crops):
                    if crop_spec is None:
                        continue
                    y0, y1, x0, x1, bmask = crop_spec
                    sub_v = img_2d[y0:y1, x0:x1][bmask]
                    pv = sub_v[(sub_v > 0) & np.isfinite(sub_v)]
                    if len(pv) > 0:
                        out_c[r_i] = float(np.median(pv) if mode == "median" else np.mean(pv, dtype=np.float64))

            print(f"  Quantified {num_channels} channels ({mode} of positive finite pixels) in {time.time() - t_scan:.2f}s")

            new_cols = {f"{prefix}{channel_names.get(c, f'Channel_{c}')}": val_results[c] for c in range(num_channels)}
            overlap_cols = [c for c in new_cols.keys() if c in df.columns]
            if overlap_cols:
                df = df.drop(columns=overlap_cols)
            df = pd.concat([df, pd.DataFrame(new_cols, index=df.index)], axis=1)

        print(f"Overlapping aligned image quantification finished in {time.time() - t0:.2f}s")
        return df

    def run_scheduled_quantification(
        self,
        df: pd.DataFrame,
        configs: List[Dict[str, Any]],
        default_agg: str = "median",
        overlapping: bool = False,
    ) -> pd.DataFrame:
        """Execute scheduled quantification across all configured aligned and unaligned value images."""
        t_all = time.time()
        print("=" * 75)
        print(f"  Starting Multi-Scale Scheduled Quantification (agg='{default_agg}', overlapping={overlapping})")
        print("=" * 75)
        print(f"Total ROIs: {len(df):,d} | Value Image Sets: {len(configs)}")

        for cfg in configs:
            img_type = str(cfg.get('type', '')).lower()
            img_path = cfg.get('image_path')
            annots = cfg.get('annotations')
            dil_um = cfg.get('dilation_um')
            dil_px = cfg.get('dilation_px')
            prefix = cfg.get('prefix', '')
            cfg_agg = str(cfg.get('agg', default_agg))

            if img_type == 'unaligned':
                use_inv = cfg.get('use_inverse', cfg.get('reverse_transform', True))
                df = self.quantify_unaligned_image(
                    df=df,
                    image_path=img_path,
                    transform_json=cfg.get('transform_json'),
                    annotations_source=annots,
                    dilation_um=dil_um,
                    dilation_px=dil_px,
                    prefix=prefix,
                    use_inverse=use_inv,
                    agg=cfg_agg,
                )
            elif img_type == 'aligned':
                aligned_fn = self.quantify_aligned_overlapping if overlapping else self.quantify_aligned_image
                df = aligned_fn(
                    df=df,
                    image_path=img_path,
                    annotations_source=annots,
                    dilation_um=dil_um,
                    dilation_px=dil_px,
                    prefix=prefix,
                    agg=cfg_agg,
                )
            else:
                print(f"[Warning] Unrecognized config type '{img_type}' for '{cfg.get('name')}', skipping.")

        print("=" * 75)
        print(f"All Quantifications Complete in {time.time() - t_all:.2f}s! Total Columns: {len(df.columns)}")
        print("=" * 75)
        return df


# ==============================================================================
# 4. MULTI-SAMPLE PATH RESOLUTION & PIPELINE RUNNER
# ==============================================================================

def _resolve_path_template(
    template: Optional[Union[str, Dict]],
    sample_dir: Path,
    sample_id: str
) -> Optional[Union[str, Dict]]:
    """
    Format a path template with `{sample_dir}`, `{sample_id}`, and `{core_id}` placeholders,
    and resolve any glob wildcards (`*`) to the first matching file on disk.
    """
    if template is None or isinstance(template, dict):
        return template

    core_id = sample_id.split('-', 1)[-1] if '-' in sample_id else sample_id
    formatted = str(template).format(
        sample_dir=str(sample_dir),
        sample_id=sample_id,
        core_id=core_id
    )
    if any(ch in formatted for ch in ('*', '?', '[')):
        matches = sorted(glob.glob(formatted))
        return matches[0] if matches else formatted
    return formatted


def resolve_sample_val_configs(
    sample_dir: Path,
    val_configs: List[Dict[str, Any]] = VAL_CONFIGS
) -> List[Dict[str, Any]]:
    """
    Instantiate `VAL_CONFIGS` for a specific sample directory by resolving path templates
    and wildcards for `image_path`, `annotations`, and `transform_json`.
    """
    sample_id = sample_dir.name
    resolved_list: List[Dict[str, Any]] = []
    for cfg in val_configs:
        c_copy = dict(cfg)
        c_copy['image_path'] = _resolve_path_template(cfg.get('image_path'), sample_dir, sample_id)
        c_copy['annotations'] = _resolve_path_template(cfg.get('annotations'), sample_dir, sample_id)
        c_copy['transform_json'] = _resolve_path_template(cfg.get('transform_json'), sample_dir, sample_id)
        resolved_list.append(c_copy)
    return resolved_list


def robust_normalize_roi_medians_per_sample(
    df: pd.DataFrame,
    feature_cols: List[str],
    sample_col: str = "Sample_ID",
    skip_cols: Optional[List[str]] = None,
    mask_s24_redox: bool = True,
) -> pd.DataFrame:
    """
    Robust-normalize ROI median measurements per biological sample across non-NaN ROI instances:
        normed = (x - median_sample(x)) / IQR_sample(x)

    Physical/dimensionless columns listed in ``skip_cols`` (e.g. ``Collagen_Thickness``,
    ``Collagen_Coherence``) are preserved untouched in their physical units.
    """
    skip_set = set(skip_cols or [])
    target_cols = [c for c in feature_cols if c in df.columns and c not in skip_set]
    df_out = df.copy()
    if not target_cols:
        return df_out

    if mask_s24_redox and "Redox" in df_out.columns and sample_col in df_out.columns:
        s24_mask = df_out[sample_col].astype(str).str.contains("S24", na=False)
        if s24_mask.any():
            df_out.loc[s24_mask, "Redox"] = np.nan

    df_out[target_cols] = df_out[target_cols].astype(np.float64)
    if sample_col in df_out.columns:
        group_indices = df_out.groupby(sample_col, observed=True).groups.items()
    else:
        group_indices = [("ALL", df_out.index)]

    for _, sub_idx in group_indices:
        sub_vals = df_out.loc[sub_idx, target_cols]
        # Exclude non-finite values; pandas median/quantile skip NaNs automatically
        sub_vals = sub_vals.where(np.isfinite(sub_vals))
        med = sub_vals.median(skipna=True)
        q75 = sub_vals.quantile(0.75)
        q25 = sub_vals.quantile(0.25)
        iqr = (q75 - q25).replace(0.0, np.nan)
        df_out.loc[sub_idx, target_cols] = (sub_vals - med) / iqr

    return df_out


def run_multi_sample_pipeline(
    config: Dict[str, Any] = CONFIG,
    val_configs: List[Dict[str, Any]] = VAL_CONFIGS
) -> pd.DataFrame:
    """
    Process one or more sample directories under `config['base_dir']`, quantify all
    configured value images per sample, and concatenate the results into a single
    Parquet dataset.
    """
    t_start = time.time()
    base_dir = Path(config['base_dir'])
    roi_pattern = config.get('roi_file_pattern', "{sample_id}_rois-FIB-DN-ftu-glom-all.parquet")
    out_dir = Path(config.get('output_dir') or base_dir)
    out_filename = config.get('output_filename', "rois-FIB-DN-ftu-glom-all.parquet")
    if not out_filename.endswith('.parquet'):
        out_filename = f"{os.path.splitext(out_filename)[0]}.parquet"

    default_res = float(config.get('pixel_size_um') or 1.0)
    export_csv = bool(config.get('export_csv', False))
    os.makedirs(out_dir, exist_ok=True)

    # Discover target sample directories
    configured_samples = config.get('samples')
    if configured_samples:
        sample_dirs = [base_dir / s for s in configured_samples if (base_dir / s).is_dir()]
    else:
        sample_dirs = [d for d in sorted(base_dir.iterdir()) if d.is_dir()]

    quantifier = GeometryQuantifier(default_resolution=default_res)
    sample_dfs: List[pd.DataFrame] = []

    print("=" * 80)
    print("  Multi-Sample ROI Quantification & Concatenation Pipeline")
    print("=" * 80)
    print(f"Base Directory:     {base_dir}")
    print(f"ROI File Pattern:   {roi_pattern}")
    print(f"Output Parquet:     {out_dir / out_filename}")
    print(f"Default Resolution: {default_res:g}")
    print("=" * 80)

    for sample_dir in sample_dirs:
        sample_id = sample_dir.name
        roi_path_str = _resolve_path_template(str(sample_dir / roi_pattern), sample_dir, sample_id)
        if not roi_path_str or not os.path.exists(roi_path_str):
            continue

        print(f"\n>>> Processing Sample: {sample_id} <<<")
        print(f"Loading ROIs from: {roi_path_str}")
        df_sample = pd.read_parquet(roi_path_str)

        if 'Sample_ID' not in df_sample.columns:
            df_sample['Sample_ID'] = sample_id
        if sample_id in METADATA and 'condition' in METADATA[sample_id]:
            df_sample['condition'] = METADATA[sample_id]['condition']

        roi_agg = str(config.get('roi_pixel_agg', 'median'))
        overlapping = bool(config.get('overlapping', False))
        pre_cols = set(df_sample.columns)
        sample_val_configs = resolve_sample_val_configs(sample_dir, val_configs=val_configs)
        df_quant = quantifier.run_scheduled_quantification(
            df_sample, sample_val_configs, default_agg=roi_agg, overlapping=overlapping
        )
        quantifier.clear_cache()

        if config.get('save_per_sample_parquet', True):
            roi_stem = os.path.splitext(os.path.basename(roi_path_str))[0]
            per_sample_out = out_dir / f"{roi_stem}_quantified.parquet"
            df_quant.to_parquet(per_sample_out, index=False)
            print(f"Saved per-sample Parquet: {per_sample_out}")
            if export_csv:
                df_quant.to_csv(out_dir / f"{roi_stem}_quantified.csv", index=False)

        sample_dfs.append(df_quant)

    if not sample_dfs:
        raise FileNotFoundError(f"No sample ROI files matching '{roi_pattern}' found in {base_dir}")

    df_combined = pd.concat(sample_dfs, ignore_index=True)
    master_out_path = out_dir / out_filename
    df_combined.to_parquet(master_out_path, index=False)
    if export_csv:
        df_combined.to_csv(out_dir / f"{os.path.splitext(out_filename)[0]}.csv", index=False)

    if config.get('robust_normalize_per_sample', True):
        quant_cols = [c for c in df_combined.columns if c not in pre_cols and pd.api.types.is_numeric_dtype(df_combined[c])]
        skip_norm = list(config.get('skip_robust_norm_cols', ['Collagen_Thickness', 'Collagen_Coherence']))
        df_processed = robust_normalize_roi_medians_per_sample(
            df_combined,
            feature_cols=quant_cols,
            sample_col='Sample_ID',
            skip_cols=skip_norm,
            mask_s24_redox=True,
        )
        proc_stem = os.path.splitext(out_filename)[0]
        proc_out_path = out_dir / f"{proc_stem}_processed.parquet"
        df_processed.to_parquet(proc_out_path, index=False)
        if export_csv:
            df_processed.to_csv(out_dir / f"{proc_stem}_processed.csv", index=False)
        print(f"  Processed (robust-normalized) Parquet saved: {proc_out_path}")

    print("\n" + "=" * 80)
    print(f"Multi-Sample Pipeline Complete in {time.time() - t_start:.2f}s!")
    print(f"  Samples processed:    {len(sample_dfs)} ({[df['Sample_ID'].iloc[0] for df in sample_dfs]})")
    print(f"  Combined table shape: {df_combined.shape[0]:,d} rows x {df_combined.shape[1]} columns")
    print(f"  Master Parquet saved: {master_out_path}")
    print("=" * 80)
    return df_combined


def main():
    run_multi_sample_pipeline(CONFIG, VAL_CONFIGS)


if __name__ == "__main__":
    main()
