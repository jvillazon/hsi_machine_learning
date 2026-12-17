#!/usr/bin/env python3
"""
extract_mask_polygons.py
========================
Standalone 3D OME-TIFF binary mask -> ROI polygon Parquet/CSV extractor.

Note: `integrated_pipeline/roi_converter.py` (`from-mask` mode) also provides
high-speed multi-slice OME-TIFF mask-to-ROI conversion with GUI schema support.
"""

import os
import json
import time
import argparse
from typing import Dict, List, Optional, Any

import cv2
import numpy as np
import pandas as pd
import tifffile


# Slice index to biological cluster mapping for 3D mask extraction
MASK_DICTS: Dict[int, Dict[str, str]] = {
    20: {'slice_name': "Cluster1", 'unit': "Glomeruli | Podo, CD31", 'group': "GLOM"},
    15: {'slice_name': "Cluster2", 'unit': "PT | LRP2", 'group': "PT"},
    19: {'slice_name': "Cluster3", 'unit': "PT | AQP1, CD90", 'group': "PT"},
    16: {'slice_name': "Cluster4", 'unit': "PT | CD90", 'group': "PT"},
    9: {'slice_name': "Cluster5", 'unit': "PT | PROM1/VCAM1", 'group': "PT"},
    18: {'slice_name': "Cluster6", 'unit': "TDL | AQP1, Cyto8", 'group': "TDL"},
    26: {'slice_name': "Cluster7", 'unit': "TDL | AQP1, Cyto8", 'group': "TDL"},
    1: {'slice_name': "Cluster8", 'unit': "TAL | NaK/UMOD", 'group': "TAL"},
    0: {'slice_name': "Cluster9", 'unit': "TAL | UMOD", 'group': "TAL"},
    23: {'slice_name': "Cluster10", 'unit': "TAL | UMOD", 'group': "TAL"},
    25: {'slice_name': "Cluster11", 'unit': "DCT | SLC12a3", 'group': "DCT"},
    2: {'slice_name': "Cluster12", 'unit': "DN | Cyto8", 'group': "DN"},
    3: {'slice_name': "Cluster13", 'unit': "DN | Cyto8", 'group': "DN"},
    24: {'slice_name': "Cluster14", 'unit': "DN | Cyto8", 'group': "DN"},
    12: {'slice_name': "Cluster15", 'unit': "DN | Cyto8, Bcat", 'group': "DN"},
    21: {'slice_name': "Cluster16", 'unit': "DN | Cyto8, Bcat, Ecad", 'group': "DN"},
    17: {'slice_name': "Cluster17", 'unit': "DN | Cyto8, Ecad", 'group': "DN"},
    10: {'slice_name': "Cluster18", 'unit': "Endothelium | CD31", 'group': "VASC"},
    4: {'slice_name': "Cluster19", 'unit': "Endothelium | CD31, Podo", 'group': "VASC"},
    5: {'slice_name': "Cluster20", 'unit': "Pericytes | CD90, CD31(-)", 'group': "VASC"},
    14: {'slice_name': "Cluster21", 'unit': "VSMCs | aSMA", 'group': "VASC"},
    22: {'slice_name': "Cluster22", 'unit': "Immune | CD20", 'group': "IMMUNE"},
    8: {'slice_name': "Cluster23", 'unit': "Immune - MP | CD45, CD206", 'group': "IMMUNE"},
    11: {'slice_name': "Cluster24", 'unit': "Immune - T | CD3, CD4", 'group': "IMMUNE"},
    13: {'slice_name': "Cluster25", 'unit': "Immune - T | CD3, CD8", 'group': "IMMUNE"},
    6: {'slice_name': "Cluster26", 'unit': "Interstitial cells | IGFBP7", 'group': "INTERSTITIAL"},
    7: {'slice_name': "Cluster27", 'unit': "Undefined / Other", 'group': "OTHER"},
}


class FastMaskExtractor:
    """
    Extracts discrete ROI instances, spatial moments centroids, pixel areas,
    and simplified polygon vertices from 2D/3D OME-TIFF binary masks.
    """

    def __init__(self, min_instance_size: int = 10, approx_epsilon: float = 1.0):
        self.min_instance_size = min_instance_size
        self.approx_epsilon = approx_epsilon
        self.records: List[Dict[str, Any]] = []

    def extract_from_3d_ome(
        self,
        mask_path: str,
        cluster_dict: Optional[Dict[int, Dict[str, str]]] = None,
        sample_id: str = "Sample",
        max_slices: Optional[int] = None,
        dilation_px: int = 0,
    ) -> pd.DataFrame:
        """Extract discrete ROI instances from each slice of a 3D OME-TIFF mask."""
        t0 = time.time()
        print("=" * 75)
        print("  3D Mask Instance Extraction")
        print("=" * 75)
        print(f"Mask file:          {mask_path}")
        print(f"Sample ID:          {sample_id}")
        print(f"Min instance area:  {self.min_instance_size} px")
        if dilation_px > 0:
            print(f"Mask dilation:      {dilation_px} px (applied before contour extraction)")

        if not os.path.exists(mask_path):
            raise FileNotFoundError(f"Mask file not found: {mask_path}")

        image_name = os.path.basename(mask_path)
        cluster_dict = cluster_dict or {}
        self.records = []
        roi_counter = 0

        with tifffile.TiffFile(mask_path) as tif:
            num_slices = len(tif.pages)
            if max_slices:
                num_slices = min(num_slices, max_slices)

            page0 = tif.pages[0]
            height, width = page0.shape[-2], page0.shape[-1]
            print(f"Canvas dimensions:  {height:,} x {width:,} | Slices: {num_slices}")

            for c_idx in range(num_slices):
                t_slice = time.time()
                sl_meta = cluster_dict.get(c_idx, {})
                slice_name = sl_meta.get('slice_name', f"Cluster_{c_idx + 1}")
                unit_label = sl_meta.get('unit', slice_name)
                group_label = sl_meta.get('group', "")

                sl_arr = tif.pages[c_idx].asarray()
                bin_mask = (sl_arr > 0).astype(np.uint8)
                if int(np.count_nonzero(bin_mask)) == 0:
                    continue

                if dilation_px > 0:
                    kernel_d = cv2.getStructuringElement(
                        cv2.MORPH_ELLIPSE, (2 * dilation_px + 1, 2 * dilation_px + 1)
                    )
                    bin_mask = cv2.dilate(bin_mask, kernel_d)

                contours, _ = cv2.findContours(bin_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                slice_extracted = 0

                for cnt in contours:
                    area = cv2.contourArea(cnt)
                    if area < self.min_instance_size:
                        continue

                    approx = cv2.approxPolyDP(cnt, self.approx_epsilon, True)
                    pts = approx.reshape(-1, 2)
                    if len(pts) < 3:
                        continue

                    M = cv2.moments(cnt)
                    if M['m00'] != 0:
                        cx = float(M['m10'] / M['m00'])
                        cy = float(M['m01'] / M['m00'])
                    else:
                        cx = float(pts[:, 0].mean())
                        cy = float(pts[:, 1].mean())

                    roi_counter += 1
                    slice_extracted += 1

                    self.records.append({
                        'UID': f"{sample_id}_{slice_name}_{roi_counter}",
                        'Sample_ID': sample_id,
                        'Image_Name': image_name,
                        'ROI_instance': roi_counter,
                        'ROI_Number': roi_counter,
                        'Region_Index': '',
                        'Label': slice_name,
                        'unit': unit_label,
                        'group': group_label,
                        'grouping': group_label,
                        'Vertices_JSON': json.dumps(pts.tolist()),
                        'Centroid_X': round(cx, 2),
                        'Centroid_Y': round(cy, 2),
                        'Area_px': int(round(area)),
                        'Image_Width': int(width),
                        'Image_Height': int(height),
                        'slice_index': c_idx,
                    })

                dt = time.time() - t_slice
                print(f"  Slice {c_idx:2d} ({slice_name:12s}): {slice_extracted:6,d} ROIs extracted in {dt:.2f}s")

        df = pd.DataFrame(self.records)
        print("=" * 75)
        print(f"Extraction Complete: {len(df):,d} total ROIs in {time.time() - t0:.2f}s")
        print("=" * 75)
        return df

    def save(self, df: pd.DataFrame, out_path: str, export_csv: bool = False):
        """Save ROI table to Parquet and optionally CSV."""
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        base = os.path.splitext(out_path)[0]
        parquet_path = f"{base}.parquet"
        df.to_parquet(parquet_path, index=False)
        print(f"Saved {len(df):,d} ROIs ({len(df.columns)} cols) to:")
        print(f"  Parquet: {parquet_path}")
        if export_csv:
            csv_path = f"{base}.csv"
            df.to_csv(csv_path, index=False)
            print(f"  CSV:     {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract ROI polygon Parquet from a 2D/3D OME-TIFF mask.")
    parser.add_argument("mask_path", help="Path to input 2D/3D OME-TIFF binary mask.")
    parser.add_argument("out_path", help="Output Parquet path (without or with .parquet extension).")
    parser.add_argument("--sample-id", default="Sample", help="Sample_ID value for extracted ROIs.")
    parser.add_argument("--min-size", type=int, default=2, help="Minimum contour area in pixels.")
    parser.add_argument("--epsilon", type=float, default=0.8, help="approxPolyDP simplification epsilon.")
    parser.add_argument("--dilation-px", type=int, default=0, help="Pre-contour dilation in pixels.")
    parser.add_argument("--max-slices", type=int, default=None, help="Optional maximum number of slices to process.")
    parser.add_argument("--export-csv", action="store_true", help="Also export CSV alongside Parquet.")
    args = parser.parse_args()

    extractor = FastMaskExtractor(min_instance_size=args.min_size, approx_epsilon=args.epsilon)
    df = extractor.extract_from_3d_ome(
        mask_path=args.mask_path,
        cluster_dict=MASK_DICTS,
        sample_id=args.sample_id,
        max_slices=args.max_slices,
        dilation_px=args.dilation_px,
    )
    extractor.save(df, args.out_path, export_csv=args.export_csv)


if __name__ == "__main__":
    main()
