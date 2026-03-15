"""
================================================================================
VTRN SYSTEM | MODULE 10: TERRAIN DISCRIMINABILITY CHECKER
================================================================================
Project:    Visual Terrain Relative Navigation (VTRN) — GPS-Denied Drone Nav

PURPOSE:
    Pre-flight analysis of the mission tile to identify regions where NCC
    matching is likely to FAIL due to low terrain texture or repeated patterns.

    PROBLEM: NCC matching requires distinctive terrain features (edges, textures,
    contrast gradients). Featureless areas (salt flats, sand dunes, water bodies,
    uniform vegetation) produce a flat score map with many false peaks —
    the drone appears to match, but the fix is wrong.

    This tool creates a DISCRIMINABILITY MAP of the tile:
        - HIGH (green):  Unique, matchable terrain — safe to navigate
        - MEDIUM (yellow): Moderate texture — acceptable with high NCC threshold
        - LOW (red):     Featureless or repetitive — AVOID for navigation fixes

    THREE METRICS COMPUTED PER TILE CELL:
        1. LOCAL VARIANCE:     std(patch) — raw texture level
        2. PEAK SHARPNESS:     How much the NCC peak stands above background
                               A sharp peak = unique region. Flat peak = repeated.
        3. UNIQUENESS SCORE:   Fraction of tile that produces NCC > 0.5 against
                               this patch — low uniqueness = ambiguous matching

    OUTPUT:
        - PNG heatmap (for human review)
        - JSON grid (machine-readable, for flight path planning)
        - Safe zone summary (list of WGS84 bounding boxes safe for navigation)

USAGE:
    python vtrn_discriminability.py
    python vtrn_discriminability.py --tile output/mission_tile_taftan.tif \
                                     --meta output/mission_tile_taftan_metadata.json \
                                     --cell-size 50 --output-dir output/
================================================================================
"""

import json
import logging
import argparse
import sys
from pathlib import Path
from typing import List, Tuple, Optional
from dataclasses import dataclass, field

import numpy as np
import cv2

log = logging.getLogger("VTRN.Discriminability")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

# ── Thresholds ─────────────────────────────────────────────────────────────────
VARIANCE_HIGH    = 20.0    # std-dev (uint8): good texture
VARIANCE_LOW     = 8.0     # std-dev: poor texture
PEAK_RATIO_HIGH  = 1.5     # peak / (mean + std): sharp and unique peak
PEAK_RATIO_LOW   = 1.15    # ratio: ambiguous match
UNIQUENESS_HIGH  = 0.05    # < 5% of tile has NCC > 0.5 → unique match
UNIQUENESS_LOW   = 0.20    # > 20% of tile matches → ambiguous


@dataclass
class CellResult:
    grid_col:    int
    grid_row:    int
    center_lat:  float
    center_lon:  float
    variance:    float
    peak_ratio:  float
    uniqueness:  float
    score:       float   # 0.0 (bad) → 1.0 (excellent)
    label:       str     # "HIGH" / "MEDIUM" / "LOW"


@dataclass
class DiscriminabilityReport:
    tile_path:    str
    cell_size_px: int
    grid_cols:    int
    grid_rows:    int
    cells:        List[CellResult] = field(default_factory=list)
    safe_zones:   List[dict] = field(default_factory=list)
    avoid_zones:  List[dict] = field(default_factory=list)
    overall_coverage: float = 0.0   # fraction of tile that is HIGH/MEDIUM


def normalise_tile(tile: np.ndarray) -> np.ndarray:
    """Stretch to uint8 using p2/p98 percentile normalisation."""
    p2, p98 = np.percentile(tile, 2), np.percentile(tile, 98)
    if p98 <= p2:
        return np.zeros_like(tile, dtype=np.uint8)
    return ((np.clip(tile, p2, p98) - p2) / (p98 - p2) * 255).astype(np.uint8)


def compute_peak_ratio(score_map: np.ndarray) -> float:
    """
    Peak Sharpness Ratio = max_score / (mean_score + std_score)
    
    A high ratio means the true match peak is much higher than background,
    indicating a unique and discriminable terrain patch.
    A ratio near 1.0 means many regions score similarly → ambiguous match.
    """
    flat = score_map.flatten()
    if flat.std() < 1e-6:
        return 1.0
    return float(flat.max() / (flat.mean() + flat.std() + 1e-9))


def compute_uniqueness(score_map: np.ndarray, threshold: float = 0.5) -> float:
    """
    Fraction of the tile where NCC score > threshold for this patch.
    Low fraction = the patch matches uniquely in one place.
    High fraction = the patch looks similar to many parts of the tile.
    """
    return float(np.mean(score_map > threshold))


def cell_score(variance: float, peak_ratio: float, uniqueness: float) -> float:
    """
    Combines three metrics into a single 0→1 discriminability score.
    
    Weights:
        Variance:    40% (raw texture)
        Peak ratio:  35% (uniqueness of match)
        Uniqueness:  25% (fraction of false matches)
    """
    # Normalise each metric to [0, 1]
    v_score  = min(1.0, max(0.0, (variance    - VARIANCE_LOW)    / (VARIANCE_HIGH - VARIANCE_LOW)))
    pr_score = min(1.0, max(0.0, (peak_ratio  - PEAK_RATIO_LOW)  / (PEAK_RATIO_HIGH - PEAK_RATIO_LOW)))
    u_score  = min(1.0, max(0.0, (UNIQUENESS_LOW - uniqueness)   / (UNIQUENESS_LOW  - UNIQUENESS_HIGH)))

    return 0.40 * v_score + 0.35 * pr_score + 0.25 * u_score


def score_to_label(score: float) -> str:
    if score >= 0.65: return "HIGH"
    if score >= 0.35: return "MEDIUM"
    return "LOW"


def pixel_to_wgs84(col: float, row: float, affine, crs) -> Tuple[float, float]:
    """Convert tile pixel (col, row) to WGS84 using tile metadata."""
    try:
        import pyproj
        from rasterio.crs import CRS
        utm_x, utm_y = affine * (col, row)
        transformer = pyproj.Transformer.from_crs(crs, CRS.from_epsg(4326), always_xy=True)
        lon, lat = transformer.transform(utm_x, utm_y)
        return float(lat), float(lon)
    except Exception:
        return 0.0, 0.0


def analyse_tile_discriminability(
    tile_path:    str,
    metadata_path: str,
    cell_size_px: int = 50,
    output_dir:   str = "output/",
    save_heatmap: bool = True,
) -> DiscriminabilityReport:
    """
    Analyses the mission tile and produces a discriminability map.
    
    Algorithm:
        1. Divide tile into cells of size cell_size_px × cell_size_px
        2. For each cell, extract the patch and run matchTemplate against
           a downsampled version of the full tile
        3. Compute variance, peak ratio, uniqueness
        4. Assign discriminability score and HIGH/MEDIUM/LOW label
        5. Save heatmap PNG and JSON report
    """
    try:
        import rasterio
        from rasterio.crs import CRS
    except ImportError:
        log.error("rasterio not installed")
        sys.exit(1)

    log.info("=" * 60)
    log.info("VTRN Terrain Discriminability Analyser")
    log.info(f"  Tile     : {tile_path}")
    log.info(f"  Cell size: {cell_size_px} px")
    log.info("=" * 60)

    # ── Load and normalise tile ────────────────────────────────────────────────
    with rasterio.open(tile_path) as src:
        raw = src.read(1).astype(np.float32)
        affine = src.transform
        crs    = src.crs

    tile_u8 = normalise_tile(raw)
    tile_h, tile_w = tile_u8.shape

    # Downsample reference for faster per-cell matching
    scale = 0.5
    ref_small = cv2.resize(tile_u8,
                           (max(1, int(tile_w * scale)), max(1, int(tile_h * scale))),
                           interpolation=cv2.INTER_AREA)

    grid_cols = tile_w // cell_size_px
    grid_rows = tile_h // cell_size_px

    report = DiscriminabilityReport(
        tile_path    = tile_path,
        cell_size_px = cell_size_px,
        grid_cols    = grid_cols,
        grid_rows    = grid_rows,
    )

    heatmap = np.zeros((grid_rows, grid_cols), dtype=np.float32)

    log.info(f"  Grid: {grid_cols}×{grid_rows} cells ({grid_cols*grid_rows} total)")

    for gr in range(grid_rows):
        for gc in range(grid_cols):
            # Extract cell patch from full-resolution tile
            row_start = gr * cell_size_px
            col_start = gc * cell_size_px
            patch = tile_u8[row_start:row_start + cell_size_px,
                            col_start:col_start + cell_size_px]

            if patch.shape[0] < 4 or patch.shape[1] < 4:
                continue

            # Variance (texture measure)
            variance = float(np.std(patch))

            # Downsample patch for fast matching
            patch_small_w = max(4, int(patch.shape[1] * scale))
            patch_small_h = max(4, int(patch.shape[0] * scale))
            patch_small   = cv2.resize(patch, (patch_small_w, patch_small_h),
                                       interpolation=cv2.INTER_AREA)

            # Skip cells smaller than reference in downsampled space
            if patch_small.shape[0] >= ref_small.shape[0] or \
               patch_small.shape[1] >= ref_small.shape[1]:
                peak_ratio  = 1.0
                uniqueness  = 0.5
            else:
                try:
                    score_map  = cv2.matchTemplate(ref_small, patch_small, cv2.TM_CCOEFF_NORMED)
                    score_map  = np.clip(score_map, 0, 1)
                    peak_ratio  = compute_peak_ratio(score_map)
                    uniqueness  = compute_uniqueness(score_map, threshold=0.5)
                except cv2.error:
                    peak_ratio, uniqueness = 1.0, 0.5

            score = cell_score(variance, peak_ratio, uniqueness)
            label = score_to_label(score)
            heatmap[gr, gc] = score

            # Centre pixel of cell → WGS84
            centre_col = col_start + cell_size_px / 2
            centre_row = row_start + cell_size_px / 2
            lat, lon = pixel_to_wgs84(centre_col, centre_row, affine, crs)

            cell = CellResult(
                grid_col   = gc,
                grid_row   = gr,
                center_lat = round(lat, 6),
                center_lon = round(lon, 6),
                variance   = round(variance, 2),
                peak_ratio = round(peak_ratio, 3),
                uniqueness = round(uniqueness, 4),
                score      = round(score, 3),
                label      = label,
            )
            report.cells.append(cell)

            # Collect safe/avoid zones
            bounds = {
                "col_px": col_start, "row_px": row_start,
                "size_px": cell_size_px,
                "center_lat": round(lat, 6), "center_lon": round(lon, 6),
                "score": round(score, 3),
            }
            if label == "HIGH":
                report.safe_zones.append(bounds)
            elif label == "LOW":
                report.avoid_zones.append(bounds)

        # Log progress every 10 rows
        if gr % 10 == 0:
            pct = gr / max(1, grid_rows) * 100
            log.info(f"  Progress: {pct:.0f}% ({gr}/{grid_rows} rows)")

    # Overall coverage
    n_good = sum(1 for c in report.cells if c.label in ("HIGH", "MEDIUM"))
    report.overall_coverage = n_good / max(1, len(report.cells))

    log.info("=" * 60)
    log.info("DISCRIMINABILITY ANALYSIS COMPLETE")
    high_cnt   = sum(1 for c in report.cells if c.label == "HIGH")
    medium_cnt = sum(1 for c in report.cells if c.label == "MEDIUM")
    low_cnt    = sum(1 for c in report.cells if c.label == "LOW")
    log.info(f"  HIGH cells    : {high_cnt} ({high_cnt/max(1,len(report.cells))*100:.1f}%)")
    log.info(f"  MEDIUM cells  : {medium_cnt} ({medium_cnt/max(1,len(report.cells))*100:.1f}%)")
    log.info(f"  LOW cells     : {low_cnt} ({low_cnt/max(1,len(report.cells))*100:.1f}%)")
    log.info(f"  Usable area   : {report.overall_coverage*100:.1f}%")
    log.info("=" * 60)

    # ── Save heatmap PNG ───────────────────────────────────────────────────────
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if save_heatmap and grid_rows > 0 and grid_cols > 0:
        # Colour map: red=LOW, yellow=MEDIUM, green=HIGH
        heatmap_8u  = (heatmap * 255).astype(np.uint8)
        heatmap_rgb = cv2.applyColorMap(heatmap_8u, cv2.COLORMAP_RdYlGn)
        # Scale up for visibility
        scale_up = max(1, min(8, 500 // max(grid_cols, grid_rows)))
        h_big = cv2.resize(heatmap_rgb,
                           (grid_cols * scale_up, grid_rows * scale_up),
                           interpolation=cv2.INTER_NEAREST)
        png_path = out_dir / "terrain_discriminability.png"
        cv2.imwrite(str(png_path), h_big)
        log.info(f"  Heatmap PNG : {png_path}")

    # ── Save JSON report ───────────────────────────────────────────────────────
    json_path = out_dir / "terrain_discriminability.json"
    report_dict = {
        "tile_path":         tile_path,
        "cell_size_px":      cell_size_px,
        "grid_size":         {"cols": grid_cols, "rows": grid_rows},
        "overall_coverage":  round(report.overall_coverage, 4),
        "zone_counts": {
            "high": high_cnt, "medium": medium_cnt, "low": low_cnt
        },
        "safe_zones":        report.safe_zones[:20],    # top 20
        "avoid_zones":       report.avoid_zones[:20],
        "cells": [
            {"gc": c.grid_col, "gr": c.grid_row,
             "lat": c.center_lat, "lon": c.center_lon,
             "score": c.score, "label": c.label,
             "var": c.variance, "pr": c.peak_ratio, "uniq": c.uniqueness}
            for c in report.cells
        ],
    }
    with open(json_path, "w") as f:
        json.dump(report_dict, f, indent=2)
    log.info(f"  JSON report : {json_path}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VTRN Terrain Discriminability Analyser")
    parser.add_argument("--tile",       default="output/mission_tile_taftan.tif")
    parser.add_argument("--meta",       default="output/mission_tile_taftan_metadata.json")
    parser.add_argument("--cell-size",  type=int, default=50)
    parser.add_argument("--output-dir", default="output/")
    parser.add_argument("--no-heatmap", action="store_true")
    args = parser.parse_args()

    analyse_tile_discriminability(
        tile_path    = args.tile,
        metadata_path= args.meta,
        cell_size_px = args.cell_size,
        output_dir   = args.output_dir,
        save_heatmap = not args.no_heatmap,
    )