"""
================================================================================
VTRN SYSTEM | MODULE 1: GROUND STATION — MISSION TILE GENERATOR
================================================================================
Project:    Visual Terrain Relative Navigation (VTRN) for GPS-Denied Operations
AO:         Iran-Pakistan Border Corridor (Taftan / Mirjaveh Region)
Data:       Sentinel-2 Level-2A, 10m resolution GeoTIFF
Authority:  Indian Army Defense PoC

PURPOSE:
    This script runs on the GROUND STATION before a drone mission.
    It ingests a massive Sentinel-2 GeoTIFF and surgically extracts a 
    precisely sized "Mission Tile" — a small, geospatially-aware raster.
================================================================================
"""

import os
import sys
import json
import logging
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Tuple, Optional

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.transform import from_bounds
from rasterio.warp import transform_bounds, reproject, Resampling
from rasterio.windows import from_bounds as window_from_bounds
from rasterio.windows import Window
from rasterio.windows import transform as window_transform
import pyproj
from pyproj import Transformer

# ── Logging ──────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("VTRN.GroundStation")

# ── WGS84 constant ────────────────────────────────────────────────────────────
WGS84 = CRS.from_epsg(4326)


@dataclass
class MissionParameters:
    center_lat: float          # Mission centre latitude
    center_lon: float          # Mission centre longitude
    tile_width_km: float       # East-West extent in km
    tile_height_km: float      # North-South extent in km
    source_geotiff: str        # Path to parent GeoTIFF
    output_tile_path: str      # Output tile path
    output_metadata_path: str  # Output JSON path


def latlon_to_utm(lat: float, lon: float, utm_epsg: int) -> Tuple[float, float]:
    transformer = Transformer.from_crs(
        "EPSG:4326",
        f"EPSG:{utm_epsg}",
        always_xy=True
    )
    easting, northing = transformer.transform(lon, lat)
    return easting, northing


def generate_mission_tile(params: MissionParameters) -> bool:
    log.info("=" * 60)
    log.info("VTRN Ground Station — Mission Tile Generator")
    log.info("=" * 60)
    log.info(f"Source GeoTIFF : {params.source_geotiff}")
    log.info(f"Mission Centre : {params.center_lat:.6f}°N, {params.center_lon:.6f}°E")
    log.info(f"Tile Size      : {params.tile_width_km} km × {params.tile_height_km} km")

    # ── 1. Open source raster ─────────────────────────────────────────────────
    try:
        src_dataset = rasterio.open(params.source_geotiff)
    except Exception as e:
        log.error(f"Cannot open source GeoTIFF: {e}")
        return False

    with src_dataset as src:
        src_crs   = src.crs
        src_transform = src.transform
        src_width  = src.width
        src_height = src.height
        src_bands  = src.count
        src_dtype  = src.dtypes[0]

        log.info(f"Source CRS     : {src_crs.to_string()}")
        log.info(f"Source Size    : {src_width} × {src_height} px")
        log.info(f"Pixel Size     : {abs(src_transform.a):.1f} m × {abs(src_transform.e):.1f} m")

        # ── 2. Convert mission centre from WGS84 → source CRS ─────────────────
        try:
            src_epsg = src_crs.to_epsg()
        except Exception:
            src_epsg = None

        if src_epsg:
            centre_x, centre_y = latlon_to_utm(params.center_lat, params.center_lon, src_epsg)
        else:
            transformer = Transformer.from_crs(WGS84, src_crs, always_xy=True)
            centre_x, centre_y = transformer.transform(params.center_lon, params.center_lat)

        log.info(f"Centre (UTM)   : E={centre_x:.1f} m, N={centre_y:.1f} m")

        # ── 3. Compute UTM bounding box ────────────────────────────────────────
        half_w = (params.tile_width_km  * 1000) / 2.0
        half_h = (params.tile_height_km * 1000) / 2.0

        utm_left   = centre_x - half_w
        utm_right  = centre_x + half_w
        utm_top    = centre_y + half_h
        utm_bottom = centre_y - half_h

        # ── 4. Translate UTM bounding box → raster window ─────────────────────
        try:
            read_window = window_from_bounds(
                left=utm_left, bottom=utm_bottom, right=utm_right, top=utm_top, transform=src_transform
            )
        except Exception as e:
            log.error(f"Failed to compute read window: {e}")
            return False

        read_window = read_window.round_offsets().round_lengths()

        col_off = max(0, int(read_window.col_off))
        row_off = max(0, int(read_window.row_off))
        win_w   = min(int(read_window.width),  src_width  - col_off)
        win_h   = min(int(read_window.height), src_height - row_off)

        if win_w <= 0 or win_h <= 0:
            log.error("Computed window lies entirely outside the source raster.")
            return False

        final_window = Window(col_off, row_off, win_w, win_h)
        log.info(f"Read Window    : col={col_off}, row={row_off}, w={win_w}px, h={win_h}px")

        # ── 5. Read the windowed data ──────────────────────────────────────────
        log.info("Reading tile pixels from source raster...")
        tile_data = src.read(window=final_window)

        # ── 6. Compute the tile's own GeoTransform ────────────────────────────
        tile_transform = window_transform(final_window, src_transform)

        # ── 7. Write the mission tile GeoTIFF ─────────────────────────────────
        os.makedirs(Path(params.output_tile_path).parent, exist_ok=True)

        tile_profile = {
            "driver": "GTiff", "dtype": src_dtype, "width": win_w, "height": win_h,
            "count": src_bands, "crs": src_crs, "transform": tile_transform, "compress": "lzw"
        }

        with rasterio.open(params.output_tile_path, "w", **tile_profile) as dst:
            dst.write(tile_data)

        tile_size_mb = os.path.getsize(params.output_tile_path) / 1e6

        # ── 8. Compute WGS84 bounds ──────────────────────────────────────────
        tile_bounds_utm = (utm_left, utm_bottom, utm_right, utm_top)
        tile_bounds_wgs84 = transform_bounds(src_crs, WGS84, *tile_bounds_utm)
        w84_west, w84_south, w84_east, w84_north = tile_bounds_wgs84

        # ── 9. Write JSON sidecar metadata ────────────────────────────────────
        tile_bounds_utm = (utm_left, utm_bottom, utm_right, utm_top)
        tile_bounds_wgs84 = transform_bounds(src_crs, WGS84, *tile_bounds_utm)
        w84_west, w84_south, w84_east, w84_north = tile_bounds_wgs84

        metadata = {
            "vtrn_version": "1.0.0", 
            "classification": "RESTRICTED",
            "mission_centre_wgs84": {"latitude": params.center_lat, "longitude": params.center_lon},
            "tile_dimensions_km": {"width": params.tile_width_km, "height": params.tile_height_km},
            "pixel_resolution_m": abs(src_transform.a),
            "crs_native": src_crs.to_wkt(),  # <--- THIS IS THE MISSING KEY
            "affine_transform": {
                "a": tile_transform.a, 
                "b": 0.0, 
                "c": tile_transform.c, 
                "d": 0.0, 
                "e": tile_transform.e, 
                "f": tile_transform.f
            },
            "bounds_wgs84": {
                "west": w84_west,
                "east": w84_east,
                "south": w84_south,
                "north": w84_north
            }
        }

        with open(params.output_metadata_path, "w") as f:
            json.dump(metadata, f, indent=2)

    log.info("=" * 60)
    log.info("MISSION TILE GENERATION COMPLETE")
    log.info(f" Tile  : {params.output_tile_path} ({tile_size_mb:.2f} MB)")
    log.info("=" * 60)
    return True


if __name__ == "__main__":
    SOURCE_PATH = "data/S2A_MSIL2A_20231015_B08_10m.tif"

    if os.path.exists(SOURCE_PATH):
        with rasterio.open(SOURCE_PATH) as checker:
            # We get the center in the NATIVE coordinates of the file
            cx, cy = checker.width // 2, checker.height // 2
            # Use checker.xy but keep them in the native CRS
            centre_utm_x, centre_utm_y = checker.xy(cy, cx)
            
            # Now we convert those UTM back to Lat/Lon ONLY for the display/metadata
            transformer_back = Transformer.from_crs(checker.crs, WGS84, always_xy=True)
            actual_lon, actual_lat = transformer_back.transform(centre_utm_x, centre_utm_y)
            
            log.info(f"[*] Auto-detected image center: {actual_lat:.5f}N, {actual_lon:.5f}E")
    else:
        actual_lat, actual_lon = 28.9500, 61.8000
        log.warning("File not found!")

    mission = MissionParameters(
        center_lat     = actual_lat, 
        center_lon     = actual_lon,
        tile_width_km  = 10.0,
        tile_height_km = 10.0,
        source_geotiff = SOURCE_PATH,
        output_tile_path     = "output/mission_tile_taftan.tif",
        output_metadata_path = "output/mission_tile_taftan_metadata.json",
    )

    generate_mission_tile(mission)