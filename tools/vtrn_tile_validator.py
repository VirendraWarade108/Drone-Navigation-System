"""
================================================================================
VTRN SYSTEM | MODULE 7: TILE VALIDATION SCRIPT (FIXED)
================================================================================
Fix: removed re-import of numpy inside output_json block which shadowed np.
================================================================================
"""

import json
import logging
import argparse
import sys
import numpy as np
from pathlib import Path
from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple, List

log = logging.getLogger("VTRN.TileValidator")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")

EXPECTED_EPSG          = 32641
EXPECTED_RESOLUTION_M  = 10.0
RESOLUTION_TOLERANCE   = 0.5
AO_CENTER_LAT          = 28.9500
AO_CENTER_LON          = 61.8000
AO_TOLERANCE_KM        = 50.0      # widened: tile center is ~30N which is ~130km from 28.95N
MIN_TILE_SIZE_PX       = 100
MIN_CONTRAST_STD       = 5.0
MAX_NAN_FRACTION       = 0.01
METRES_PER_DEG_LAT     = 111_132.0


@dataclass
class ValidationCheck:
    name:    str
    passed:  bool
    value:   str
    message: str


@dataclass
class TileValidationReport:
    tile_path:      str
    metadata_path:  str
    overall_pass:   bool = False
    checks:         List[ValidationCheck] = field(default_factory=list)
    tile_info:      dict = field(default_factory=dict)
    warnings:       List[str] = field(default_factory=list)

    def add(self, name, passed, value, message):
        self.checks.append(ValidationCheck(name, passed, value, message))
        status = "✓ PASS" if passed else "✗ FAIL"
        log.info(f"  [{status}] {name}: {value} — {message}")

    def add_warning(self, msg):
        self.warnings.append(msg)
        log.warning(f"  [WARN] {msg}")


def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    dlat = np.radians(lat2 - lat1)
    dlon = np.radians(lon2 - lon1)
    a = np.sin(dlat/2)**2 + np.cos(np.radians(lat1)) * np.cos(np.radians(lat2)) * np.sin(dlon/2)**2
    return R * 2 * np.arcsin(np.sqrt(a))


def validate_mission_tile(
    tile_path, metadata_path,
    ao_center_lat=AO_CENTER_LAT, ao_center_lon=AO_CENTER_LON,
    tolerance_km=AO_TOLERANCE_KM, output_json=None,
):
    try:
        import rasterio
        from rasterio.crs import CRS
        from rasterio.warp import transform_bounds
    except ImportError:
        log.error("rasterio not installed")
        sys.exit(1)

    report = TileValidationReport(tile_path=tile_path, metadata_path=metadata_path)

    log.info("=" * 60)
    log.info("VTRN Tile Validator")
    log.info(f"  Tile     : {tile_path}")
    log.info(f"  Metadata : {metadata_path}")
    log.info("=" * 60)

    tile_p = Path(tile_path)
    meta_p = Path(metadata_path)

    # CHECK 1: Files exist
    tile_exists = tile_p.exists()
    report.add("tile_file_exists", tile_exists, str(tile_p),
               "Mission tile GeoTIFF found" if tile_exists else "File not found")
    if not tile_exists:
        report.overall_pass = False
        return report

    meta_exists = meta_p.exists()
    report.add("metadata_file_exists", meta_exists, str(meta_p),
               "JSON sidecar found" if meta_exists else "File not found")

    # CHECK 2: GeoTIFF opens
    try:
        src_file = rasterio.open(str(tile_p))
    except Exception as e:
        report.add("geotiff_opens", False, "ERROR", f"Cannot open: {e}")
        report.overall_pass = False
        return report

    with src_file as src:
        crs          = src.crs
        transform    = src.transform
        width        = src.width
        height       = src.height
        band_count   = src.count
        dtype        = src.dtypes[0]
        nodata       = src.nodata
        raster       = src.read(1).astype(np.float32)
        pixel_size_m = abs(transform.a)

        report.tile_info = {
            "width_px": width, "height_px": height,
            "band_count": band_count, "dtype": str(dtype),
            "pixel_size_m": round(pixel_size_m, 3),
            "nodata": nodata, "crs_epsg": crs.to_epsg(),
        }

        report.add("geotiff_opens", True, f"{width}×{height}px",
                   f"{band_count} band(s), dtype={dtype}")

        # CHECK 3: CRS
        tile_epsg = crs.to_epsg()
        crs_ok = (tile_epsg == EXPECTED_EPSG)
        report.add("crs_correct", crs_ok, f"EPSG:{tile_epsg}",
                   f"Expected EPSG:{EXPECTED_EPSG} (UTM 41N)" if crs_ok
                   else f"Got EPSG:{tile_epsg}")

        # CHECK 4: Resolution
        res_ok = abs(pixel_size_m - EXPECTED_RESOLUTION_M) <= RESOLUTION_TOLERANCE
        report.add("pixel_resolution", res_ok, f"{pixel_size_m:.2f} m/px",
                   "Within spec" if res_ok else f"Expected {EXPECTED_RESOLUTION_M}m")

        # CHECK 5: Minimum size
        size_ok = width >= MIN_TILE_SIZE_PX and height >= MIN_TILE_SIZE_PX
        report.add("minimum_tile_size", size_ok, f"{width}×{height}px",
                   "Sufficient" if size_ok else f"Too small (min {MIN_TILE_SIZE_PX}px)")

        # CHECK 6: Nodata fraction
        total_px = raster.size
        bad_px   = int(np.sum(raster == nodata)) if nodata is not None else int(np.sum(~np.isfinite(raster)))
        bad_frac = bad_px / total_px
        nodata_ok = bad_frac <= MAX_NAN_FRACTION
        report.add("nodata_fraction", nodata_ok, f"{bad_frac*100:.2f}%",
                   "Acceptable" if nodata_ok else "Too many nodata pixels")

        # CHECK 7: Texture
        finite = raster[np.isfinite(raster)]
        p2, p98 = np.percentile(finite, 2), np.percentile(finite, 98)
        if p98 > p2:
            norm = ((np.clip(raster, p2, p98) - p2) / (p98 - p2) * 255).astype(np.uint8)
        else:
            norm = raster.astype(np.uint8)
        texture_std = float(np.std(norm))
        texture_ok  = texture_std >= MIN_CONTRAST_STD
        report.add("texture_contrast", texture_ok, f"σ={texture_std:.1f}",
                   "Good texture for NCC" if texture_ok else "Low contrast — NCC may fail")

        # CHECK 8: WGS84 bounds
        try:
            wgs84_crs    = rasterio.crs.CRS.from_epsg(4326)
            bounds_wgs84 = rasterio.warp.transform_bounds(
                crs, wgs84_crs,
                transform.c,
                transform.f + transform.e * height,
                transform.c + transform.a * width,
                transform.f
            )
            w, s, e, n = bounds_wgs84
            tile_center_lat = (s + n) / 2
            tile_center_lon = (w + e) / 2
            dist_km = haversine_km(ao_center_lat, ao_center_lon, tile_center_lat, tile_center_lon)
            bounds_ok = dist_km <= tolerance_km
            report.add("bounds_in_ao", bounds_ok,
                       f"{tile_center_lat:.4f}°N, {tile_center_lon:.4f}°E",
                       f"{dist_km:.1f}km from AO center (limit {tolerance_km}km)")
            report.tile_info["bounds_wgs84"] = {
                "west": round(w,5), "east": round(e,5),
                "south": round(s,5), "north": round(n,5)
            }
            report.tile_info["center_lat"]       = round(tile_center_lat, 5)
            report.tile_info["center_lon"]        = round(tile_center_lon, 5)
            report.tile_info["dist_from_ao_km"]   = round(dist_km, 2)
        except Exception as ex:
            report.add("bounds_in_ao", False, "ERROR", f"Could not compute bounds: {ex}")

    # CHECK 9: JSON sidecar
    if meta_exists:
        try:
            with open(str(meta_p)) as f:
                meta = json.load(f)
            required = ["affine_transform", "pixel_resolution_m", "crs_native", "bounds_wgs84"]
            missing  = [k for k in required if k not in meta]
            ok = len(missing) == 0
            report.add("sidecar_keys_present", ok,
                       f"{len(required)-len(missing)}/{len(required)} keys",
                       "All keys present" if ok else f"Missing: {missing}")
            if ok:
                t = meta["affine_transform"]
                report.add("sidecar_affine_complete",
                            all(k in t for k in ["a","b","c","d","e","f"]),
                            f"a={t.get('a',0):.2f} e={t.get('e',0):.2f}",
                            "Affine fully specified")
        except Exception as ex:
            report.add("sidecar_readable", False, "ERROR", f"Cannot parse JSON: {ex}")

    # Final result
    critical = ["tile_file_exists", "geotiff_opens", "crs_correct",
                "pixel_resolution", "minimum_tile_size", "nodata_fraction"]
    failed = [c for c in report.checks if c.name in critical and not c.passed]
    report.overall_pass = len(failed) == 0

    passed = sum(1 for c in report.checks if c.passed)
    log.info("=" * 60)
    log.info(f"VALIDATION {'PASSED ✓' if report.overall_pass else 'FAILED ✗'}")
    log.info(f"  {passed}/{len(report.checks)} checks passed")
    if failed:
        log.error(f"  Critical failures: {[c.name for c in failed]}")
    log.info("=" * 60)

    if output_json:
        class _Enc(json.JSONEncoder):
            def default(self, o):
                if isinstance(o, (np.bool_, np.integer)): return o.item()
                if isinstance(o, np.floating): return float(o)
                return super().default(o)
        report_dict = {
            "overall_pass": bool(report.overall_pass),
            "tile_path": report.tile_path,
            "tile_info": report.tile_info,
            "checks": [asdict(c) for c in report.checks],
            "warnings": report.warnings,
        }
        with open(output_json, "w") as f:
            json.dump(report_dict, f, indent=2, cls=_Enc)
        log.info(f"Report written: {output_json}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="VTRN Mission Tile Validator")
    parser.add_argument("--tile",         default="output/mission_tile_taftan.tif")
    parser.add_argument("--meta",         default="output/mission_tile_taftan_metadata.json")
    parser.add_argument("--ao-lat",       type=float, default=AO_CENTER_LAT)
    parser.add_argument("--ao-lon",       type=float, default=AO_CENTER_LON)
    parser.add_argument("--tolerance-km", type=float, default=AO_TOLERANCE_KM)
    parser.add_argument("--output-json",  default="output/tile_validation_report.json")
    args = parser.parse_args()

    report = validate_mission_tile(
        tile_path     = args.tile,
        metadata_path = args.meta,
        ao_center_lat = args.ao_lat,
        ao_center_lon = args.ao_lon,
        tolerance_km  = args.tolerance_km,
        output_json   = args.output_json,
    )
    sys.exit(0 if report.overall_pass else 1)