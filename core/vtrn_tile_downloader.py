"""
VTRN Sentinel-2 Downloader — Fixed v3
Fix: CDSE redirects to download.dataspace.copernicus.eu and strips the
     Authorization header. We must catch the redirect, then re-issue the
     GET to the new URL with the token attached manually.
"""
import os, sys, shutil, logging, argparse, zipfile, subprocess
from pathlib import Path
from typing import Optional, List, Dict
import requests
from tqdm import tqdm

logging.basicConfig(level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
log = logging.getLogger("VTRN.Downloader")

CDSE_AUTH_URL   = ("https://identity.dataspace.copernicus.eu/auth/realms/CDSE"
                   "/protocol/openid-connect/token")
CDSE_SEARCH_URL = "https://catalogue.dataspace.copernicus.eu/odata/v1/Products"
BAND_FILE_SUFFIXES = {
    "B02": "_B02_10m.jp2", "B03": "_B03_10m.jp2",
    "B04": "_B04_10m.jp2", "B08": "_B08_10m.jp2",
}


def get_access_token(username, password):
    log.info("Authenticating with Copernicus Data Space...")
    try:
        resp = requests.post(CDSE_AUTH_URL, timeout=30, data={
            "client_id": "cdse-public", "grant_type": "password",
            "username": username, "password": password,
        })
        resp.raise_for_status()
        token = resp.json().get("access_token")
        if token:
            log.info("  Authentication successful.")
            return token
        log.error(f"  No token: {resp.text[:200]}")
    except Exception as e:
        log.error(f"  Auth failed: {e}")
    return None


def search_sentinel2_scenes(token, lat, lon, start_date, end_date,
                             max_cloud_pct=10.0, max_results=10):
    log.info(f"Searching Sentinel-2 L2A | {lat}N {lon}E | {start_date} to {end_date}")
    w, e, s, n = lon-.5, lon+.5, lat-.5, lat+.5
    bbox = f"POLYGON(({w} {s},{e} {s},{e} {n},{w} {n},{w} {s}))"
    f_ = " and ".join([
        "Collection/Name eq 'SENTINEL-2'",
        "Attributes/OData.CSC.StringAttribute/any(att:att/Name eq 'productType'"
        " and att/OData.CSC.StringAttribute/Value eq 'S2MSI2A')",
        f"ContentDate/Start gt {start_date}T00:00:00.000Z",
        f"ContentDate/Start lt {end_date}T23:59:59.999Z",
        f"OData.CSC.Intersects(area=geography'SRID=4326;{bbox}')",
        f"Attributes/OData.CSC.DoubleAttribute/any(att:att/Name eq 'cloudCover'"
        f" and att/OData.CSC.DoubleAttribute/Value lt {max_cloud_pct})",
    ])
    try:
        resp = requests.get(CDSE_SEARCH_URL, timeout=60,
            headers={"Authorization": f"Bearer {token}"},
            params={"$filter": f_, "$top": max_results, "$expand": "Attributes"})
        resp.raise_for_status()
        scenes = resp.json().get("value", [])
    except Exception as e:
        log.error(f"Search failed: {e}"); return []

    if not scenes:
        log.warning("No scenes found."); return []

    def cloud(s):
        for a in s.get("Attributes", []):
            if a.get("Name") == "cloudCover": return a.get("Value", 999)
        return 999

    scenes.sort(key=cloud)
    log.info(f"  Found {len(scenes)} scene(s):")
    for i, s in enumerate(scenes):
        log.info(f"  [{i+1}] {s['Name']}  cloud={cloud(s):.1f}%")
    return scenes


def download_scene(token, scene_id, scene_name, output_dir):
    """
    KEY FIX: CDSE /odata/$value redirects to download.dataspace.copernicus.eu.
    The redirect strips the Authorization header (cross-domain security).
    Solution: disable auto-redirect, grab the Location header, then
    re-issue the final GET with Authorization to the download domain.
    """
    zip_path = output_dir / f"{scene_name}.zip"
    if zip_path.exists():
        log.info(f"  Already downloaded: {zip_path.name}")
        return zip_path

    catalog_url = (f"https://catalogue.dataspace.copernicus.eu"
                   f"/odata/v1/Products({scene_id})/$value")
    log.info(f"Downloading: {scene_name[:65]}")
    auth_header = {"Authorization": f"Bearer {token}"}

    # Step 1: Follow the redirect chain manually, re-injecting the token each hop
    url = catalog_url
    for hop in range(5):
        try:
            resp = requests.get(url, headers=auth_header,
                                allow_redirects=False, timeout=30)
        except Exception as e:
            log.error(f"  Request failed (hop {hop}): {e}")
            return None

        if resp.status_code in (301, 302, 303, 307, 308):
            url = resp.headers.get("Location", "")
            log.info(f"  Redirect {hop+1} → {url[:80]}")
            continue
        elif resp.status_code == 200:
            break
        else:
            log.error(f"  HTTP {resp.status_code} at {url[:80]}")
            return None
    else:
        log.error("  Too many redirects")
        return None

    # Step 2: Stream download from the resolved URL (S3 presigned — no auth needed)
    log.info(f"  Streaming from: {url[:80]}")
    try:
        dl = requests.get(url, stream=True, timeout=600)
        dl.raise_for_status()
    except Exception as e:
        log.error(f"  Stream failed: {e}")
        return None

    total = int(dl.headers.get("content-length", 0))
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(zip_path, "wb") as f, tqdm(
            desc=scene_name[:45], total=total,
            unit="B", unit_scale=True, unit_divisor=1024) as bar:
        for chunk in dl.iter_content(65536):
            f.write(chunk)
            bar.update(len(chunk))

    size_mb = zip_path.stat().st_size / 1e6
    log.info(f"  Done: {size_mb:.1f} MB → {zip_path.name}")
    return zip_path


def extract_band_to_geotiff(zip_path, band, output_dir, keep_zip=True):
    suffix = BAND_FILE_SUFFIXES.get(band.upper())
    if not suffix:
        log.error(f"Unknown band '{band}'"); return None

    log.info(f"Extracting band {band}...")
    try:
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            jp2 = next((n for n in names if n.endswith(suffix) and "R10m" in n), None)
            if not jp2:
                jp2 = next((n for n in names if n.endswith(suffix)), None)
            if not jp2:
                log.error(f"Band {band} not found. JP2s available:")
                for n in names:
                    if ".jp2" in n.lower(): log.error(f"  {n}")
                return None
            log.info(f"  Found: {jp2}")
            extracted = output_dir / Path(jp2).name
            with zf.open(jp2) as s, open(extracted, "wb") as d:
                shutil.copyfileobj(s, d)
    except zipfile.BadZipFile as e:
        log.error(f"Bad zip (incomplete download?): {e}")
        return None

    geotiff = output_dir / f"{zip_path.stem}_{band}_10m.tif"
    if geotiff.exists():
        extracted.unlink(missing_ok=True)
        return geotiff

    log.info("  Converting JP2 → GeoTIFF (LZW)...")
    try:
        import rasterio
        with rasterio.open(str(extracted)) as src:
            profile = {**src.profile, "driver": "GTiff", "compress": "lzw",
                       "predictor": 2, "tiled": True,
                       "blockxsize": 512, "blockysize": 512}
            with rasterio.open(str(geotiff), "w", **profile) as dst:
                dst.write(src.read())
        log.info(f"  GeoTIFF: {geotiff.name} ({geotiff.stat().st_size/1e6:.1f} MB)")
    except Exception as e:
        log.error(f"  rasterio failed ({e}), trying gdal_translate...")
        r = subprocess.run(
            ["gdal_translate", "-of", "GTiff", "-co", "COMPRESS=LZW",
             str(extracted), str(geotiff)],
            capture_output=True, text=True)
        if r.returncode != 0:
            log.error(f"  gdal_translate failed: {r.stderr}")
            return None

    extracted.unlink(missing_ok=True)
    if not keep_zip:
        zip_path.unlink(missing_ok=True)
    return geotiff


def run_download_pipeline(lat, lon, start_date, end_date, band, output_dir,
                          max_cloud_pct=10.0, keep_zip=True,
                          username=None, password=None):
    log.info("=" * 60)
    log.info("VTRN Sentinel-2 Downloader")
    log.info("=" * 60)
    username = username or os.environ.get("COPERNICUS_USER")
    password = password or os.environ.get("COPERNICUS_PASS")
    if not username or not password:
        log.error("Set $env:COPERNICUS_USER and $env:COPERNICUS_PASS")
        return None

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    token = get_access_token(username, password)
    if not token: return None

    scenes = search_sentinel2_scenes(token, lat, lon, start_date, end_date, max_cloud_pct)
    if not scenes: return None

    for i, scene in enumerate(scenes):
        log.info(f"\nTrying scene {i+1}/{len(scenes)}: {scene['Name']}")
        zf = download_scene(token, scene["Id"], scene["Name"], out)
        if zf:
            tif = extract_band_to_geotiff(zf, band, out, keep_zip)
            if tif:
                log.info("=" * 60)
                log.info(f"SUCCESS: {tif}")
                log.info("Next step: python vtrn_ground_station.py")
                log.info("=" * 60)
                return tif
        log.warning(f"Scene {i+1} failed, trying next...")

    log.error("All scenes failed.")
    return None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="VTRN Sentinel-2 Downloader")
    p.add_argument("--lat",         type=float, required=True)
    p.add_argument("--lon",         type=float, required=True)
    p.add_argument("--start",       required=True)
    p.add_argument("--end",         required=True)
    p.add_argument("--band",        default="B08")
    p.add_argument("--output",      default="data/")
    p.add_argument("--cloud",       type=float, default=10.0)
    p.add_argument("--no-keep-zip", action="store_true")
    args = p.parse_args()
    r = run_download_pipeline(
        lat=args.lat, lon=args.lon,
        start_date=args.start, end_date=args.end,
        band=args.band, output_dir=args.output,
        max_cloud_pct=args.cloud, keep_zip=not args.no_keep_zip)
    sys.exit(0 if r else 1)