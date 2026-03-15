"""
vtrn_tile_server.py
===================
Converts your Sentinel-2 GeoTIFF (S2A_MSIL2A_20231015_B08_10m.tif) into
web map tiles AND serves them to the dashboard via HTTP.

TWO things this script does:
  1. On startup: converts your .tif to PNG tiles in /tiles/ folder
  2. While running: serves tiles + live JSONL data to the browser

Usage
-----
    python vtrn_tile_server.py

Then open vtrn_map_demo.html in your browser.

Requirements
------------
    pip install rasterio numpy pillow --break-system-packages
    (opencv-python already installed from before)
"""

import json, glob, os, time, threading, math, struct
from http.server import HTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from io import BytesIO

BASE = Path(__file__).parent
TILE_FILE = BASE / "output" / "S2A_MSIL2A_20231015_B08_10m.tif"
TILE_DIR  = BASE / "tiles"
LOGS      = BASE / "logs"
OUT       = BASE / "output"

# ── TILE GENERATION ──────────────────────────────────────────────────────────

def generate_tiles():
    """Convert GeoTIFF to web map PNG tiles at zoom levels 13-16."""
    try:
        import rasterio
        from rasterio.warp import calculate_default_transform, reproject, Resampling
        import numpy as np
        from PIL import Image
    except ImportError as e:
        print(f"  [ERROR] Missing package: {e}")
        print("  Run: pip install rasterio numpy pillow")
        return False

    if not TILE_FILE.exists():
        print(f"  [WARN] Tile file not found: {TILE_FILE}")
        print("  Skipping tile generation — using bounding box only.")
        return False

    print(f"  [TILE] Reading: {TILE_FILE.name}")

    with rasterio.open(TILE_FILE) as src:
        print(f"  [TILE] CRS: {src.crs}")
        print(f"  [TILE] Size: {src.width} × {src.height}")
        print(f"  [TILE] Bands: {src.count}")

        # Reproject to WGS84 if needed
        from rasterio.crs import CRS
        wgs84 = CRS.from_epsg(4326)

        if src.crs.to_epsg() != 4326:
            print("  [TILE] Reprojecting to WGS84…")
            transform, width, height = calculate_default_transform(
                src.crs, wgs84, src.width, src.height, *src.bounds)
            kwargs = src.meta.copy()
            kwargs.update({'crs': wgs84, 'transform': transform, 'width': width, 'height': height})

            from rasterio.io import MemoryFile
            with MemoryFile() as memfile:
                with memfile.open(**kwargs) as dst:
                    for i in range(1, src.count + 1):
                        reproject(source=rasterio.band(src, i),
                                  destination=rasterio.band(dst, i),
                                  src_transform=src.transform,
                                  src_crs=src.crs,
                                  dst_transform=transform,
                                  dst_crs=wgs84,
                                  resampling=Resampling.bilinear)
                with memfile.open() as reproj:
                    data = reproj.read(1).astype(np.float32)
                    bounds = reproj.bounds
        else:
            data   = src.read(1).astype(np.float32)
            bounds = src.bounds

    # Get WGS84 bounds
    lat_min, lat_max = bounds.bottom, bounds.top
    lon_min, lon_max = bounds.left,   bounds.right
    print(f"  [TILE] WGS84 bounds: {lat_min:.4f}–{lat_max:.4f}°N  {lon_min:.4f}–{lon_max:.4f}°E")

    # Save metadata
    meta = {
        "lat_min": lat_min, "lat_max": lat_max,
        "lon_min": lon_min, "lon_max": lon_max,
        "centre_lat": (lat_min + lat_max) / 2,
        "centre_lon": (lon_min + lon_max) / 2,
        "width_px":  int(data.shape[1]),
        "height_px": int(data.shape[0]),
    }
    with open(OUT / "tile_web_meta.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"  [TILE] Metadata saved → output/tile_web_meta.json")

    # Normalise to 0–255 (percentile stretch for better contrast)
    p2, p98 = np.percentile(data[data > 0], [2, 98])
    data_norm = np.clip((data - p2) / (p98 - p2) * 255, 0, 255).astype(np.uint8)
    print(f"  [TILE] Stretch: p2={p2:.0f}  p98={p98:.0f}")

    # Apply colourmap (false-colour NIR — darker = vegetation, lighter = bare soil/rock)
    # NIR band: brighter = higher reflectance (rocky/dry terrain in Taftan)
    H_px, W_px = data_norm.shape
    rgb = np.zeros((H_px, W_px, 3), dtype=np.uint8)

    # Colourmap: dark olive for low values (vegetation), tan for mid, pale yellow for high (rocky)
    v = data_norm.astype(np.float32) / 255.0
    rgb[:,:,0] = (50  + v * 170).astype(np.uint8)   # R: 50 → 220
    rgb[:,:,1] = (55  + v * 140).astype(np.uint8)   # G: 55 → 195
    rgb[:,:,2] = (20  + v *  80).astype(np.uint8)   # B: 20 → 100
    # Mask nodata
    rgb[data == 0] = [8, 12, 6]

    # Save overview image
    img_full = Image.fromarray(rgb)
    img_full.save(str(OUT / "tile_overview.png"))
    print(f"  [TILE] Overview saved → output/tile_overview.png")

    # Generate XYZ tiles for zoom levels 13, 14, 15
    def ll_to_tile(lat, lon, zoom):
        lat_r = math.radians(lat)
        n = 2 ** zoom
        x = int((lon + 180) / 360 * n)
        y = int((1 - math.log(math.tan(lat_r) + 1/math.cos(lat_r)) / math.pi) / 2 * n)
        return x, y

    def tile_to_ll(x, y, zoom):
        n = 2 ** zoom
        lon = x / n * 360 - 180
        lat_r = math.atan(math.sinh(math.pi * (1 - 2 * y / n)))
        lat = math.degrees(lat_r)
        return lat, lon

    TILE_DIR.mkdir(parents=True, exist_ok=True)
    total_tiles = 0

    for zoom in [13, 14, 15, 16]:
        x_min, y_max = ll_to_tile(lat_min, lon_min, zoom)
        x_max, y_min = ll_to_tile(lat_max, lon_max, zoom)

        z_dir = TILE_DIR / str(zoom)

        tile_count = 0
        for tx in range(x_min, x_max + 1):
            x_dir = z_dir / str(tx)
            x_dir.mkdir(parents=True, exist_ok=True)

            for ty in range(y_min, y_max + 1):
                # Tile bounds in WGS84
                t_lat_max, t_lon_min = tile_to_ll(tx,   ty,   zoom)
                t_lat_min, t_lon_max = tile_to_ll(tx+1, ty+1, zoom)

                # Map tile bounds to pixel coords in our image
                def ll_to_px(lat, lon):
                    px = (lon - lon_min) / (lon_max - lon_min) * W_px
                    py = (lat_max - lat) / (lat_max - lat_min) * H_px
                    return int(px), int(py)

                px0, py0 = ll_to_px(t_lat_max, t_lon_min)
                px1, py1 = ll_to_px(t_lat_min, t_lon_max)

                # Clamp to image
                px0c = max(0, min(W_px, px0))
                py0c = max(0, min(H_px, py0))
                px1c = max(0, min(W_px, px1))
                py1c = max(0, min(H_px, py1))

                if px1c <= px0c or py1c <= py0c:
                    # Empty tile
                    img_tile = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
                else:
                    crop = rgb[py0c:py1c, px0c:px1c]
                    if crop.size == 0:
                        img_tile = Image.new("RGBA", (256, 256), (0, 0, 0, 0))
                    else:
                        img_crop = Image.fromarray(crop)
                        img_tile = img_crop.resize((256, 256), Image.LANCZOS)
                        img_tile = img_tile.convert("RGBA")

                img_tile.save(str(x_dir / f"{ty}.png"))
                tile_count += 1

        print(f"  [TILE] Zoom {zoom}: {tile_count} tiles")
        total_tiles += tile_count

    print(f"  [TILE] Done — {total_tiles} tiles in {TILE_DIR}/")
    return True


# ── DATA HELPERS ──────────────────────────────────────────────────────────────

def latest_log_path():
    files = sorted(glob.glob(str(LOGS / "vtrn_flight_*.jsonl")))
    return Path(files[-1]) if files else None

def read_records(path):
    recs = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    try: recs.append(json.loads(line))
                    except: pass
    except: pass
    return recs

def norm(r):
    return {
        "t_s":         r.get("t_s") or r.get("t") or 0,
        "source":      r.get("source") or r.get("src") or "UNKNOWN",
        "lat":         r.get("lat") or 0,
        "lon":         r.get("lon") or 0,
        "vel_n_ms":    r.get("vel_n_ms") or r.get("vn") or 0,
        "vel_e_ms":    r.get("vel_e_ms") or r.get("ve") or 0,
        "kf_sigma_m":  r.get("kf_sigma_m") or r.get("std") or 15,
        "ncc_score":   r.get("ncc_score") or r.get("ncc") or 0,
        "confidence":  r.get("confidence") or r.get("conf") or "HIGH",
        "altitude_m":  r.get("altitude_m") or r.get("alt") or 0,
        "match_time_ms": r.get("match_time_ms") or 0,
    }

def load_json(path):
    try:
        with open(path, encoding="utf-8") as f: return json.load(f)
    except: return {}

# ── SSE BROADCASTER ───────────────────────────────────────────────────────────

class Broadcaster:
    def __init__(self):
        self._c = []; self._l = threading.Lock()
        threading.Thread(target=self._watch, daemon=True).start()

    def add(self, fn):
        with self._l: self._c.append(fn)

    def remove(self, fn):
        with self._l:
            try: self._c.remove(fn)
            except: pass

    def push(self, data):
        msg = ("data: " + data + "\n\n").encode()
        dead = []
        with self._l:
            for fn in self._c:
                try: fn(msg)
                except: dead.append(fn)
            for fn in dead:
                try: self._c.remove(fn)
                except: pass

    def _watch(self):
        cur = None; fh = None; ls = 0
        while True:
            time.sleep(0.25)
            if time.time() - ls > 2:
                ls = time.time()
                p = latest_log_path()
                if p and p != cur:
                    if fh:
                        try: fh.close()
                        except: pass
                    cur = p
                    try:
                        fh = open(p, "r", encoding="utf-8")
                        fh.seek(0, 2)
                        print(f"  [SSE] Tailing: {p.name}")
                    except: fh = None
            if not fh: continue
            try:
                while True:
                    line = fh.readline()
                    if not line: break
                    line = line.strip()
                    if line:
                        try: self.push(json.dumps(norm(json.loads(line))))
                        except: pass
            except: pass

BC = Broadcaster()

# ── HTTP HANDLER ──────────────────────────────────────────────────────────────

class Handler(BaseHTTPRequestHandler):

    def log_message(self, fmt, *args):
        print(f"  [{self.address_string()}] {fmt % args}")

    def cors(self):
        self.send_header("Access-Control-Allow-Origin",  "*")
        self.send_header("Access-Control-Allow-Methods", "GET, OPTIONS")

    def json_resp(self, data, status=200):
        body = json.dumps(data, indent=2).encode()
        self.send_response(status)
        self.send_header("Content-Type",   "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.cors()
        self.end_headers()
        self.wfile.write(body)

    def do_OPTIONS(self):
        self.send_response(200); self.cors(); self.end_headers()

    def do_GET(self):
        ep = self.path.split("?")[0]

        # ── PNG tiles:  /tiles/{z}/{x}/{y}.png ────────────────────────────
        if ep.startswith("/tiles/"):
            parts = ep.strip("/").split("/")
            if len(parts) == 4:  # tiles/z/x/y.png
                z, x, yn = parts[1], parts[2], parts[3]
                tile_path = TILE_DIR / z / x / yn
                if tile_path.exists():
                    data = tile_path.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(data)))
                    self.cors()
                    self.end_headers()
                    self.wfile.write(data)
                    return
            # Tile not found — return transparent 1px PNG
            transparent = (
                b'\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00\x01\x00'
                b'\x00\x00\x01\x00\x08\x06\x00\x00\x00\x1f\x15\xc4\x89'
                b'\x00\x00\x00\x0bIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01'
                b'\r\n-\xb4\x00\x00\x00\x00IEND\xaeB`\x82'
            )
            self.send_response(200)
            self.send_header("Content-Type",   "image/png")
            self.send_header("Content-Length", str(len(transparent)))
            self.cors()
            self.end_headers()
            self.wfile.write(transparent)

        # ── SSE stream ─────────────────────────────────────────────────────
        elif ep == "/api/stream":
            self.send_response(200)
            self.send_header("Content-Type",  "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection",    "keep-alive")
            self.cors(); self.end_headers()
            try:
                self.wfile.write(b": connected\n\n"); self.wfile.flush()
            except: return
            p = latest_log_path()
            if p:
                for r in read_records(p):
                    try:
                        self.wfile.write(("data: "+json.dumps(norm(r))+"\n\n").encode())
                    except: return
                try: self.wfile.flush()
                except: return

            def sfn(d): self.wfile.write(d); self.wfile.flush()
            BC.add(sfn)
            try:
                while True: time.sleep(10); self.wfile.write(b": ping\n\n"); self.wfile.flush()
            except: pass
            finally: BC.remove(sfn)

        # ── tile metadata ──────────────────────────────────────────────────
        elif ep == "/api/tile_meta":
            d = load_json(OUT / "tile_web_meta.json")
            self.json_resp(d if d else {
                "lat_min": 30.2170, "lat_max": 30.3080,
                "lon_min": 61.4070, "lon_max": 61.5000,
                "centre_lat": 30.2619, "centre_lon": 61.4532
            })

        # ── latest log ─────────────────────────────────────────────────────
        elif ep == "/api/log":
            p = latest_log_path()
            recs = [norm(r) for r in read_records(p)] if p else []
            self.json_resp({"records": recs, "count": len(recs),
                            "file": p.name if p else None})

        # ── validation ─────────────────────────────────────────────────────
        elif ep == "/api/validation":
            d = load_json(OUT / "tile_validation_report.json")
            self.json_resp(d if d else {"error": "Run vtrn_tile_validator.py first."})

        # ── status ─────────────────────────────────────────────────────────
        elif ep == "/api/status":
            p    = latest_log_path()
            recs = read_records(p) if p else []
            val  = load_json(OUT / "tile_validation_report.json")
            last = norm(recs[-1]) if recs else {}
            tiles_ready = TILE_DIR.exists() and any(TILE_DIR.iterdir())
            self.json_resp({
                "system":       "nominal",
                "latest_log":   p.name if p else None,
                "record_count": len(recs),
                "tiles_ready":  tiles_ready,
                "tile_file":    TILE_FILE.name,
                "tile_valid":   val.get("overall_pass", None),
                "latest_fix":   last,
            })

        else:
            self.json_resp({"error": f"Unknown: {ep}"}, 404)


# ── MAIN ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print()
    print("=" * 62)
    print("  VTRN Map Tile Server")
    print("=" * 62)

    # Step 1: Generate tiles from GeoTIFF
    print()
    print("  Step 1 — Converting Sentinel-2 GeoTIFF to web tiles…")
    tiles_ok = generate_tiles()
    if not tiles_ok:
        print("  [INFO] Tile generation skipped — map will use OpenStreetMap base")
        print("         Place S2A_MSIL2A_20231015_B08_10m.tif in output/ to enable")

    # Step 2: Start HTTP server
    print()
    print("  Step 2 — Starting HTTP server…")
    host, port = "localhost", 8765
    server = HTTPServer((host, port), Handler)
    print(f"  Listening on http://{host}:{port}")
    print()
    print("  Endpoints:")
    print("    /tiles/{{z}}/{{x}}/{{y}}.png   Sentinel-2 map tiles")
    print("    /api/tile_meta                tile bounds + centre")
    print("    /api/stream                   SSE live JSONL")
    print("    /api/log                      full log JSON")
    print("    /api/status                   system status")
    print()
    print("  DEMO:")
    print("  1. python vtrn_tile_server.py          (this window)")
    print("  2. python core/vtrn_flight_loop.py --camera mock --no-mavlink --duration 60")
    print("  3. open dashboard/vtrn_map_demo.html")
    print("=" * 62)
    print()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nServer stopped.")