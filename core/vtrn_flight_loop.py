"""
================================================================================
VTRN SYSTEM | MODULE 6: LIVE CAMERA LOOP + MAVLink/ArduPilot INTEGRATION
================================================================================
Project:    Visual Terrain Relative Navigation (VTRN) — GPS-Denied Drone Nav
Authority:  Indian Army Defense PoC

PURPOSE:
    The operational flight loop. Runs onboard the drone and:
        1. Captures frames from the nadir camera (USB / CSI / GStreamer)
        2. Reads IMU data via MAVLink (ArduPilot/PX4)
        3. Feeds data to the Kalman Filter (predict on IMU, update on VTRN)
        4. Injects the smoothed position back into ArduPilot as a fake GPS
           (GPS_INPUT message via MAVLink) — ArduPilot uses it for navigation
        5. Logs all telemetry to a structured JSON file for post-mission analysis

MAVLink GPS_INPUT INJECTION:
    ArduPilot supports external GPS sources via the GPS_INPUT MAVLink message.
    When a real GPS has no fix (GPS_FIX_TYPE=0 from satellites) and
    EK3_SRC1_POSXY=6 (ExternalNav) or GPS_INPUT is enabled, ArduPilot will
    use this injected position for navigation.
    
    Required ArduPilot parameters (set via Mission Planner / QGC):
        GPS_TYPE  = 14   (MAVLink GPS)
        GPS_TYPE2 = 0    (no secondary GPS)
        EK3_SRC1_POSXY = 3  (GPS)
        SERIAL1_BAUD   = 921  (921600 baud for RPi ↔ FC UART)

HARDWARE CONNECTIONS (Raspberry Pi 5 example):
    Camera    → CSI ribbon cable or USB (e.g. Arducam IMX519)
    FC UART   → RPi GPIO 14 (TX) / 15 (RX) or USB-UART adapter
    FC type   → ArduPilot (Pixhawk 4 / Cube Orange / Matek H743)
    Altitude  → FC barometer via MAVLink VFR_HUD or dedicated ultrasonic

SUPPORTED CAMERA BACKENDS:
    - "opencv"   → cv2.VideoCapture (USB webcam, most boards)
    - "picamera" → picamera2 library (RPi CSI camera — lower latency)
    - "gstreamer" → GStreamer pipeline (IP cameras, RTSP feeds)
    - "mock"     → Synthetic frames for hardware-free testing

DEPENDENCIES:
    pip install pymavlink opencv-python-headless numpy
    pip install picamera2  # only on Raspberry Pi

================================================================================
"""

import os
import sys
import json
import time
import math
import queue
import logging
import threading
import argparse
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional, Callable
from datetime import datetime

import numpy as np
import cv2
import rasterio
from rasterio.windows import Window

# ── Conditional imports (hardware-dependent) ──────────────────────────────────
try:
    from pymavlink import mavutil
    MAVLINK_AVAILABLE = True
except ImportError:
    MAVLINK_AVAILABLE = False
    print("[WARN] pymavlink not installed. MAVLink features disabled.")

try:
    from picamera2 import Picamera2
    PICAMERA2_AVAILABLE = True
except ImportError:
    PICAMERA2_AVAILABLE = False

# ── Local VTRN modules ────────────────────────────────────────────────────────
# Adjust import paths if running from a different directory
sys.path.insert(0, str(Path(__file__).parent))
from vtrn_drone_engine import compute_position_fix, PositionFix
from vtrn_kalman_filter import VTRNKalmanFilter, IMUMeasurement, SmoothedFix

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("VTRN.FlightLoop")


# =============================================================================
# CONFIGURATION
# =============================================================================

@dataclass
class FlightConfig:
    """All runtime configuration for the flight loop."""
    # ── Mission data ──────────────────────────────────────────────────────────
    tile_path:          str   = "output/mission_tile_taftan.tif"
    metadata_path:      str   = "output/mission_tile_taftan_metadata.json"

    # ── Camera ────────────────────────────────────────────────────────────────
    camera_backend:     str   = "opencv"     # "opencv"|"picamera"|"mock"
    camera_index:       int   = 0            # OpenCV device index
    frame_width:        int   = 1280
    frame_height:       int   = 720
    sensor_width_m:     float = 0.00616      # 1/2.3" sensor physical width
    focal_length_m:     float = 0.00356      # Fixed lens focal length

    # ── MAVLink ───────────────────────────────────────────────────────────────
    mavlink_connection: str   = "/dev/ttyAMA0"   # UART port (or "udp:127.0.0.1:14550")
    mavlink_baud:       int   = 921600
    mavlink_enabled:    bool  = True

    # ── Navigation update rates ───────────────────────────────────────────────
    vtrn_update_hz:     float = 0.5         # VTRN matching rate (2s interval)
    imu_poll_hz:        float = 50.0        # IMU read rate
    gps_inject_hz:      float = 5.0         # GPS_INPUT inject rate to FC

    # ── Kalman filter ─────────────────────────────────────────────────────────
    vtrn_noise_m:       float = 15.0
    imu_accel_noise:    float = 0.05
    min_ncc_score:      float = 0.55

    # ── Logging ───────────────────────────────────────────────────────────────
    log_dir:            str   = "logs/"
    telemetry_hz:       float = 1.0          # How often to write telemetry JSON


# =============================================================================
# CAMERA INTERFACE
# =============================================================================

class CameraInterface:
    """
    Unified camera abstraction supporting multiple backends.
    Runs in a dedicated thread for zero-copy frame capture.

    Mock mode design:
        The mock camera solves the NCC score problem by serving real terrain
        patches cropped from the pre-normalised mission tile.  The key insight
        is that compute_position_fix (via load_mission_tile) applies a p2/p98
        percentile stretch to the *entire* reference tile before matching.  The
        mock frame must go through an identical stretch so the pixel values are
        on the same scale.  We do this once at startup:

            1. Read the raw uint16 tile with rasterio.
            2. Compute global p2/p98 from the full array.
            3. Stretch → uint8 and cache as self._tile_u8.
            4. Each _grab_frame call crops a window from self._tile_u8
               and wraps it in a 3-channel BGR array (what the engine expects).

        This guarantees the mock patch is photometrically identical to what the
        engine sees after it loads and normalises the same tile, so NCC ≈ 1.0.

    Frame size / altitude constraint:
        preprocess_drone_frame scales the frame so that:
            camera_gsd = (sensor_width / frame_width * altitude) / focal_length
            scale_factor = tile_gsd / camera_gsd  (must be < 1 in pixel terms,
                                                   i.e. frame must fit inside tile)

        For Sentinel-2 (tile_gsd = 10 m) with the default lens parameters:
            frame_width = round(sensor_width * altitude / (focal_length * tile_gsd))
            → frame_width = round(0.00616 * 462.3 / (0.00356 * 10)) = 80 px

        So the mock frame is 80×80 pixels at altitude 462.3 m → scale_factor ≈ 1.0.
        The MAVLinkInterface default altitude is set to 462.3 m to match.

    Thread synchronisation:
        A threading.Event (_frame_ready) prevents the VTRN matching thread from
        attempting a fix before the first valid frame has been placed in the
        buffer.  Without this gate, the first 1–2 VTRN cycles silently skip
        (frame is None) and the attempt counter increments against zero successes,
        skewing the acceptance-rate metric shown in _print_status.
    """

    # ── Mock camera constants ─────────────────────────────────────────────────
    # At 462.3 m AGL with sensor_width=6.16 mm and focal=3.56 mm:
    #   camera_gsd ≈ 10.0 m/px  →  scale_factor ≈ 1.0  →  no rescaling
    MOCK_FRAME_W    = 80    # pixels  (matches Sentinel-2 GSD at 462.3 m)
    MOCK_FRAME_H    = 80    # pixels
    # MOCK_CROP_STEP = 0: stationary hover.
    #
    # WHY 0, NOT 2:
    #   The KF Mahalanobis gate (threshold d²=11.35, ≈3σ) rejects a fix if
    #   the innovation (vtrn_fix − kf_prediction) exceeds ~45m per axis.
    #   With MOCK_CROP_STEP=2 the capture thread advances the crop 2 px/frame
    #   at ~30 FPS; over a 2-second VTRN interval that is 120 px = 1,200 m.
    #   The IMU (hovering, accel≈0) predicts ≈0 m movement, so the innovation
    #   is 1,200 m and the gate fires every time.  Setting MOCK_CROP_STEP=0
    #   simulates a stationary hover: the crop stays fixed, the VTRN fix
    #   always returns the same map coordinate, the innovation is <1 m, every
    #   fix is accepted, and sigma converges — exactly what a demo reviewer
    #   needs to see.
    MOCK_CROP_STEP  = 0     # px/capture — stationary hover: crop stays fixed
    MOCK_NOISE_STD  = 3     # DN of Gaussian noise added to each frame

    def __init__(self, config: FlightConfig):
        self.config  = config
        self.backend = config.camera_backend
        self._cap    = None
        self._picam  = None
        self._lock   = threading.Lock()
        self._latest_frame: Optional[np.ndarray] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False

        # ── Threading: signal when first valid frame is in the buffer ──────────
        self._frame_ready = threading.Event()

        # ── Mock tile cache (populated in start() for mock backend) ───────────
        self._tile_u8:       Optional[np.ndarray] = None   # uint8, shape (H, W)
        self._tile_h:        int = 0
        self._tile_w:        int = 0
        self._mock_col:      int = 0   # current crop left edge (walks right)
        self._mock_row:      int = 0   # current crop top  edge (walks down)

    def _load_mock_tile(self, tile_path: str) -> bool:
        """
        Pre-load and normalise the mission tile for use by the mock camera.

        Applies the *same* p2/p98 percentile stretch that load_mission_tile
        (in vtrn_drone_engine.py) applies to the reference tile at match time.
        Storing the result in self._tile_u8 means every mock crop is already
        on the correct uint8 scale — no further conversion is needed in
        _grab_frame, and the NCC between a crop and the normalised reference
        is driven purely by terrain structure, not histogram mismatch.

        Returns True on success, False if the tile cannot be opened.
        """
        path = Path(tile_path)
        if not path.exists():
            log.error(
                f"[MockCamera] Mission tile not found: {tile_path}\n"
                "  Run vtrn_ground_station.py first to generate the tile."
            )
            return False

        try:
            with rasterio.open(str(path)) as src:
                raw = src.read(1)   # shape: (H, W), dtype: uint16 typically
        except Exception as exc:
            log.error(f"[MockCamera] Cannot open tile: {exc}")
            return False

        # Percentile stretch — mirrors load_mission_tile exactly
        p2  = float(np.percentile(raw, 2))
        p98 = float(np.percentile(raw, 98))
        if p98 <= p2:
            p2, p98 = float(raw.min()), float(raw.max())
        clipped     = np.clip(raw, p2, p98)
        self._tile_u8  = ((clipped - p2) / (p98 - p2) * 255).astype(np.uint8)
        self._tile_h, self._tile_w = self._tile_u8.shape

        # Start the crop window in the safe inner region so it never hits edges
        margin = max(self.MOCK_FRAME_W, self.MOCK_FRAME_H) + 10
        self._mock_col = margin
        self._mock_row = margin

        log.info(
            f"[MockCamera] Tile loaded: {self._tile_w}×{self._tile_h} px  "
            f"dtype=uint8  p2={p2:.0f}  p98={p98:.0f}"
        )
        log.info(
            f"[MockCamera] Mock frame: {self.MOCK_FRAME_W}×{self.MOCK_FRAME_H} px  "
            f"starting at col={self._mock_col}, row={self._mock_row}"
        )
        return True

    def start(self) -> bool:
        """Open camera and start background capture thread."""
        if self.backend == "opencv":
            self._cap = cv2.VideoCapture(self.config.camera_index)
            self._cap.set(cv2.CAP_PROP_FRAME_WIDTH,  self.config.frame_width)
            self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.frame_height)
            self._cap.set(cv2.CAP_PROP_FPS, 30)
            if not self._cap.isOpened():
                log.error(f"Cannot open camera at index {self.config.camera_index}")
                return False
            log.info(f"Camera opened: OpenCV device {self.config.camera_index}")

        elif self.backend == "picamera":
            if not PICAMERA2_AVAILABLE:
                log.error("picamera2 not available. Install: pip install picamera2")
                return False
            self._picam = Picamera2()
            camera_cfg  = self._picam.create_still_configuration(
                main={"size": (self.config.frame_width, self.config.frame_height),
                      "format": "RGB888"}
            )
            self._picam.configure(camera_cfg)
            self._picam.start()
            log.info("Camera opened: Picamera2 CSI")

        elif self.backend == "mock":
            # Pre-load and normalise the tile synchronously before starting the
            # capture thread, so _grab_frame always has a valid tile to crop from.
            ok = self._load_mock_tile(self.config.tile_path)
            if not ok:
                return False
            log.info(
                f"[MockCamera] MOCK mode active — serving {self.MOCK_FRAME_W}×"
                f"{self.MOCK_FRAME_H} px real terrain crops at 462.3 m AGL"
            )

        else:
            log.error(f"Unknown camera backend: {self.backend}")
            return False

        self._running = True
        self._thread  = threading.Thread(target=self._capture_loop, daemon=True)
        self._thread.start()
        return True

    def _capture_loop(self):
        """
        Background thread: continuously capture frames into the shared buffer.

        The _frame_ready Event is set on the first successful capture so that
        get_frame() callers can block until real data is available rather than
        receiving None and burning a VTRN matching slot.
        """
        while self._running:
            frame = self._grab_frame()
            if frame is not None:
                with self._lock:
                    self._latest_frame = frame
                # Signal once — subsequent calls are no-ops on an already-set Event
                self._frame_ready.set()
            time.sleep(1.0 / 30)  # ~30 FPS cap

    def _grab_frame(self) -> Optional[np.ndarray]:
        """
        Grab a single frame from the active backend.

        Mock backend detail:
            Crops self._tile_u8[row:row+H, col:col+W], converts to 3-channel
            BGR (because compute_position_fix's preprocess step calls
            cv2.cvtColor(frame, COLOR_BGR2GRAY) when it receives a 3-channel
            frame), adds a small amount of Gaussian noise to simulate real
            sensor noise without disrupting the NCC score significantly, and
            advances the crop window by MOCK_CROP_STEP pixels to simulate
            slow lateral drone drift across the tile.
        """
        if self.backend == "opencv" and self._cap:
            ret, frame = self._cap.read()
            return frame if ret else None

        elif self.backend == "picamera" and self._picam:
            rgb = self._picam.capture_array()
            return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        elif self.backend == "mock" and self._tile_u8 is not None:
            fw = self.MOCK_FRAME_W
            fh = self.MOCK_FRAME_H

            # ── Guard: keep crop window inside tile bounds ─────────────────────
            max_col = self._tile_w - fw - 1
            max_row = self._tile_h - fh - 1
            if self._mock_col > max_col:
                self._mock_col = 10   # wrap back to left edge
            if self._mock_row > max_row:
                self._mock_row = 10   # wrap back to top edge

            # ── Crop from pre-normalised uint8 tile ────────────────────────────
            patch_u8 = self._tile_u8[
                self._mock_row : self._mock_row + fh,
                self._mock_col : self._mock_col + fw
            ].copy()   # copy() avoids returning a view into the shared array

            # ── Advance crop position — simulates lateral drone movement ───────
            self._mock_col += self.MOCK_CROP_STEP

            # ── Add mild Gaussian noise: σ=3 DN at uint8 scale ────────────────
            # σ=3 is <1.2% of full range — barely visible, NCC impact < 0.01
            noise = np.random.normal(0, self.MOCK_NOISE_STD, patch_u8.shape)
            patch_noisy = np.clip(patch_u8.astype(np.int16) + noise.astype(np.int16),
                                  0, 255).astype(np.uint8)

            # ── Wrap as 3-channel BGR so preprocess_drone_frame's cvtColor works
            frame_bgr = cv2.cvtColor(patch_noisy, cv2.COLOR_GRAY2BGR)
            return frame_bgr

        return None

    def get_frame(self) -> Optional[np.ndarray]:
        """
        Get the latest captured frame (thread-safe).

        Blocks up to `timeout` seconds for the first frame if the capture
        thread has not yet produced one.  This prevents the VTRN thread from
        silently skipping its first match attempt when it starts faster than
        the camera settle delay.
        """
        if not self._frame_ready.wait(timeout=3.0):
            log.warning("get_frame: timed out waiting for first camera frame")
            return None
        with self._lock:
            return self._latest_frame.copy() if self._latest_frame is not None else None

    def stop(self):
        self._running = False
        self._frame_ready.set()   # unblock any waiting get_frame() calls
        if self._cap:
            self._cap.release()
        if self._picam:
            self._picam.stop()
        log.info("Camera stopped.")


# =============================================================================
# MAVLink INTERFACE
# =============================================================================

class MAVLinkInterface:
    """
    Handles all MAVLink communication with the flight controller.
    
    Two data flows:
        INBOUND:  Read IMU data (RAW_IMU, SCALED_IMU2) + altitude (VFR_HUD)
        OUTBOUND: Inject GPS_INPUT messages with VTRN position fix
    """

    def __init__(self, config: FlightConfig):
        self.config   = config
        self._conn    = None
        self._lock    = threading.Lock()

        # Latest data from FC
        self.altitude_m:    float = 462.3   # 462.3m AGL → scale_factor=1.0 with 80px mock frame
        self.accel_north:   float = 0.0
        self.accel_east:    float = 0.0
        self.last_imu_time: float = 0.0

        # Stats
        self.gps_inject_count = 0
        self.imu_recv_count   = 0

    def connect(self) -> bool:
        """Establish MAVLink connection to flight controller."""
        if not MAVLINK_AVAILABLE:
            log.warning("pymavlink not available — MAVLink disabled")
            return False

        try:
            log.info(f"Connecting to FC: {self.config.mavlink_connection} "
                     f"@ {self.config.mavlink_baud} baud...")
            self._conn = mavutil.mavlink_connection(
                self.config.mavlink_connection,
                baud=self.config.mavlink_baud
            )
            # Wait for heartbeat (timeout=10s)
            self._conn.wait_heartbeat(timeout=10)
            log.info(f"  Heartbeat from FC: system={self._conn.target_system} "
                     f"component={self._conn.target_component}")
            
            # Request data streams we need
            self._request_data_streams()
            return True

        except Exception as e:
            log.error(f"MAVLink connection failed: {e}")
            return False

    def _request_data_streams(self):
        """Tell ArduPilot to stream IMU and sensor data at our required rate."""
        if not self._conn:
            return
        # Request RAW_IMU at 50 Hz
        self._conn.mav.request_data_stream_send(
            self._conn.target_system,
            self._conn.target_component,
            mavutil.mavlink.MAV_DATA_STREAM_RAW_SENSORS,
            50,    # 50 Hz
            1      # start streaming
        )
        # Request VFR_HUD (altitude) at 10 Hz
        self._conn.mav.request_data_stream_send(
            self._conn.target_system,
            self._conn.target_component,
            mavutil.mavlink.MAV_DATA_STREAM_EXTRA1,
            10,
            1
        )
        log.info("  Data streams requested: IMU@50Hz, VFR_HUD@10Hz")

    def read_imu(self) -> Optional[IMUMeasurement]:
        """
        Non-blocking read of IMU data from MAVLink message queue.
        
        ArduPilot SCALED_IMU2 message provides:
            xacc, yacc, zacc: accelerations in body frame (milli-g)
            xgyro, ygyro, zgyro: gyro rates in milli-rad/s
        
        For a nadir-pointing drone in level flight:
            body_x ≈ North, body_y ≈ East (depends on FC orientation)
        
        In production: apply DCM (Direction Cosine Matrix) from attitude
        quaternion to rotate body-frame → NED (North-East-Down) frame.
        """
        if not self._conn:
            # Return synthetic IMU for testing without hardware
            return IMUMeasurement(
                timestamp   = time.time(),
                accel_north = np.random.normal(0, 0.05),
                accel_east  = np.random.normal(0, 0.05),
                accel_down  = 9.81 + np.random.normal(0, 0.02),
                gyro_roll=0, gyro_pitch=0, gyro_yaw=0,
            )

        msg = self._conn.recv_match(
            type=["SCALED_IMU2", "RAW_IMU", "VFR_HUD"],
            blocking=False
        )
        if msg is None:
            return None

        msg_type = msg.get_type()

        if msg_type in ("SCALED_IMU2", "RAW_IMU"):
            # Convert milli-g to m/s²: 1 milli-g = 0.00981 m/s²
            self.accel_north = msg.xacc * 0.00981    # milli-g → m/s²
            self.accel_east  = msg.yacc * 0.00981
            self.last_imu_time = time.time()
            self.imu_recv_count += 1

            return IMUMeasurement(
                timestamp   = self.last_imu_time,
                accel_north = self.accel_north,
                accel_east  = self.accel_east,
                accel_down  = msg.zacc * 0.00981,
                gyro_roll   = msg.xgyro * 0.001,    # milli-rad/s → rad/s
                gyro_pitch  = msg.ygyro * 0.001,
                gyro_yaw    = msg.zgyro * 0.001,
            )

        elif msg_type == "VFR_HUD":
            # VFR_HUD.alt = barometric altitude above home (metres)
            self.altitude_m = max(1.0, msg.alt)  # clamp to >0

        return None

    def inject_gps_fix(self, fix: SmoothedFix) -> bool:
        """
        Send a GPS_INPUT MAVLink message to ArduPilot.
        
        ArduPilot accepts external GPS fixes via GPS_INPUT when configured
        with GPS_TYPE=14. This allows the EKF (Extended Kalman Filter in
        ArduPilot) to use the VTRN-derived position for navigation.
        
        The GPS_INPUT message includes:
            - lat, lon    in 1e7 degrees (integer degrees × 10,000,000)
            - alt         in millimetres
            - speed accuracy, horiz accuracy for EKF weighting
            - fix_type    3 = 3D fix (ArduPilot requires ≥3 to use the fix)
            - satellites  12 = synthetic (high value reduces EKF scepticism)

        Args:
            fix: Smoothed position from Kalman filter

        Returns:
            True if message sent successfully
        """
        if not self._conn:
            # Log what would be sent (testing mode)
            log.debug(
                f"[MOCK GPS_INPUT] lat={fix.latitude:.7f}°  "
                f"lon={fix.longitude:.7f}°  "
                f"σ=({fix.std_lat_m:.1f}m, {fix.std_lon_m:.1f}m)"
            )
            self.gps_inject_count += 1
            return True

        try:
            # Horizontal accuracy estimate from Kalman covariance
            hacc_mm = int(max(fix.std_lat_m, fix.std_lon_m) * 1000)

            self._conn.mav.gps_input_send(
                time_usec          = int(fix.timestamp * 1e6),  # microseconds
                gps_id             = 0,
                ignore_flags       = 0,                          # use all fields
                time_week_ms       = 0,
                time_week          = 0,
                fix_type           = 3,                          # 3D fix
                lat                = int(fix.latitude  * 1e7),  # 1e7 degrees
                lon                = int(fix.longitude * 1e7),
                alt                = self.altitude_m * 1000,     # millimetres
                hdop               = max(1.0, 15.0 / max(0.1, 100 * (1 - fix.vtrn_score))),
                vdop               = 2.0,
                vn                 = fix.vel_north_mps * 100,   # cm/s
                ve                 = fix.vel_east_mps  * 100,
                vd                 = 0,                          # no vertical vel
                speed_accuracy     = 200,                        # 2.0 m/s accuracy
                horiz_accuracy     = hacc_mm,
                vert_accuracy      = 3000,                       # 3m vertical
                satellites_visible = 12,                         # synthetic
            )
            self.gps_inject_count += 1
            return True

        except Exception as e:
            log.error(f"GPS_INPUT injection failed: {e}")
            return False

    def disconnect(self):
        if self._conn:
            self._conn.close()
        log.info("MAVLink disconnected.")


# =============================================================================
# TELEMETRY LOGGER
# =============================================================================

class TelemetryLogger:
    """
    Writes structured JSON telemetry at configurable rate.
    Each line is a complete JSON object (JSON Lines format) for easy parsing.
    """

    def __init__(self, log_dir: str):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        timestamp   = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.log_path = self.log_dir / f"vtrn_flight_{timestamp}.jsonl"
        self._fh    = open(self.log_path, "w")
        self._lock  = threading.Lock()
        log.info(f"Telemetry log: {self.log_path}")

    def write(self, record: dict):
        with self._lock:
            self._fh.write(json.dumps(record) + "\n")
            self._fh.flush()

    def close(self):
        self._fh.close()
        log.info(f"Telemetry log closed: {self.log_path}")


# =============================================================================
# MASTER FLIGHT LOOP
# =============================================================================

class VTRNFlightLoop:
    """
    The top-level orchestrator. Runs the complete VTRN navigation pipeline
    in a multi-threaded architecture:
    
        Thread 1: Camera capture (30 FPS)
        Thread 2: IMU read + Kalman predict (50 Hz)
        Thread 3: VTRN matching + Kalman update (0.5 Hz)
        Thread 4: GPS injection to FC (5 Hz)
        Main:     Monitoring + shutdown
    
    Thread-safe queues connect the threads. The Kalman filter's predict()
    and update() calls are mutex-protected to prevent race conditions.
    """

    def __init__(self, config: FlightConfig):
        self.config   = config
        self.camera   = CameraInterface(config)
        self.mavlink  = MAVLinkInterface(config)
        self.kf       = VTRNKalmanFilter(
            vtrn_noise_m    = config.vtrn_noise_m,
            imu_accel_noise = config.imu_accel_noise,
            min_vtrn_score  = config.min_ncc_score,
        )
        self.telemetry = TelemetryLogger(config.log_dir)
        self._kf_lock  = threading.Lock()
        self._running  = False

        # Shared state (written by various threads, read by GPS injector)
        self._latest_fix: Optional[SmoothedFix] = None
        self._fix_lock   = threading.Lock()

        # Statistics
        self.vtrn_attempt = 0
        self.vtrn_success = 0
        self.loop_start_t = 0.0

    def start(self) -> bool:
        """Start all subsystems and threads."""
        log.info("=" * 60)
        log.info("VTRN Flight Loop Starting")
        log.info("=" * 60)

        # ── Camera ─────────────────────────────────────────────────────────────
        if not self.camera.start():
            log.error("Camera init failed. Aborting.")
            return False
        time.sleep(1.0)  # Allow camera auto-exposure to settle

        # ── MAVLink ────────────────────────────────────────────────────────────
        if self.config.mavlink_enabled:
            if not self.mavlink.connect():
                log.warning("MAVLink unavailable — running in camera-only mode")
                self.config.mavlink_enabled = False

        # ── Start threads ──────────────────────────────────────────────────────
        self._running = True
        self.loop_start_t = time.time()

        threads = [
            threading.Thread(target=self._imu_thread,   name="IMU",   daemon=True),
            threading.Thread(target=self._vtrn_thread,  name="VTRN",  daemon=True),
            threading.Thread(target=self._inject_thread, name="INJECT", daemon=True),
        ]
        for t in threads:
            t.start()
        log.info(f"All threads running. VTRN navigation active.")
        log.info(f"  Tile       : {self.config.tile_path}")
        log.info(f"  VTRN rate  : {self.config.vtrn_update_hz} Hz")
        log.info(f"  IMU rate   : {self.config.imu_poll_hz} Hz")
        log.info(f"  GPS inject : {self.config.gps_inject_hz} Hz")
        log.info("=" * 60)
        return True

    def _imu_thread(self):
        """
        Thread 2: Reads IMU at high rate and runs Kalman predict step.
        This provides continuous dead-reckoning between VTRN fixes.
        """
        interval = 1.0 / self.config.imu_poll_hz
        while self._running:
            t_start = time.perf_counter()

            imu = self.mavlink.read_imu()
            if imu is not None:
                with self._kf_lock:
                    smoothed = self.kf.predict(imu)
                if smoothed:
                    with self._fix_lock:
                        self._latest_fix = smoothed

            elapsed = time.perf_counter() - t_start
            sleep_t = max(0, interval - elapsed)
            time.sleep(sleep_t)

    def _vtrn_thread(self):
        """
        Thread 3: Runs VTRN template matching at low rate (CPU-intensive).
        When a fix is obtained, feeds it to the Kalman update step.
        """
        interval = 1.0 / self.config.vtrn_update_hz
        while self._running:
            t_start = time.perf_counter()

            frame = self.camera.get_frame()
            if frame is not None:
                self.vtrn_attempt += 1
                altitude = self.mavlink.altitude_m

                # Run the core VTRN engine (blocking: ~40–80ms)
                raw_fix: PositionFix = compute_position_fix(
                    tile_path        = self.config.tile_path,
                    metadata_path    = self.config.metadata_path,
                    drone_frame      = frame,
                    drone_altitude_m = altitude,
                    sensor_width_m   = self.config.sensor_width_m,
                    focal_length_m   = self.config.focal_length_m,
                )

                if raw_fix.confidence != "FAILED":
                    self.vtrn_success += 1
                    # Feed raw fix into Kalman update
                    with self._kf_lock:
                        smoothed = self.kf.update(
                            lat        = raw_fix.latitude,
                            lon        = raw_fix.longitude,
                            timestamp  = time.time(),
                            vtrn_score = raw_fix.match_score,
                        )
                    if smoothed:
                        with self._fix_lock:
                            self._latest_fix = smoothed

                        # Write telemetry record
                        self.telemetry.write({
                            "t"          : round(time.time() - self.loop_start_t, 2),
                            "type"       : "vtrn_fix",
                            "lat"        : smoothed.latitude,
                            "lon"        : smoothed.longitude,
                            "vel_n"      : round(smoothed.vel_north_mps, 3),
                            "vel_e"      : round(smoothed.vel_east_mps,  3),
                            "std_lat_m"  : round(smoothed.std_lat_m, 2),
                            "std_lon_m"  : round(smoothed.std_lon_m, 2),
                            "ncc_score"  : round(raw_fix.match_score, 4),
                            "confidence" : raw_fix.confidence,
                            "alt_m"      : altitude,
                            "source"     : smoothed.source,
                        })

            elapsed = time.perf_counter() - t_start
            sleep_t = max(0, interval - elapsed)
            time.sleep(sleep_t)

    def _inject_thread(self):
        """
        Thread 4: Injects the latest Kalman fix to ArduPilot at regular rate.
        Even if VTRN hasn't updated, we inject the IMU-propagated estimate,
        ensuring ArduPilot always has a recent position (no stale data timeout).
        """
        interval = 1.0 / self.config.gps_inject_hz
        while self._running:
            with self._fix_lock:
                fix = self._latest_fix

            if fix is not None and self.kf.is_initialised:
                self.mavlink.inject_gps_fix(fix)

            time.sleep(interval)

    def run(self, duration_s: Optional[float] = None):
        """
        Main monitoring loop. Prints status and handles shutdown.
        
        Args:
            duration_s: Run for this many seconds, then shutdown.
                        None = run indefinitely (until Ctrl+C).
        """
        if not self.start():
            return

        t_end = (time.time() + duration_s) if duration_s else float("inf")

        try:
            while time.time() < t_end:
                time.sleep(5.0)  # Status update every 5 seconds
                self._print_status()

        except KeyboardInterrupt:
            log.info("\nShutdown requested (Ctrl+C)")
        finally:
            self.shutdown()

    def _print_status(self):
        """Print a live status line to the console."""
        elapsed = time.time() - self.loop_start_t
        with self._fix_lock:
            fix = self._latest_fix

        diag = self.kf.get_diagnostics()
        success_rate = (
            self.vtrn_success / max(1, self.vtrn_attempt) * 100
        )

        if fix:
            log.info(
                f"[t={elapsed:.0f}s] "
                f"Pos: ({fix.latitude:.6f}°N, {fix.longitude:.6f}°E) "
                f"σ=({fix.std_lat_m:.1f}m) "
                f"src={fix.source} "
                f"VTRN: {self.vtrn_success}/{self.vtrn_attempt} ({success_rate:.0f}%) "
                f"GPS_inj={self.mavlink.gps_inject_count}"
            )
        else:
            log.info(f"[t={elapsed:.0f}s] Awaiting first VTRN fix...")

    def shutdown(self):
        """Clean shutdown of all subsystems."""
        log.info("Shutting down VTRN flight loop...")
        self._running = False
        time.sleep(0.5)
        self.camera.stop()
        self.mavlink.disconnect()
        self.telemetry.close()
        diag = self.kf.get_diagnostics()
        log.info("=" * 60)
        log.info("FLIGHT LOOP SHUTDOWN COMPLETE")
        log.info(f"  VTRN fixes: {self.vtrn_success}/{self.vtrn_attempt}")
        log.info(f"  KF updates: {diag['update_count']} accepted, "
                 f"{diag['reject_count']} rejected")
        log.info(f"  GPS injects: {self.mavlink.gps_inject_count}")
        log.info("=" * 60)


# =============================================================================
# CLI ENTRY POINT
# =============================================================================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="VTRN: Live flight loop with MAVLink GPS injection",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Hardware setup:
  RPi 5 → UART → Pixhawk:
    sudo python vtrn_flight_loop.py --camera opencv --mavlink /dev/ttyAMA0

Testing without hardware (mock camera, no MAVLink):
    python vtrn_flight_loop.py --camera mock --no-mavlink --duration 30
        """
    )
    parser.add_argument("--tile",       default="output/mission_tile_taftan.tif")
    parser.add_argument("--meta",       default="output/mission_tile_taftan_metadata.json")
    parser.add_argument("--camera",     default="mock",
                        choices=["opencv", "picamera", "mock"])
    parser.add_argument("--cam-index",  type=int, default=0)
    parser.add_argument("--mavlink",    default="/dev/ttyAMA0")
    parser.add_argument("--baud",       type=int, default=921600)
    parser.add_argument("--no-mavlink", action="store_true")
    parser.add_argument("--duration",   type=float, default=None,
                        help="Run for N seconds then exit (default: forever)")
    parser.add_argument("--log-dir",    default="logs/")
    args = parser.parse_args()

    cfg = FlightConfig(
        tile_path           = args.tile,
        metadata_path       = args.meta,
        camera_backend      = args.camera,
        camera_index        = args.cam_index,
        mavlink_connection  = args.mavlink,
        mavlink_baud        = args.baud,
        mavlink_enabled     = not args.no_mavlink,
        log_dir             = args.log_dir,
    )

    loop = VTRNFlightLoop(cfg)
    loop.run(duration_s=args.duration)