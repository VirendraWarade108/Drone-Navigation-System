"""
================================================================================
VTRN SYSTEM | MODULE 5: KALMAN FILTER POSITION SMOOTHER
================================================================================
Project:    Visual Terrain Relative Navigation (VTRN) — GPS-Denied Drone Nav
Authority:  Indian Army Defense PoC

PURPOSE:
    Fuses noisy VTRN position fixes (from NCC matching) with IMU dead-reckoning
    (accelerometer/gyro integration) to produce a smooth, continuous, and more
    accurate position estimate — even during frames where NCC matching fails or
    scores below the confidence threshold.

WHY A KALMAN FILTER?
    Raw VTRN fixes have three problems:
        1. NOISE: ±10–25m per fix from pixel quantisation + satellite error
        2. GAPS:  NCC may fail (cloud, smoke) → no fix for N seconds
        3. LATENCY: Matching takes 40–80ms → position lags behind true position

    The Kalman Filter solves all three:
        - NOISE:    Optimal weighted average of prediction vs measurement
        - GAPS:     IMU dead-reckoning propagates position during VTRN outages
        - LATENCY:  Prediction step runs at IMU frequency (100Hz), separate
                    from the slower VTRN fix rate (0.5–2Hz)

STATE VECTOR (6-dimensional):
    x = [lat, lon, v_lat, v_lon, a_lat, a_lon]ᵀ
    
    Where:
        lat, lon        = position in degrees (converted to metres internally)
        v_lat, v_lon    = velocity in m/s (North, East)
        a_lat, a_lon    = acceleration in m/s² (from IMU, used as input)

FILTER ARCHITECTURE:
    ┌─────────────────────────────────────────────────────────────┐
    │  IMU (100 Hz)   →  PREDICT step  →  State propagation       │
    │  VTRN Fix (2Hz) →  UPDATE  step  →  Measurement correction  │
    └─────────────────────────────────────────────────────────────┘

MATHEMATICAL FOUNDATIONS:
    Prediction:
        x̂ₖ⁻ = F × x̂ₖ₋₁ + B × uₖ        (state transition)
        Pₖ⁻  = F × Pₖ₋₁ × Fᵀ + Q         (covariance propagation)
    
    Update (when VTRN fix is available):
        K    = Pₖ⁻ × Hᵀ × (H × Pₖ⁻ × Hᵀ + R)⁻¹   (Kalman Gain)
        x̂ₖ  = x̂ₖ⁻ + K × (zₖ − H × x̂ₖ⁻)          (state correction)
        Pₖ  = (I − K × H) × Pₖ⁻                     (covariance update)
    
    Where:
        F = state transition matrix (kinematics: pos += vel×dt)
        B = control input matrix    (IMU acceleration → velocity change)
        Q = process noise covariance (model uncertainty)
        H = observation matrix      (we observe position, not velocity)
        R = measurement noise covariance (VTRN fix uncertainty ≈ 15m)
        K = Kalman Gain             (how much to trust measurement vs prediction)

DEPENDENCIES:
    pip install numpy scipy
================================================================================
"""

import time
import logging
from dataclasses import dataclass, field
from typing import Optional, Tuple, List

import numpy as np
from scipy.linalg import block_diag

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S"
)
log = logging.getLogger("VTRN.KalmanFilter")

# ── Earth geometry constants ───────────────────────────────────────────────────
# Used to convert lat/lon degrees ↔ metres for filter arithmetic.
# At ~29°N (Taftan region): 1° lat ≈ 111,132 m, 1° lon ≈ 97,304 m
METRES_PER_DEG_LAT = 111_132.0          # nearly constant globally
# lon_scale computed per-latitude: METRES_PER_DEG_LON = cos(lat) × 111,320


def metres_per_deg_lon(lat_deg: float) -> float:
    """Longitudinal scale factor at a given latitude."""
    return np.cos(np.radians(lat_deg)) * 111_320.0


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class IMUMeasurement:
    """
    A single IMU observation.
    Accelerations are in the body frame; for the PoC we assume nadir flight
    and body_frame ≈ NED frame. In production, rotate via DCM from attitude.
    """
    timestamp:    float   # Unix timestamp (seconds)
    accel_north:  float   # Body-frame acceleration, North component (m/s²)
    accel_east:   float   # Body-frame acceleration, East  component (m/s²)
    accel_down:   float   # Body-frame acceleration, Down  component (m/s²) — unused
    gyro_roll:    float   # Roll  rate (rad/s) — unused in 2D PoC
    gyro_pitch:   float   # Pitch rate (rad/s) — unused in 2D PoC
    gyro_yaw:     float   # Yaw   rate (rad/s) — unused in 2D PoC


@dataclass
class SmoothedFix:
    """
    Output of the Kalman filter: a smoothed, fused position estimate.
    More accurate than raw VTRN fixes and continuous (no gaps).
    """
    timestamp:        float
    latitude:         float    # Smoothed latitude  (WGS84 decimal degrees)
    longitude:        float    # Smoothed longitude (WGS84 decimal degrees)
    vel_north_mps:    float    # Estimated velocity North (m/s)
    vel_east_mps:     float    # Estimated velocity East  (m/s)
    std_lat_m:        float    # 1σ position uncertainty, North (metres)
    std_lon_m:        float    # 1σ position uncertainty, East  (metres)
    source:           str      # "VTRN+IMU" / "IMU_ONLY" / "INITIALISING"
    vtrn_score:       float    # NCC score of the update fix (0 if IMU-only)
    innovations_m:    Tuple[float, float] = (0.0, 0.0)  # residual at update


# =============================================================================
# KALMAN FILTER
# =============================================================================

class VTRNKalmanFilter:
    """
    Extended Kalman Filter fusing VTRN position fixes with IMU dead-reckoning.

    STATE VECTOR (6D):
        x[0] = Δlat_m   — displacement North from origin (metres)
        x[1] = Δlon_m   — displacement East  from origin (metres)
        x[2] = v_north  — velocity North (m/s)
        x[3] = v_east   — velocity East  (m/s)
        x[4] = a_north  — acceleration North (m/s²) — driven by IMU
        x[5] = a_east   — acceleration East  (m/s²) — driven by IMU

    We work in metres relative to an origin (first VTRN fix) to avoid
    floating-point precision loss in the covariance matrices when operating
    with degree-scale coordinates.
    """

    def __init__(
        self,
        vtrn_noise_m:       float = 15.0,   # VTRN fix 1σ uncertainty (metres)
        imu_accel_noise:    float = 0.05,   # IMU accelerometer noise (m/s²/√Hz)
        process_noise_pos:  float = 0.1,    # Model uncertainty, position (m/s²)
        process_noise_vel:  float = 0.5,    # Model uncertainty, velocity (m/s²)
        min_vtrn_score:     float = 0.55,   # Minimum NCC score to accept fix
    ):
        """
        Initialise the filter with noise parameters.

        Args:
            vtrn_noise_m:      Standard deviation of VTRN position fix (metres).
                               15m is conservative for 10m GSD Sentinel-2.
            imu_accel_noise:   Accelerometer noise density (m/s²/√Hz).
                               0.05 is typical for MEMS IMU (e.g. MPU-6050).
            process_noise_pos: Tuning parameter: how much the position can drift
                               beyond the kinematic model per second.
            process_noise_vel: Tuning parameter: how much velocity can change
                               beyond what the IMU reports per second.
            min_vtrn_score:    NCC scores below this are rejected as outliers.
        """
        # ── Noise parameters ──────────────────────────────────────────────────
        self.vtrn_noise_m    = vtrn_noise_m
        self.imu_noise       = imu_accel_noise
        self.q_pos           = process_noise_pos
        self.q_vel           = process_noise_vel
        self.min_vtrn_score  = min_vtrn_score

        # ── State: initialised at first VTRN fix ──────────────────────────────
        self.x: Optional[np.ndarray] = None   # State vector (6,)
        self.P: Optional[np.ndarray] = None   # Covariance matrix (6, 6)
        self.origin_lat: Optional[float] = None
        self.origin_lon: Optional[float] = None
        self.last_timestamp: Optional[float] = None
        self.is_initialised: bool = False

        # ── Observation matrix H: we observe [Δlat_m, Δlon_m] only ──────────
        # shape: (2, 6) — selects first two elements of state vector
        self.H = np.zeros((2, 6))
        self.H[0, 0] = 1.0   # observe Δlat_m
        self.H[1, 1] = 1.0   # observe Δlon_m

        # ── Measurement noise covariance R (2×2) ──────────────────────────────
        # Diagonal: VTRN fix variance in metres² (symmetric: same N and E)
        self.R = np.diag([vtrn_noise_m**2, vtrn_noise_m**2])

        # ── History for diagnostics ───────────────────────────────────────────
        self.fix_history: List[SmoothedFix] = []
        self.update_count = 0
        self.predict_count = 0
        self.reject_count = 0

        log.info(f"Kalman filter initialised:")
        log.info(f"  VTRN σ = {vtrn_noise_m}m | IMU noise = {imu_accel_noise} m/s²/√Hz")
        log.info(f"  Min NCC score for update: {min_vtrn_score}")

    # ── Internal utilities ────────────────────────────────────────────────────

    def _build_F(self, dt: float) -> np.ndarray:
        """
        State Transition Matrix F for time step dt.
        
        Implements constant-acceleration kinematics:
            pos += vel × dt + 0.5 × accel × dt²
            vel += accel × dt
            accel = accel  (held constant between IMU updates)

        Shape: (6, 6)
        """
        dt2_2 = 0.5 * dt * dt
        F = np.array([
            #  Δlat  Δlon  v_N   v_E   a_N   a_E
            [  1,    0,    dt,   0,    dt2_2, 0    ],  # Δlat
            [  0,    1,    0,    dt,   0,    dt2_2 ],  # Δlon
            [  0,    0,    1,    0,    dt,    0    ],  # v_N
            [  0,    0,    0,    1,    0,    dt    ],  # v_E
            [  0,    0,    0,    0,    1,    0    ],  # a_N
            [  0,    0,    0,    0,    0,    1    ],  # a_E
        ], dtype=float)
        return F

    def _build_Q(self, dt: float) -> np.ndarray:
        """
        Process Noise Covariance Q.
        
        Models uncertainty from:
            - IMU accelerometer noise (continuous-time spectral density)
            - Unmodelled forces (wind gusts, vibration)
        
        Uses the standard continuous white-noise acceleration model (CWAM):
            Q_pos = σ²_a × dt⁵/20  (for position)
            Q_vel = σ²_a × dt³/3   (for velocity)
            Q_acc = σ²_a × dt      (for acceleration)
        
        Combined with per-axis tuning parameters (q_pos, q_vel).
        """
        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt3 * dt
        dt5 = dt4 * dt

        # IMU-driven acceleration noise variance
        sigma_a2 = self.imu_noise ** 2

        # Build per-axis process noise (2D: North and East are independent)
        # Following CWAM (Constant White-noise Acceleration Model)
        q_1d = sigma_a2 * np.array([
            [dt5/20,  dt4/8,   dt3/6 ],   # pos-pos, pos-vel, pos-acc
            [dt4/8,   dt3/3,   dt2/2 ],   # vel-pos, vel-vel, vel-acc
            [dt3/6,   dt2/2,   dt    ],   # acc-pos, acc-vel, acc-acc
        ])

        # Add tuning noise to position and velocity rows
        q_1d[0, 0] += self.q_pos * dt2
        q_1d[1, 1] += self.q_vel * dt2

        # Block-diagonal: North and East are independent axes
        Q = block_diag(q_1d, q_1d)

        # Reorder from [lat, v_N, a_N, lon, v_E, a_E] → [lat, lon, v_N, v_E, a_N, a_E]
        idx = [0, 3, 1, 4, 2, 5]
        Q = Q[np.ix_(idx, idx)]
        return Q

    def _latlon_to_metres(self, lat: float, lon: float) -> Tuple[float, float]:
        """Convert WGS84 lat/lon to displacement metres from filter origin."""
        d_lat_m = (lat - self.origin_lat) * METRES_PER_DEG_LAT
        d_lon_m = (lon - self.origin_lon) * metres_per_deg_lon(self.origin_lat)
        return d_lat_m, d_lon_m

    def _metres_to_latlon(self, d_lat_m: float, d_lon_m: float) -> Tuple[float, float]:
        """Convert displacement metres from origin back to WGS84 lat/lon."""
        lat = self.origin_lat + d_lat_m / METRES_PER_DEG_LAT
        lon = self.origin_lon + d_lon_m / metres_per_deg_lon(self.origin_lat)
        return lat, lon

    # ── Public API ────────────────────────────────────────────────────────────

    def initialise(self, lat: float, lon: float, timestamp: float) -> None:
        """
        Initialise the filter at the first reliable VTRN fix.
        
        Sets the origin, state vector to zero (at origin), and covariance P
        to large initial uncertainty (we know position roughly, velocity unknown).
        """
        self.origin_lat    = lat
        self.origin_lon    = lon
        self.last_timestamp = timestamp

        # Initial state: at origin, zero velocity and acceleration
        self.x = np.zeros(6)

        # Initial covariance: position known to ~VTRN accuracy,
        # velocity and acceleration completely unknown initially
        self.P = np.diag([
            self.vtrn_noise_m**2,   # Δlat uncertainty
            self.vtrn_noise_m**2,   # Δlon uncertainty
            25.0**2,                 # v_N uncertainty (25 m/s = very unsure)
            25.0**2,                 # v_E uncertainty
            5.0**2,                  # a_N uncertainty (5 m/s²)
            5.0**2,                  # a_E uncertainty
        ])

        self.is_initialised = True
        log.info(f"Kalman filter initialised at: {lat:.6f}°N, {lon:.6f}°E")

    def predict(self, imu: IMUMeasurement) -> Optional[SmoothedFix]:
        """
        PREDICTION STEP: Propagate state forward using IMU accelerations.
        
        Called at IMU frequency (typically 50–200 Hz).
        Even without a VTRN fix, this provides a smooth position estimate
        by integrating acceleration → velocity → position.
        
        The IMU accelerations act as a CONTROL INPUT (not measurement),
        because they are assumed to be ground-truth forces on the vehicle.
        Noise in the IMU is captured in the process noise Q.

        Args:
            imu: IMUMeasurement from the drone's onboard IMU

        Returns:
            SmoothedFix with source="IMU_ONLY", or None if not yet initialised
        """
        if not self.is_initialised:
            return None

        dt = imu.timestamp - self.last_timestamp
        if dt <= 0 or dt > 5.0:
            # Protect against time jumps (startup, clock glitch)
            log.warning(f"Unusual dt={dt:.3f}s, skipping IMU predict step")
            self.last_timestamp = imu.timestamp
            return None

        self.last_timestamp = imu.timestamp
        self.predict_count += 1

        # ── Build dynamic matrices ─────────────────────────────────────────────
        F = self._build_F(dt)
        Q = self._build_Q(dt)

        # ── IMU as control input (acceleration terms in state) ─────────────────
        # We update the acceleration components of the state with IMU readings,
        # then let the kinematic model propagate position and velocity.
        # This is equivalent to the control input Bu = [0,0,0,0,a_N,a_E]ᵀ
        self.x[4] = imu.accel_north   # update North acceleration
        self.x[5] = imu.accel_east    # update East  acceleration

        # ── Kalman predict equations ───────────────────────────────────────────
        self.x = F @ self.x            # x̂⁻ = F × x̂
        self.P = F @ self.P @ F.T + Q  # P⁻ = F × P × Fᵀ + Q

        # ── Convert state to output ────────────────────────────────────────────
        lat, lon = self._metres_to_latlon(self.x[0], self.x[1])
        std_lat_m = np.sqrt(max(0, self.P[0, 0]))
        std_lon_m = np.sqrt(max(0, self.P[1, 1]))

        return SmoothedFix(
            timestamp     = imu.timestamp,
            latitude      = lat,
            longitude     = lon,
            vel_north_mps = self.x[2],
            vel_east_mps  = self.x[3],
            std_lat_m     = std_lat_m,
            std_lon_m     = std_lon_m,
            source        = "IMU_ONLY",
            vtrn_score    = 0.0,
        )

    def update(
        self,
        lat:        float,
        lon:        float,
        timestamp:  float,
        vtrn_score: float,
        vtrn_noise_override_m: Optional[float] = None
    ) -> Optional[SmoothedFix]:
        """
        UPDATE STEP: Correct the state estimate using a new VTRN position fix.
        
        Called at VTRN fix frequency (typically 0.5–2 Hz).
        
        The Kalman Gain K determines how much to trust the new measurement vs
        the existing prediction. High K → trust measurement; Low K → trust model.
        
        INNOVATION GATING:
            If the VTRN fix is far from the prediction (large innovation),
            it's likely an outlier (wrong NCC match). We gate it using the
            Mahalanobis distance: if d² > threshold, reject the fix.

        Args:
            lat, lon:    VTRN position fix (WGS84 decimal degrees)
            timestamp:   Unix timestamp of the fix
            vtrn_score:  NCC confidence score (0–1)
            vtrn_noise_override_m: Override measurement noise (e.g. scale by score)

        Returns:
            SmoothedFix with source="VTRN+IMU", or None if rejected/not initialised
        """
        if not self.is_initialised:
            # Bootstrap: use first fix to initialise filter
            self.initialise(lat, lon, timestamp)
            return SmoothedFix(
                timestamp=timestamp, latitude=lat, longitude=lon,
                vel_north_mps=0.0, vel_east_mps=0.0,
                std_lat_m=self.vtrn_noise_m, std_lon_m=self.vtrn_noise_m,
                source="INITIALISING", vtrn_score=vtrn_score,
            )

        # ── Reject low-confidence fixes ────────────────────────────────────────
        if vtrn_score < self.min_vtrn_score:
            log.warning(f"VTRN fix rejected: score={vtrn_score:.3f} < {self.min_vtrn_score}")
            self.reject_count += 1
            return None

        # ── Adaptive measurement noise ─────────────────────────────────────────
        # Scale measurement noise inversely with NCC score:
        #   high score (0.9) → low noise (trust the fix)
        #   low  score (0.6) → high noise (be sceptical)
        if vtrn_noise_override_m is not None:
            noise_m = vtrn_noise_override_m
        else:
            # Linear scaling: noise_m = base_noise / score
            noise_m = self.vtrn_noise_m / max(0.1, vtrn_score)
        R_adaptive = np.diag([noise_m**2, noise_m**2])

        # ── Convert VTRN fix to metres from origin ─────────────────────────────
        z_lat_m, z_lon_m = self._latlon_to_metres(lat, lon)
        z = np.array([z_lat_m, z_lon_m])   # measurement vector

        # ── Innovation (residual): difference between measurement and prediction
        y = z - self.H @ self.x            # shape: (2,)

        # ── Innovation covariance ──────────────────────────────────────────────
        S = self.H @ self.P @ self.H.T + R_adaptive   # shape: (2, 2)

        # ── INNOVATION GATE: Mahalanobis distance check ────────────────────────
        # d² = yᵀ × S⁻¹ × y
        # For a 2D measurement, the 99.7% chi-squared gate at 2 DOF ≈ 11.35
        # (equivalent to 3σ in each dimension)
        try:
            S_inv = np.linalg.inv(S)
            mahal_d2 = float(y.T @ S_inv @ y)
        except np.linalg.LinAlgError:
            log.warning("Singular innovation covariance — rejecting fix")
            return None

        GATE_THRESHOLD_D2 = 11.35  # 99.7% confidence gate (chi² with 2 DOF)
        if mahal_d2 > GATE_THRESHOLD_D2:
            log.warning(
                f"VTRN fix gated as outlier: Mahalanobis d²={mahal_d2:.1f} > {GATE_THRESHOLD_D2}"
                f" (innovation: ΔN={y[0]:.1f}m, ΔE={y[1]:.1f}m)"
            )
            self.reject_count += 1
            return None

        # ── Kalman Gain ────────────────────────────────────────────────────────
        K = self.P @ self.H.T @ S_inv    # shape: (6, 2)

        # ── State update ───────────────────────────────────────────────────────
        self.x = self.x + K @ y          # x̂ = x̂⁻ + K(z − Hx̂⁻)

        # ── Covariance update (Joseph form — numerically stable) ───────────────
        I_KH = np.eye(6) - K @ self.H   # (I − KH)
        self.P = I_KH @ self.P @ I_KH.T + K @ R_adaptive @ K.T

        self.update_count += 1
        self.last_timestamp = timestamp

        # ── Convert filtered state back to lat/lon ─────────────────────────────
        lat_smooth, lon_smooth = self._metres_to_latlon(self.x[0], self.x[1])
        std_lat_m = np.sqrt(max(0, self.P[0, 0]))
        std_lon_m = np.sqrt(max(0, self.P[1, 1]))

        fix = SmoothedFix(
            timestamp      = timestamp,
            latitude       = lat_smooth,
            longitude      = lon_smooth,
            vel_north_mps  = self.x[2],
            vel_east_mps   = self.x[3],
            std_lat_m      = std_lat_m,
            std_lon_m      = std_lon_m,
            source         = "VTRN+IMU",
            vtrn_score     = vtrn_score,
            innovations_m  = (float(y[0]), float(y[1])),
        )
        self.fix_history.append(fix)

        log.info(
            f"KF update: ({lat_smooth:.6f}°N, {lon_smooth:.6f}°E) "
            f"σ=({std_lat_m:.1f}m, {std_lon_m:.1f}m) "
            f"NCC={vtrn_score:.3f} innov=({y[0]:.1f},{y[1]:.1f})m"
        )
        return fix

    def get_diagnostics(self) -> dict:
        """Returns filter health statistics for telemetry/logging."""
        return {
            "is_initialised" : self.is_initialised,
            "update_count"   : self.update_count,
            "predict_count"  : self.predict_count,
            "reject_count"   : self.reject_count,
            "acceptance_rate": (
                self.update_count / max(1, self.update_count + self.reject_count)
            ),
            "current_std_m"  : (
                float(np.sqrt(self.P[0, 0])) if self.P is not None else None,
                float(np.sqrt(self.P[1, 1])) if self.P is not None else None,
            ),
        }


# =============================================================================
# SIMULATION / DEMO
# =============================================================================

def simulate_vtrn_mission():
    """
    Simulates a 60-second GPS-denied mission over the Taftan AO.
    
    Demonstrates:
        - Filter initialisation from first VTRN fix
        - Continuous position estimation from IMU (predict steps)
        - Periodic VTRN updates with varying confidence scores
        - Outage handling (seconds 20-30: no VTRN fixes, IMU only)
        - Outlier rejection (one corrupted fix injected)
    """
    log.info("=" * 60)
    log.info("Kalman Filter Simulation — 60s GPS-Denied Mission")
    log.info("AO: Taftan / Mirjaveh Border Region")
    log.info("=" * 60)

    # ── Initialise filter ─────────────────────────────────────────────────────
    kf = VTRNKalmanFilter(
        vtrn_noise_m    = 15.0,   # Sentinel-2 10m GSD → ±15m fix accuracy
        imu_accel_noise = 0.05,   # Typical MEMS IMU
        min_vtrn_score  = 0.55,
    )

    # True trajectory: drone flies Northeast at ~8 m/s (28.8 km/h)
    true_vel_north = 6.0   # m/s
    true_vel_east  = 5.5   # m/s
    start_lat, start_lon = 28.9500, 61.8000
    t0 = time.time()

    imu_hz   = 50    # 50 Hz IMU
    vtrn_hz  = 0.5   # VTRN fix every 2 seconds
    sim_secs = 60    # total simulation duration

    fixes_output = []

    for step in range(sim_secs * imu_hz):
        t_now = t0 + step / imu_hz
        t_rel = step / imu_hz

        # ── Simulate true position ─────────────────────────────────────────────
        true_d_north_m = true_vel_north * t_rel
        true_d_east_m  = true_vel_east  * t_rel
        true_lat = start_lat + true_d_north_m / METRES_PER_DEG_LAT
        true_lon = start_lon + true_d_east_m  / metres_per_deg_lon(start_lat)

        # ── IMU predict step (every step at 50 Hz) ─────────────────────────────
        # Simulate IMU: true acceleration ≈ 0 (constant velocity) + noise
        imu = IMUMeasurement(
            timestamp   = t_now,
            accel_north = 0.0 + np.random.normal(0, 0.05),
            accel_east  = 0.0 + np.random.normal(0, 0.05),
            accel_down  = 9.81 + np.random.normal(0, 0.02),  # gravity
            gyro_roll=0, gyro_pitch=0, gyro_yaw=0,
        )
        smoothed = kf.predict(imu)

        # ── VTRN update step (every 2 seconds = every 100 IMU steps) ──────────
        is_vtrn_step = (step % int(imu_hz / vtrn_hz) == 0)
        vtrn_outage  = 20.0 <= t_rel <= 30.0   # simulate 10s outage (cloud)

        if is_vtrn_step and not vtrn_outage:
            # Simulate VTRN fix: true position + Gaussian noise ±12m
            fix_lat = true_lat + np.random.normal(0, 12) / METRES_PER_DEG_LAT
            fix_lon = true_lon + np.random.normal(0, 12) / metres_per_deg_lon(start_lat)

            # Inject one outlier at t=40s (e.g. NCC matched wrong feature)
            if 39.5 < t_rel < 40.5:
                fix_lat += 150 / METRES_PER_DEG_LAT   # 150m off
                fix_lon += 150 / metres_per_deg_lon(start_lat)
                ncc_score = 0.61   # just above threshold — but gating should catch it
                log.info(f"  [t={t_rel:.0f}s] *** Injecting outlier fix ***")
            else:
                ncc_score = np.random.uniform(0.72, 0.94)

            smoothed = kf.update(fix_lat, fix_lon, t_now, ncc_score)

            if smoothed and smoothed.source == "VTRN+IMU":
                err_n = (smoothed.latitude  - true_lat) * METRES_PER_DEG_LAT
                err_e = (smoothed.longitude - true_lon) * metres_per_deg_lon(start_lat)
                err_m = np.sqrt(err_n**2 + err_e**2)
                fixes_output.append({
                    "t_s"       : round(t_rel, 1),
                    "true_lat"  : round(true_lat, 7),
                    "true_lon"  : round(true_lon, 7),
                    "kf_lat"    : round(smoothed.latitude, 7),
                    "kf_lon"    : round(smoothed.longitude, 7),
                    "error_m"   : round(err_m, 2),
                    "std_m"     : round(smoothed.std_lat_m, 2),
                    "source"    : smoothed.source,
                    "ncc_score" : round(ncc_score, 3),
                })
        elif is_vtrn_step and vtrn_outage:
            log.info(f"  [t={t_rel:.0f}s] VTRN OUTAGE — IMU dead-reckoning only")

    # ── Summary ───────────────────────────────────────────────────────────────
    diag = kf.get_diagnostics()
    log.info("\n" + "=" * 60)
    log.info("SIMULATION COMPLETE")
    log.info(f"  Updates accepted : {diag['update_count']}")
    log.info(f"  Updates rejected : {diag['reject_count']}")
    log.info(f"  Acceptance rate  : {diag['acceptance_rate']*100:.1f}%")
    log.info(f"  Final σ          : {diag['current_std_m'][0]:.2f}m (N), "
             f"{diag['current_std_m'][1]:.2f}m (E)")

    if fixes_output:
        errors = [f["error_m"] for f in fixes_output]
        log.info(f"  Position error   : mean={np.mean(errors):.1f}m  "
                 f"max={np.max(errors):.1f}m  min={np.min(errors):.1f}m")
        log.info(f"  Sample fixes (every 10s):")
        for f in fixes_output[::5]:
            log.info(f"    t={f['t_s']:5.1f}s | "
                     f"({f['kf_lat']:.6f}°N, {f['kf_lon']:.6f}°E) | "
                     f"err={f['error_m']:5.1f}m | σ={f['std_m']}m | "
                     f"{f['source']}")
    log.info("=" * 60)
    return fixes_output


if __name__ == "__main__":
    np.random.seed(42)   # Reproducible simulation
    simulate_vtrn_mission()