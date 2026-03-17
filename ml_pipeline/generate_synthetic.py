"""
generate_synthetic.py
=====================
Generates synthetic stall-anomaly training data for the CubeSAT demo.

Demo scenarios:
  1. Duty-cycle step stall  -- duty cycle ramps but turntable doesn't move
  2. Magnetorquer stall     -- magnetorquers at max torque but no rotation
  3. Sun-following stall    -- sun-following mode active but turntable held
  4. Solar sensor dropout   -- sun source lost during active sun-following

Key physics modeled for NORMAL behavior:
  - Reaction wheel provides IMPULSE not sustained force: stepping duty to 50%
    causes a burst of acceleration, then the ESAT coasts and friction slows
    it back to ~0. This is NORMAL -- speed decaying to 0 at moderate/low
    duty cycles is NOT an anomaly.
  - A TRUE stall is when the turntable is physically HELD while the reaction
    wheel is actively driving: high duty cycle sustained AND speed stays at 0
    AND angles don't change.

Normal counterparts are generated for each scenario so the model learns the
difference between natural coast-down (normal) vs physical resistance (anomaly).
"""

import numpy as np
import pandas as pd
from typing import List, Tuple

# ADCS columns in the order that get_packet_df returns them
ADCS_COLS = [
    "PACKET_TIMESECONDS",
    "label",
    "session",
    "ADCS_RUN_MODE",
    "ADCS_TARGET_ATTITUDE",
    "ADCS_MAGNETIC_ANGLE",
    "ADCS_SOLAR_ANGLE",
    "ADCS_SOLAR_SENSOR_X_PLUS",
    "ADCS_SOLAR_SENSOR_Y_PLUS",
    "ADCS_SOLAR_SENSOR_X_MINUS",
    "ADCS_SOLAR_SENSOR_Y_MINUS",
    "ADCS_ROTATIONAL_SPEED",
    "ADCS_ATTITUDE_CONTROLLER_PROPORTIONAL_GAIN",
    "ADCS_ATTITUDE_CONTROLLER_INTEGRAL_GAIN",
    "ADCS_ATTITUDE_CONTROLLER_DERIVATIVE_GAIN",
    "ADCS_ATTITUDE_CONTROLLER_GYROSCOPE_USAGE",
    "ADCS_ACTUATOR",
    "ADCS_ATTITUDE_CONTROLLER_ERROR_DEADBAND",
    "ADCS_ATTITUDE_CONTROLLER_ERROR_DERIVATIVE_DEADBAND",
    "ADCS_ATTITUDE_CONTROLLER_DETUMBLING_THRESHOLD",
    "ADCS_WHEEL_DUTY_CYCLE",
    "ADCS_WHEEL_SPEED",
    "ADCS_WHEEL_CONTROLLER_PROPORTIONAL_GAIN",
    "ADCS_WHEEL_CONTROLLER_INTEGRAL_GAIN",
    "ADCS_WHEEL_CONTROLLER_DERIVATIVE_GAIN",
    "ADCS_MAGNETORQUER_ENABLE_DRIVER",
    "ADCS_MAGNETORQUER_XPOLARITY",
    "ADCS_MAGNETORQUER_YPOLARITY",
    "ADCS_GYROSCOPE_ERROR",
    "ADCS_MAGNETOMETER_ERROR",
]

# Typical baseline values observed from real telemetry
BASELINE_DEFAULTS = {
    "ADCS_RUN_MODE": "Manual",
    "ADCS_TARGET_ATTITUDE": 0.0,
    "ADCS_ATTITUDE_CONTROLLER_PROPORTIONAL_GAIN": 0.0,
    "ADCS_ATTITUDE_CONTROLLER_INTEGRAL_GAIN": 0.0,
    "ADCS_ATTITUDE_CONTROLLER_DERIVATIVE_GAIN": 0.0,
    "ADCS_ATTITUDE_CONTROLLER_GYROSCOPE_USAGE": 0.0,
    "ADCS_ACTUATOR": 0.0,
    "ADCS_ATTITUDE_CONTROLLER_ERROR_DEADBAND": 0.0,
    "ADCS_ATTITUDE_CONTROLLER_ERROR_DERIVATIVE_DEADBAND": 0.0,
    "ADCS_ATTITUDE_CONTROLLER_DETUMBLING_THRESHOLD": 0.0,
    "ADCS_WHEEL_CONTROLLER_PROPORTIONAL_GAIN": 0.0,
    "ADCS_WHEEL_CONTROLLER_INTEGRAL_GAIN": 0.0,
    "ADCS_WHEEL_CONTROLLER_DERIVATIVE_GAIN": 0.0,
    "ADCS_MAGNETORQUER_ENABLE_DRIVER": 0.0,
    "ADCS_MAGNETORQUER_XPOLARITY": 0.0,
    "ADCS_MAGNETORQUER_YPOLARITY": 0.0,
    "ADCS_GYROSCOPE_ERROR": 0.0,
    "ADCS_MAGNETOMETER_ERROR": 0.0,
    "ADCS_SOLAR_SENSOR_X_PLUS": 0.0,
    "ADCS_SOLAR_SENSOR_Y_PLUS": 0.0,
    "ADCS_SOLAR_SENSOR_X_MINUS": 0.0,
    "ADCS_SOLAR_SENSOR_Y_MINUS": 0.0,
}

# Sample rate for synthetic data (5 Hz to match real 5Hz data)
SAMPLE_RATE = 5.0
DT = 1.0 / SAMPLE_RATE

# Noise levels
SPEED_NOISE_STD = 0.3       # deg/s noise on stalled rotational speed
ANGLE_NOISE_STD = 0.2       # degree noise on angles
DUTY_NOISE_STD = 0.1        # duty cycle noise

# Physics: friction decay time constant (seconds).
# The reaction wheel gives an impulse; the ESAT then coasts and friction
# decays the rotational speed back toward zero.  At lower duty cycles this
# decay is fast enough that speed reaches ~0 -- that is NORMAL.
FRICTION_TAU = 3.0   # seconds -- speed halves roughly every 2 s
IMPULSE_SCALE = 0.6  # deg/s per % duty-cycle (peak acceleration)


def _make_base_df(n_samples: int, session: str, label: int, t_offset: float = 0.0) -> pd.DataFrame:
    """Create a base DataFrame with default values and timestamps."""
    df = pd.DataFrame(columns=ADCS_COLS)
    df["PACKET_TIMESECONDS"] = np.arange(n_samples) * DT + t_offset
    df["session"] = session
    df["label"] = label

    for col, val in BASELINE_DEFAULTS.items():
        df[col] = val

    # Start with a static angle (will be updated per scenario)
    df["ADCS_MAGNETIC_ANGLE"] = 248.0
    df["ADCS_SOLAR_ANGLE"] = 75.0
    df["ADCS_ROTATIONAL_SPEED"] = 0.0
    df["ADCS_WHEEL_SPEED"] = 0.0
    df["ADCS_WHEEL_DUTY_CYCLE"] = 0.0

    return df


def _simulate_impulse_physics(duty_profile: np.ndarray) -> np.ndarray:
    """Simulate realistic ESAT rotational speed from a duty-cycle profile.

    The reaction wheel applies an IMPULSE (torque) proportional to the change
    in duty cycle.  The ESAT then coasts, decelerating due to friction.
    At low/moderate duty the speed naturally decays back to ~0.
    At high sustained duty the speed stays elevated.

    This matches the real hardware: step to 50 -> burst of speed -> coast to 0.
    """
    n = len(duty_profile)
    speed = np.zeros(n)
    decay = np.exp(-DT / FRICTION_TAU)  # per-sample decay factor

    for i in range(1, n):
        # Torque proportional to current duty cycle (continuous drive)
        # But friction fights it: net acceleration only when duty overcomes friction
        drive_force = duty_profile[i] * IMPULSE_SCALE * DT
        # Friction opposes motion
        friction = speed[i-1] * (1.0 - decay)
        speed[i] = speed[i-1] + drive_force - friction

    # Add sensor noise
    speed += np.random.normal(0, 1.5, n)
    return speed


def _add_normal_rotation(df: pd.DataFrame, duty_profile: np.ndarray) -> pd.DataFrame:
    """Given a duty cycle profile, simulate normal turntable response with
    realistic impulse physics: speed bursts on duty changes then decays."""
    df = df.copy()
    n = len(df)
    df["ADCS_WHEEL_DUTY_CYCLE"] = duty_profile + np.random.normal(0, DUTY_NOISE_STD, n)

    speed = _simulate_impulse_physics(duty_profile)
    df["ADCS_ROTATIONAL_SPEED"] = speed

    # Wheel speed correlates with duty cycle (RPM) -- motor always runs
    wheel_speed = duty_profile * 80.0 + np.random.normal(0, 20.0, n)
    wheel_speed = np.clip(wheel_speed, 0, 8100)
    df["ADCS_WHEEL_SPEED"] = wheel_speed

    # Angles change based on actual rotational speed
    base_mag = 248.0
    cumulative_rotation = np.cumsum(speed * DT)
    df["ADCS_MAGNETIC_ANGLE"] = (base_mag + cumulative_rotation) % 360
    df["ADCS_MAGNETIC_ANGLE"] += np.random.normal(0, ANGLE_NOISE_STD, n)
    df["ADCS_MAGNETIC_ANGLE"] = df["ADCS_MAGNETIC_ANGLE"] % 360

    base_solar = 75.0
    df["ADCS_SOLAR_ANGLE"] = (base_solar + cumulative_rotation * 0.9) % 360
    df["ADCS_SOLAR_ANGLE"] += np.random.normal(0, ANGLE_NOISE_STD, n)
    df["ADCS_SOLAR_ANGLE"] = df["ADCS_SOLAR_ANGLE"] % 360

    return df


def _add_stall(df: pd.DataFrame, duty_profile: np.ndarray) -> pd.DataFrame:
    """Given a duty cycle profile, simulate a stalled turntable (physically held)."""
    df = df.copy()
    n = len(df)
    df["ADCS_WHEEL_DUTY_CYCLE"] = duty_profile + np.random.normal(0, DUTY_NOISE_STD, n)

    # Rotational speed stays near zero despite duty cycle (physically held)
    df["ADCS_ROTATIONAL_SPEED"] = np.random.normal(0, SPEED_NOISE_STD, n)

    # Wheel motor still tries to spin but turntable doesn't move
    wheel_speed = duty_profile * 30.0 + np.random.normal(0, 15.0, n)
    wheel_speed = np.clip(wheel_speed, 0, 4000)
    df["ADCS_WHEEL_SPEED"] = wheel_speed

    # Angles stay static (turntable not rotating)
    base_mag = 248.0 + np.random.normal(0, ANGLE_NOISE_STD, n)
    df["ADCS_MAGNETIC_ANGLE"] = base_mag % 360
    base_solar = 75.0 + np.random.normal(0, ANGLE_NOISE_STD, n)
    df["ADCS_SOLAR_ANGLE"] = base_solar % 360

    return df


# ---- Scenario 1: Duty Cycle Step Stall -----------------------------------------

def _duty_step_profile(n_samples: int, steps: List[Tuple[float, float]]) -> np.ndarray:
    """Create a duty cycle profile with step changes."""
    profile = np.zeros(n_samples)
    for start_frac, duty in steps:
        start_idx = int(start_frac * n_samples)
        profile[start_idx:] = duty
    return profile


def generate_duty_step_scenarios() -> List[pd.DataFrame]:
    """Generate duty-cycle step-up/down scenarios.

    CRITICAL: includes many NORMAL coast-down scenarios where speed decays
    to 0 at moderate duty -- the model must learn this is NOT an anomaly.
    """
    scenarios = []
    rng = np.random.RandomState(42)

    # Step profiles for stall scenarios (duty >= 30% sustained)
    stall_profiles = [
        # High duty sustained -- stall IS anomalous here
        [(0.0, 0), (0.1, 25), (0.35, 50), (0.6, 65)],
        [(0.0, 0), (0.05, 65), (0.9, 65), (0.95, 0)],
        [(0.0, 0), (0.1, 50), (0.5, 50), (0.7, 50)],
        # 30% duty stall -- borderline but should still be detected
        [(0.0, 0), (0.1, 30), (0.9, 30)],
        [(0.0, 0), (0.1, 30), (0.4, 40), (0.7, 50)],
        [(0.0, 0), (0.05, 35), (0.5, 35), (0.6, 45), (0.9, 45)],
    ]

    # Normal coast-down profiles -- speed going to 0 is EXPECTED here
    coastdown_profiles = [
        # Step up then step down -- coasts to 0
        [(0.0, 0), (0.1, 50), (0.3, 50), (0.4, 30), (0.7, 30), (0.9, 0)],
        [(0.0, 0), (0.1, 25), (0.4, 25), (0.5, 0)],
        [(0.0, 0), (0.05, 50), (0.15, 50), (0.2, 25), (0.4, 25), (0.5, 0), (0.6, 50), (0.7, 50), (0.75, 25), (0.9, 0)],
        # Rapid steps -- speed bursts then decays between each step
        [(0.0, 0), (0.1, 25), (0.25, 50), (0.4, 65), (0.55, 50), (0.7, 25), (0.85, 0)],
        # Low duty for extended period -- speed is near 0 the whole time
        [(0.0, 0), (0.1, 15), (0.9, 15), (0.95, 0)],
        [(0.0, 0), (0.1, 20), (0.5, 20), (0.6, 10), (0.9, 10)],
        # Step to moderate, hold, step to low -- classic coast-down
        [(0.0, 0), (0.1, 40), (0.3, 40), (0.4, 20), (0.7, 20), (0.8, 0)],
        [(0.0, 0), (0.05, 50), (0.2, 50), (0.25, 30), (0.5, 30), (0.6, 15), (0.8, 15), (0.9, 0)],
    ]

    # Generate NORMAL coast-down scenarios (these must NOT be flagged)
    for i, steps in enumerate(coastdown_profiles):
        duration_s = rng.uniform(60, 120)
        n_samples = int(duration_s * SAMPLE_RATE)
        profile = _duty_step_profile(n_samples, steps)

        df = _make_base_df(n_samples, f"synth_coastdown_normal_{i}", label=0)
        df = _add_normal_rotation(df, profile)
        scenarios.append(df)

    # Generate stall scenarios (anomaly) and their normal counterparts
    for i, steps in enumerate(stall_profiles):
        duration_s = rng.uniform(60, 120)
        n_samples = int(duration_s * SAMPLE_RATE)
        profile = _duty_step_profile(n_samples, steps)

        # Normal version
        df_normal = _make_base_df(n_samples, f"synth_duty_step_normal_{i}", label=0)
        df_normal = _add_normal_rotation(df_normal, profile)
        scenarios.append(df_normal)

        # Stall version -- only label as anomaly when duty >= 30% (sustained)
        df_stall = _make_base_df(n_samples, f"synth_duty_step_stall_{i}", label=0)
        df_stall = _add_stall(df_stall, profile)
        # Only high sustained duty + stall is anomalous
        df_stall.loc[profile >= 30, "label"] = 1
        scenarios.append(df_stall)

        # Mixed: normal operation then stall mid-way (only during high duty)
        stall_start = int(0.3 * n_samples)
        stall_end = int(0.8 * n_samples)

        df_normal_part = _add_normal_rotation(
            _make_base_df(stall_start, "tmp", label=0),
            profile[:stall_start]
        )
        df_stall_part = _add_stall(
            _make_base_df(stall_end - stall_start, "tmp", label=0, t_offset=stall_start * DT),
            profile[stall_start:stall_end]
        )
        # Only label stall rows where duty is high enough
        stall_duty = profile[stall_start:stall_end]
        df_stall_part.loc[stall_duty >= 30, "label"] = 1

        n_recovery = n_samples - stall_end
        df_recovery = _add_normal_rotation(
            _make_base_df(n_recovery, "tmp", label=0, t_offset=stall_end * DT),
            profile[stall_end:]
        )

        df_mixed = pd.concat([df_normal_part, df_stall_part, df_recovery], ignore_index=True)
        df_mixed["session"] = f"synth_duty_step_mixed_{i}"
        df_mixed["PACKET_TIMESECONDS"] = np.arange(len(df_mixed)) * DT
        scenarios.append(df_mixed)

    return scenarios


# ---- Scenario 2: Magnetorquer Stall -------------------------------------------

def generate_magnetorquer_scenarios() -> List[pd.DataFrame]:
    """Generate magnetorquer max-torque stall scenarios."""
    scenarios = []
    rng = np.random.RandomState(43)

    mag_configs = [
        (1.0, 0.0),   # X only positive
        (0.0, 1.0),   # Y only positive
        (1.0, 1.0),   # Both positive
        (-1.0, 0.0),  # X negative
        (1.0, -1.0),  # X pos, Y neg
    ]

    for i, (xpol, ypol) in enumerate(mag_configs):
        duration_s = rng.uniform(40, 80)
        n_samples = int(duration_s * SAMPLE_RATE)
        enable_start = int(0.1 * n_samples)

        # Normal: magnetorquers cause rotation
        df_normal = _make_base_df(n_samples, f"synth_mag_normal_{i}", label=0)
        df_normal.loc[enable_start:, "ADCS_MAGNETORQUER_ENABLE_DRIVER"] = 1.0
        df_normal.loc[enable_start:, "ADCS_MAGNETORQUER_XPOLARITY"] = xpol
        df_normal.loc[enable_start:, "ADCS_MAGNETORQUER_YPOLARITY"] = ypol
        df_normal["ADCS_RUN_MODE"] = "Magnetorquer"
        df_normal["ADCS_ACTUATOR"] = 2.0

        torque = np.sqrt(xpol**2 + ypol**2) * 15.0
        speed = np.zeros(n_samples)
        for j in range(enable_start, n_samples):
            speed[j] = min(speed[j-1] + torque * DT * 0.3, torque)
        speed += np.random.normal(0, 1.0, n_samples)
        speed[:enable_start] = np.random.normal(0, 0.3, enable_start)
        df_normal["ADCS_ROTATIONAL_SPEED"] = speed

        cumrot = np.cumsum(speed * DT)
        df_normal["ADCS_MAGNETIC_ANGLE"] = (248.0 + cumrot) % 360
        df_normal["ADCS_SOLAR_ANGLE"] = (75.0 + cumrot * 0.9) % 360
        scenarios.append(df_normal)

        # Stall: magnetorquers at max torque but turntable held
        df_stall = _make_base_df(n_samples, f"synth_mag_stall_{i}", label=0)
        df_stall.loc[enable_start:, "ADCS_MAGNETORQUER_ENABLE_DRIVER"] = 1.0
        df_stall.loc[enable_start:, "ADCS_MAGNETORQUER_XPOLARITY"] = xpol
        df_stall.loc[enable_start:, "ADCS_MAGNETORQUER_YPOLARITY"] = ypol
        df_stall["ADCS_RUN_MODE"] = "Magnetorquer"
        df_stall["ADCS_ACTUATOR"] = 2.0

        df_stall["ADCS_ROTATIONAL_SPEED"] = np.random.normal(0, SPEED_NOISE_STD, n_samples)
        df_stall["ADCS_MAGNETIC_ANGLE"] = 248.0 + np.random.normal(0, ANGLE_NOISE_STD, n_samples)
        df_stall["ADCS_MAGNETIC_ANGLE"] = df_stall["ADCS_MAGNETIC_ANGLE"] % 360
        df_stall["ADCS_SOLAR_ANGLE"] = 75.0 + np.random.normal(0, ANGLE_NOISE_STD, n_samples)
        df_stall["ADCS_SOLAR_ANGLE"] = df_stall["ADCS_SOLAR_ANGLE"] % 360

        df_stall.loc[enable_start:, "label"] = 1
        scenarios.append(df_stall)

    return scenarios


# ---- Scenario 3: Sun-Following with Solar Sensor Dropout ----------------------

def _generate_solar_sensor_values(angle: np.ndarray, sun_present: np.ndarray,
                                   rng: np.random.RandomState) -> dict:
    """Generate realistic solar sensor readings.

    When sun_present=1: sensors respond to angle (X+ ~ cos, Y+ ~ sin, etc.)
    When sun_present=0: all sensors drop to ~0 (sun source unplugged).
    """
    n = len(angle)
    base_intensity = 400.0  # typical reading when facing sun

    x_plus = np.clip(np.cos(np.radians(angle)) * base_intensity + rng.normal(0, 10, n), 0, 1000)
    y_plus = np.clip(np.sin(np.radians(angle)) * base_intensity + rng.normal(0, 10, n), 0, 1000)
    x_minus = np.clip(-np.cos(np.radians(angle)) * base_intensity * 0.3 + rng.normal(0, 5, n), 0, 1000)
    y_minus = np.clip(-np.sin(np.radians(angle)) * base_intensity * 0.3 + rng.normal(0, 5, n), 0, 1000)

    # Zero out sensors when sun is not present
    no_sun = sun_present == 0
    x_plus[no_sun] = rng.normal(0, 2, no_sun.sum()).clip(0, 10)
    y_plus[no_sun] = rng.normal(0, 2, no_sun.sum()).clip(0, 10)
    x_minus[no_sun] = rng.normal(0, 2, no_sun.sum()).clip(0, 10)
    y_minus[no_sun] = rng.normal(0, 2, no_sun.sum()).clip(0, 10)

    return {
        "ADCS_SOLAR_SENSOR_X_PLUS": x_plus,
        "ADCS_SOLAR_SENSOR_Y_PLUS": y_plus,
        "ADCS_SOLAR_SENSOR_X_MINUS": x_minus,
        "ADCS_SOLAR_SENSOR_Y_MINUS": y_minus,
    }


def generate_sunfollowing_scenarios() -> List[pd.DataFrame]:
    """Generate sun-following scenarios including solar-sensor dropout anomaly.

    Normal: sun following works, satellite tracks sun, sensors read normally.
    Anomaly: during active sun following, sun source is unplugged -- all solar
             sensors drop to 0 while the controller is still trying to track.
    """
    scenarios = []
    rng = np.random.RandomState(44)

    for i in range(5):
        duration_s = rng.uniform(60, 100)
        n_samples = int(duration_s * SAMPLE_RATE)

        # Sun target angle changes (e.g. 90 -> 270)
        target_start = 90.0
        target_end = 270.0 + i * 20
        sun_target = np.linspace(target_start, target_end, n_samples)

        # ---- NORMAL sun following (sun stays on) ----
        df_normal = _make_base_df(n_samples, f"synth_sunfollow_normal_{i}", label=0)
        df_normal["ADCS_RUN_MODE"] = "Sun Following"

        current_angle = target_start
        angles = np.zeros(n_samples)
        duty_cycles = np.zeros(n_samples)
        speeds = np.zeros(n_samples)

        for j in range(n_samples):
            error = sun_target[j] - current_angle
            duty = np.clip(error * 0.5, -65, 65)
            duty_cycles[j] = abs(duty)
            target_speed = duty * 0.4
            if j > 0:
                speeds[j] = speeds[j-1] + 0.2 * (target_speed - speeds[j-1])
            current_angle += speeds[j] * DT
            angles[j] = current_angle % 360

        df_normal["ADCS_WHEEL_DUTY_CYCLE"] = np.abs(duty_cycles) + rng.normal(0, 0.5, n_samples)
        df_normal["ADCS_ROTATIONAL_SPEED"] = speeds + rng.normal(0, 1.0, n_samples)
        df_normal["ADCS_MAGNETIC_ANGLE"] = angles + rng.normal(0, ANGLE_NOISE_STD, n_samples)
        df_normal["ADCS_MAGNETIC_ANGLE"] = df_normal["ADCS_MAGNETIC_ANGLE"] % 360
        df_normal["ADCS_SOLAR_ANGLE"] = (sun_target - (sun_target - angles) * 0.2) % 360
        df_normal["ADCS_WHEEL_SPEED"] = np.abs(duty_cycles) * 60.0 + rng.normal(0, 10.0, n_samples)

        sun_present = np.ones(n_samples)
        sensors = _generate_solar_sensor_values(angles, sun_present, rng)
        for col, vals in sensors.items():
            df_normal[col] = vals
        scenarios.append(df_normal)

        # ---- ANOMALY: solar sensor dropout during sun following ----
        # Sun following is active, ESAT is rotating to track sun, then sun
        # source is unplugged partway through. Sensors drop to 0.
        df_dropout = _make_base_df(n_samples, f"synth_sunfollow_dropout_{i}", label=0)
        df_dropout["ADCS_RUN_MODE"] = "Sun Following"

        # Sun disappears at a random point (30-60% through)
        dropout_frac = rng.uniform(0.3, 0.6)
        dropout_idx = int(dropout_frac * n_samples)

        # Before dropout: normal tracking
        current_angle = target_start
        angles_d = np.zeros(n_samples)
        duty_d = np.zeros(n_samples)
        speeds_d = np.zeros(n_samples)

        for j in range(n_samples):
            if j < dropout_idx:
                # Normal tracking
                error = sun_target[j] - current_angle
                duty_val = np.clip(error * 0.5, -65, 65)
            else:
                # After dropout: controller still tries but has no sensor input
                # It keeps the last known duty or ramps up since error grows
                duty_val = np.clip(rng.uniform(30, 65), 0, 65)
            duty_d[j] = abs(duty_val)
            target_speed = duty_val * 0.4
            if j > 0:
                speeds_d[j] = speeds_d[j-1] + 0.2 * (target_speed - speeds_d[j-1])
            current_angle += speeds_d[j] * DT
            angles_d[j] = current_angle % 360

        df_dropout["ADCS_WHEEL_DUTY_CYCLE"] = np.abs(duty_d) + rng.normal(0, 0.5, n_samples)
        df_dropout["ADCS_ROTATIONAL_SPEED"] = speeds_d + rng.normal(0, 1.0, n_samples)
        df_dropout["ADCS_MAGNETIC_ANGLE"] = angles_d + rng.normal(0, ANGLE_NOISE_STD, n_samples)
        df_dropout["ADCS_MAGNETIC_ANGLE"] = df_dropout["ADCS_MAGNETIC_ANGLE"] % 360
        df_dropout["ADCS_SOLAR_ANGLE"] = (sun_target - (sun_target - angles_d) * 0.5) % 360
        df_dropout["ADCS_WHEEL_SPEED"] = np.abs(duty_d) * 60.0 + rng.normal(0, 10.0, n_samples)

        # Solar sensors: normal before dropout, zero after
        sun_present_d = np.ones(n_samples)
        sun_present_d[dropout_idx:] = 0
        sensors_d = _generate_solar_sensor_values(angles_d, sun_present_d, rng)
        for col, vals in sensors_d.items():
            df_dropout[col] = vals

        # Label: anomalous from dropout onwards
        df_dropout.loc[dropout_idx:, "label"] = 1
        scenarios.append(df_dropout)

    # ---- Also generate scenarios where sensors are 0 but NO sun-following ----
    # (to prevent false positives when sensors are just off normally)
    for i in range(3):
        duration_s = rng.uniform(40, 60)
        n_samples = int(duration_s * SAMPLE_RATE)
        df_idle_dark = _make_base_df(n_samples, f"synth_idle_dark_{i}", label=0)
        df_idle_dark["ADCS_RUN_MODE"] = "Manual"
        # No sun, no duty, no rotation -- this is normal idle in the dark
        sun_present_zero = np.zeros(n_samples)
        sensors_zero = _generate_solar_sensor_values(
            np.full(n_samples, 248.0), sun_present_zero, rng
        )
        for col, vals in sensors_zero.items():
            df_idle_dark[col] = vals
        scenarios.append(df_idle_dark)

    return scenarios


# ---- Scenario 4: Stall during sun-following (physical hold) --------------------

def generate_sunfollowing_stall_scenarios() -> List[pd.DataFrame]:
    """Sun-following mode active but turntable physically held."""
    scenarios = []
    rng = np.random.RandomState(46)

    for i in range(3):
        duration_s = rng.uniform(60, 100)
        n_samples = int(duration_s * SAMPLE_RATE)

        sun_target = np.linspace(90.0, 270.0, n_samples)

        df_stall = _make_base_df(n_samples, f"synth_sunfollow_stall_{i}", label=0)
        df_stall["ADCS_RUN_MODE"] = "Sun Following"

        # Controller generates increasing duty as error grows (can't reach target)
        stall_angle = 90.0
        stall_duty = np.zeros(n_samples)
        for j in range(n_samples):
            error = sun_target[j] - stall_angle
            stall_duty[j] = np.clip(abs(error * 0.5), 0, 65)

        df_stall["ADCS_WHEEL_DUTY_CYCLE"] = stall_duty + rng.normal(0, 0.5, n_samples)
        df_stall["ADCS_ROTATIONAL_SPEED"] = rng.normal(0, SPEED_NOISE_STD, n_samples)
        df_stall["ADCS_WHEEL_SPEED"] = stall_duty * 25.0 + rng.normal(0, 10.0, n_samples)
        df_stall["ADCS_MAGNETIC_ANGLE"] = stall_angle + rng.normal(0, ANGLE_NOISE_STD, n_samples)
        df_stall["ADCS_MAGNETIC_ANGLE"] = df_stall["ADCS_MAGNETIC_ANGLE"] % 360
        df_stall["ADCS_SOLAR_ANGLE"] = (sun_target - stall_angle + 75.0) % 360

        # Sun is still present (sensors show readings)
        sun_present = np.ones(n_samples)
        sensors = _generate_solar_sensor_values(
            np.full(n_samples, stall_angle), sun_present, rng
        )
        for col, vals in sensors.items():
            df_stall[col] = vals

        # Anomalous once duty is high (controller actively fighting)
        active_mask = stall_duty >= 30
        df_stall.loc[active_mask, "label"] = 1
        scenarios.append(df_stall)

    return scenarios


# ---- Extra: Partial Resistance -------------------------------------------------

def generate_partial_resistance_scenarios() -> List[pd.DataFrame]:
    """Turntable is partially resisted (slowed but not fully stopped)."""
    scenarios = []
    rng = np.random.RandomState(45)

    for i in range(3):
        duration_s = rng.uniform(50, 90)
        n_samples = int(duration_s * SAMPLE_RATE)

        duty = rng.choice([50, 65])  # only high duty -- low duty coast is normal
        profile = np.full(n_samples, float(duty))
        profile[:int(0.05 * n_samples)] = 0

        df = _make_base_df(n_samples, f"synth_partial_resist_{i}", label=0)
        df["ADCS_WHEEL_DUTY_CYCLE"] = profile + np.random.normal(0, DUTY_NOISE_STD, n_samples)

        # Speed is much lower than expected at this duty level
        actual_speed = duty * 0.1 + np.random.normal(0, 0.5, n_samples)
        actual_speed[:int(0.05 * n_samples)] = np.random.normal(0, 0.3, int(0.05 * n_samples))
        df["ADCS_ROTATIONAL_SPEED"] = actual_speed

        cumrot = np.cumsum(actual_speed * DT)
        df["ADCS_MAGNETIC_ANGLE"] = (248.0 + cumrot) % 360
        df["ADCS_SOLAR_ANGLE"] = (75.0 + cumrot * 0.9) % 360

        df["ADCS_WHEEL_SPEED"] = profile * 40.0 + np.random.normal(0, 15.0, n_samples)

        active_mask = profile >= 30
        df.loc[active_mask, "label"] = 1
        scenarios.append(df)

    return scenarios


# ---- Public API ----------------------------------------------------------------

def generate_all_synthetic() -> List[pd.DataFrame]:
    """Generate all synthetic training scenarios."""
    all_scenarios = []

    print("  Generating synthetic duty-cycle step scenarios...")
    all_scenarios.extend(generate_duty_step_scenarios())

    print("  Generating synthetic magnetorquer stall scenarios...")
    all_scenarios.extend(generate_magnetorquer_scenarios())

    print("  Generating synthetic sun-following + dropout scenarios...")
    all_scenarios.extend(generate_sunfollowing_scenarios())

    print("  Generating synthetic sun-following stall scenarios...")
    all_scenarios.extend(generate_sunfollowing_stall_scenarios())

    print("  Generating synthetic partial-resistance scenarios...")
    all_scenarios.extend(generate_partial_resistance_scenarios())

    total_rows = sum(len(df) for df in all_scenarios)
    n_normal = sum((df["label"] == 0).sum() for df in all_scenarios)
    n_anomaly = sum((df["label"] == 1).sum() for df in all_scenarios)
    print(f"  Synthetic data: {len(all_scenarios)} scenarios, "
          f"{total_rows} total rows (normal={n_normal}, anomaly={n_anomaly})")

    return all_scenarios


if __name__ == "__main__":
    dfs = generate_all_synthetic()
    for df in dfs:
        sess = df["session"].iloc[0]
        n0 = (df["label"] == 0).sum()
        n1 = (df["label"] == 1).sum()
        print(f"  {sess:<40} normal={n0:<6} anomaly={n1}")
