"""GPS, IMU and wheel-speed fusion with an Extended Kalman Filter.

State:   [east, north, yaw, v, gyro_bias, accel_bias]
Input:   IMU yaw rate and forward acceleration (~200 Hz)
Updates: GPS position, wheel speed, and zero velocity while standing still

Every sample is placed on one clock using its recorded timestamp, so each GPS
fix corrects the IMU prediction for the moment at which it was received.
"""

import argparse
import pathlib

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tqdm
from pyproj import Proj

from utils.plot import plot_covariance_ellipse

BAG_NAME = "2023-10-19-14-14-38-filtered.bag"
GPS_TOPIC = "/gps/fix"
IMU_TOPIC = "/imu/imu_uncompensated"
REFERENCE_TOPIC = "/vehicle/gps/fix"
WHEEL_TOPIC = "/vehicle/twist"  # forward speed in m/s, positive in reverse too

# Process noise, as standard deviations per sqrt(second)
ACCEL_NOISE = 0.5  # m/s^2, includes road slope and vibration
GYRO_NOISE = 0.01  # rad/s
ACCEL_BIAS_WALK = 0.02  # m/s^2
GYRO_BIAS_WALK = 1e-4  # rad/s
POSITION_NOISE = 0.1  # m

# Measurement noise, as standard deviations
GPS_STD = 2.0  # m
WHEEL_STD = 0.1  # m/s, scatter against the best GPS fixes
WHEEL_SCALE_STD = 0.015  # share of the speed, from tyre size
ZERO_VELOCITY_STD = 0.05  # m/s
STATIC_GYRO_STD = 0.005  # rad/s

GPS_GATE = 13.8  # chi-square, 2 degrees of freedom, 99.9 %
VELOCITY_GATE = 10.8  # chi-square, 1 degree of freedom, 99.9 %
GPS_RESET_AFTER = 5.0  # s of rejected fixes before the filter trusts GPS again
GPS_RESET_DISTANCE = 100.0  # m of driving instead, when wheel speed is used
OUTAGE_GAP = 2.0  # s without a fix that counts as a GPS outage

E, N, YAW, V, BG, BA = range(6)


# ------------------------------------------------------------------ data


def _iter_bag_messages(bag_path, topics):
    """Yield (topic, message, receive time in ns)."""
    from rosbags.rosbag1 import Reader
    from rosbags.typesys import Stores, get_typestore

    typestore = get_typestore(Stores.ROS1_NOETIC)
    with Reader(bag_path) as reader:
        connections = [c for c in reader.connections if c.topic in topics]
        for connection, timestamp, raw in reader.messages(connections=connections):
            yield (
                connection.topic,
                typestore.deserialize_ros1(raw, connection.msgtype),
                timestamp,
            )


def extract_bag_to_csv(bag_path, csv_dir):
    """Write the GPS, IMU, wheel and reference topics to CSV files.

    They use the bag receive time, the clock they share, except the reference. It
    is received up to 1.1 s late, by a varying amount, so it uses its own stamp.
    """
    rows = {topic: [] for topic in csv_paths(csv_dir)}
    for topic, msg, stamp in _iter_bag_messages(bag_path, list(rows)):
        if topic in (GPS_TOPIC, REFERENCE_TOPIC) and msg.status.status < 0:
            continue  # no fix, so any position in the message is not a measurement
        if topic == REFERENCE_TOPIC:
            stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        row = {
            "header.stamp.secs": stamp // 1_000_000_000,
            "header.stamp.nsecs": stamp % 1_000_000_000,
        }
        if topic == IMU_TOPIC:
            for field in ("orientation", "angular_velocity", "linear_acceleration"):
                value = getattr(msg, field)
                for axis in "xyzw" if field == "orientation" else "xyz":
                    row[f"{field}.{axis}"] = float(getattr(value, axis))
        elif topic == WHEEL_TOPIC:
            row["speed"] = float(msg.twist.linear.x)
        else:
            for field in ("latitude", "longitude", "altitude"):
                row[field] = float(getattr(msg, field))
        rows[topic].append(row)

    for topic in (GPS_TOPIC, IMU_TOPIC):
        if not rows[topic]:
            raise RuntimeError(f"No messages found on topic {topic}")

    csv_dir.mkdir(parents=True, exist_ok=True)
    for topic, path in csv_paths(csv_dir).items():
        if rows[topic]:
            pd.DataFrame(rows[topic]).to_csv(path, index=False)


def csv_paths(csv_dir):
    return {
        GPS_TOPIC: csv_dir / "gps-fix.csv",
        IMU_TOPIC: csv_dir / "imu-imu_uncompensated.csv",
        REFERENCE_TOPIC: csv_dir / "vehicle-gps-fix.csv",
        WHEEL_TOPIC: csv_dir / "vehicle-twist.csv",
    }


def _read_csv(path, columns):
    """Return time in ns and the requested columns, sorted, without gaps."""
    data = pd.read_csv(path)
    stamp = data["header.stamp.secs"].astype("int64") * 1_000_000_000
    stamp += data["header.stamp.nsecs"].astype("int64")
    data = data[columns].assign(stamp=stamp).dropna()
    data = data.sort_values("stamp").drop_duplicates("stamp")
    return data["stamp"].to_numpy(), data[columns].to_numpy()


def load_data(csv_dir, use_wheels=True):
    """Load all sensors with time in seconds and position in metres.

    GPS and reference use the same origin, so they can be compared directly.
    """
    paths = csv_paths(csv_dir)
    imu_t, imu = _read_csv(
        paths[IMU_TOPIC],
        [f"linear_acceleration.{a}" for a in "xyz"]
        + [f"angular_velocity.{a}" for a in "xyz"],
    )
    gps_t, gps = _read_csv(paths[GPS_TOPIC], ["longitude", "latitude"])
    if gps_t[-1] < imu_t[0] or gps_t[0] > imu_t[-1]:
        raise RuntimeError("GPS and IMU timestamps do not overlap")

    zone = int((gps[0, 0] + 180) // 6) + 1
    projection = Proj(proj="utm", zone=zone, ellps="WGS84")
    gps = np.column_stack(projection(gps[:, 0], gps[:, 1]))
    origin = gps[0].copy()
    data = {
        "imu_t": (imu_t - imu_t[0]) / 1e9,
        "accel": imu[:, :3],
        "gyro": imu[:, 3:],
        "gps_t": (gps_t - imu_t[0]) / 1e9,
        "gps": gps - origin,
    }
    if use_wheels:
        wheel_t, speed = _read_csv(paths[WHEEL_TOPIC], ["speed"])
        wheel_t, speed = (wheel_t - imu_t[0]) / 1e9, speed[:, 0]
        # Distance rolled since the start, for judging how far a fix can move.
        steps = np.diff(wheel_t) * (speed[1:] + speed[:-1]) / 2
        rolled = np.concatenate(([0.0], np.cumsum(steps)))
        data["wheel"] = np.interp(data["imu_t"], wheel_t, speed)
        data["rolled"] = np.interp(data["gps_t"], wheel_t, rolled)
    if paths[REFERENCE_TOPIC].exists():
        ref_t, ref = _read_csv(paths[REFERENCE_TOPIC], ["longitude", "latitude"])
        ref = np.column_stack(projection(ref[:, 0], ref[:, 1]))
        data["ref_t"] = (ref_t - imu_t[0]) / 1e9
        data["ref"] = ref - origin
    return data


# --------------------------------------------------------- IMU processing


def detect_static(accel, gyro, window=200):
    """Find standstill from how much the IMU signals vary over about 1 s.

    The threshold is relative to the quietest parts of the recording, so it
    adapts to the sensor noise and the engine's idle vibration.
    """

    def moving_std(signal):
        roll = pd.DataFrame(signal).rolling(window, center=True, min_periods=1)
        return np.sqrt(roll.var().fillna(0.0).sum(axis=1).to_numpy())

    static = np.ones(len(accel), dtype=bool)
    for signal in (accel, gyro):
        spread = moving_std(signal)
        static &= spread < 3.0 * np.percentile(spread, 5)
    return static


def initial_alignment(imu_t, yaw_rate, static, gps_t, gps, distance=100.0):
    """Estimate the gyro bias and the yaw at the first GPS fix.

    The IMU gives only changes in yaw. The starting yaw is the rotation that
    makes the first metres driven line up with the GPS track.
    """
    # Averaging over 1 s and using steps of 10 m keeps GPS noise out of the
    # direction of travel.
    second = np.floor(gps_t).astype(int)
    track = pd.DataFrame({"t": gps_t, "e": gps[:, 0], "n": gps[:, 1]})
    track = track.groupby(second).mean().to_numpy()
    points = [track[0]]
    for point in track[1:]:
        if np.hypot(*(point[1:] - points[-1][1:])) > 10.0:
            points.append(point)
        if 10.0 * (len(points) - 1) >= distance:
            break
    if len(points) < 2:
        raise RuntimeError("The vehicle never moves, so yaw cannot be found")

    before = static & (imu_t < points[1][0])
    bias = np.mean(yaw_rate[before]) if before.sum() > 100 else 0.0
    relative = np.concatenate(
        ([0.0], np.cumsum((yaw_rate[1:] - bias) * np.diff(imu_t)))
    )
    # The first step starts at an unknown moment, so its time is its end.
    total = 0j
    for number, (start, end) in enumerate(zip(points, points[1:])):
        middle = end[0] if number == 0 else 0.5 * (start[0] + end[0])
        step = complex(*(end[1:] - start[1:]))
        total += step * np.exp(-1j * np.interp(middle, imu_t, relative))
    return bias, wrap(np.angle(total) + np.interp(gps_t[0], imu_t, relative))


# ------------------------------------------------------------------- EKF


def wrap(angle):
    return (angle + np.pi) % (2 * np.pi) - np.pi


def motion_model(x, yaw_rate, accel, dt):
    out = x.copy()
    out[E] += x[V] * np.cos(x[YAW]) * dt
    out[N] += x[V] * np.sin(x[YAW]) * dt
    out[YAW] = wrap(x[YAW] + (yaw_rate - x[BG]) * dt)
    out[V] += (accel - x[BA]) * dt
    return out


def jacob_f(x, dt):
    c, s = np.cos(x[YAW]), np.sin(x[YAW])
    F = np.eye(6)
    F[E, YAW], F[E, V] = -x[V] * s * dt, c * dt
    F[N, YAW], F[N, V] = x[V] * c * dt, s * dt
    F[YAW, BG] = -dt
    F[V, BA] = -dt
    return F


PROCESS_NOISE = (
    np.array(
        [
            POSITION_NOISE,
            POSITION_NOISE,
            GYRO_NOISE,
            ACCEL_NOISE,
            GYRO_BIAS_WALK,
            ACCEL_BIAS_WALK,
        ]
    )
    ** 2
)

H_GPS = np.eye(6)[[E, N]]
H_VELOCITY = np.eye(6)[[V]]
H_GYRO_BIAS = np.eye(6)[[BG]]


def update(x, P, residual, H, R, gate=None):
    """Kalman update. Returns False when the residual fails the gate."""
    S = H @ P @ H.T + R
    S_inv = np.linalg.inv(S)
    if gate is not None and residual @ S_inv @ residual > gate:
        return x, P, False
    K = P @ H.T @ S_inv
    x = x + K @ residual
    x[YAW] = wrap(x[YAW])
    A = np.eye(6) - K @ H
    return x, A @ P @ A.T + K @ R @ K.T, True


def run_filter(data, yaw_rate, accel, static, x0, P0, use_gps=True):
    """Run the filter over the IMU samples.

    With use_gps=False this is dead reckoning from the same starting state.
    Returns the states, the last covariance, and details for the summary and plots.

    With wheel speed, a fix must be within the distance rolled since the filter
    last accepted one. GPS can drift by tens of metres while it reports a good fix,
    so rejected fixes overrule the filter only after moving the same distance as
    the vehicle for GPS_RESET_DISTANCE.
    """
    imu_t, gps_t, gps = data["imu_t"], data["gps_t"], data["gps"]
    R_gps = np.eye(2) * GPS_STD**2
    R_velocity = np.array([[ZERO_VELOCITY_STD**2]])
    R_gyro = np.array([[STATIC_GYRO_STD**2]])
    wheel, rolled = data.get("wheel"), data.get("rolled")
    slack = np.sqrt(2 * GPS_GATE) * GPS_STD  # noise in the distance of two fixes

    def moved(points, start, end):
        return np.hypot(*(points[end] - points[start]))

    x, P = x0.copy(), P0.copy()
    history = np.empty((len(imu_t), 6))
    history[0] = x
    k = int(np.searchsorted(gps_t, imu_t[0], side="right"))
    last = max(k - 1, 0)  # last accepted fix
    run = None  # first of the rejected fixes that move like the vehicle
    track = gps.copy()  # filter position at each fix
    accepted_fixes = np.zeros(len(gps_t), dtype=bool)
    distance = np.full(len(gps_t), np.nan)  # from the prediction to each fix
    spread = np.empty(len(imu_t))  # standard deviation of the position
    spread[0] = np.sqrt(P[E, E] + P[N, N])
    resets = 0

    label = "EKF" if use_gps else "Dead reckoning"
    for i in tqdm.tqdm(range(1, len(imu_t)), desc=label):
        dt = imu_t[i] - imu_t[i - 1]
        F = jacob_f(x, dt)
        x = motion_model(x, yaw_rate[i], accel[i], dt)
        P = F @ P @ F.T
        P[np.diag_indices(6)] += PROCESS_NOISE * dt

        # One update per 0.1 s is enough for the wheels and while standing still.
        if wheel is not None and i % 20 == 0:
            R_wheel = np.array([[WHEEL_STD**2 + (WHEEL_SCALE_STD * wheel[i]) ** 2]])
            x, P, _ = update(x, P, np.array([wheel[i] - x[V]]), H_VELOCITY, R_wheel)
        if static[i] and i % 20 == 0:
            x, P, stopped = update(
                x, P, np.array([-x[V]]), H_VELOCITY, R_velocity, VELOCITY_GATE
            )
            if stopped:
                x, P, _ = update(
                    x, P, np.array([yaw_rate[i] - x[BG]]), H_GYRO_BIAS, R_gyro
                )

        while use_gps and k < len(gps_t) and gps_t[k] <= imu_t[i]:
            residual = gps[k] - x[[E, N]]
            track[k] = x[[E, N]]
            distance[k] = np.hypot(*residual)
            accepted = False
            if wheel is None or (
                np.hypot(*(gps[k] - track[last])) <= rolled[k] - rolled[last] + slack
            ):
                x, P, accepted = update(x, P, residual, H_GPS, R_gps, GPS_GATE)
            if not accepted:
                if wheel is None:
                    reset = gps_t[k] - gps_t[last] > GPS_RESET_AFTER
                else:
                    if run is None or (
                        abs(moved(gps, run, k) - moved(track, run, k)) > slack
                    ):
                        run = k
                    reset = rolled[k] - rolled[run] > GPS_RESET_DISTANCE
                if reset:
                    P[[E, N], [E, N]] += residual @ residual
                    x, P, accepted = update(x, P, residual, H_GPS, R_gps)
                    resets += 1
            if accepted:
                last, run = k, None
                track[k] = x[[E, N]]
            accepted_fixes[k] = accepted
            k += 1
        history[i] = x
        spread[i] = np.sqrt(P[E, E] + P[N, N])
    checked = ~np.isnan(distance)
    return history, P, {
        "accepted": checked & accepted_fixes,
        "rejected": checked & ~accepted_fixes,
        "resets": resets,
        "distance": distance,
        "spread": spread,
    }


def estimate(csv_dir, use_wheels):
    """Load the data and run the EKF and dead reckoning on it."""
    data = load_data(csv_dir, use_wheels)

    # Gravity shows which way the IMU's z axis points. Yaw is counterclockwise
    # seen from above, so the rate changes sign when z points down.
    up = np.sign(np.median(data["accel"][:, 2]))
    yaw_rate = up * data["gyro"][:, 2]
    accel = data["accel"][:, 0]
    static = detect_static(data["accel"], data["gyro"])
    if use_wheels:
        static &= data["wheel"] == 0
    gyro_bias, yaw = initial_alignment(
        data["imu_t"], yaw_rate, static, data["gps_t"], data["gps"]
    )
    start = static & (data["imu_t"] < 10.0)
    accel_bias = np.mean(accel[start]) if start.sum() > 100 else 0.0
    x0 = np.array([*data["gps"][0], yaw, 0.0, gyro_bias, accel_bias])
    # The vehicle may already be moving at the first fix, so its speed is unknown.
    P0 = np.diag([GPS_STD, GPS_STD, np.deg2rad(10), 5.0, 0.01, 0.3]) ** 2

    # The position is unknown before the first fix, so the filter starts there.
    begin = int(np.searchsorted(data["imu_t"], data["gps_t"][0]))
    for name in ("imu_t", "accel", "gyro") + ("wheel",) * use_wheels:
        data[name] = data[name][begin:]
    yaw_rate, accel, static = yaw_rate[begin:], accel[begin:], static[begin:]

    ekf, P, details = run_filter(data, yaw_rate, accel, static, x0, P0)
    dead, _, _ = run_filter(data, yaw_rate, accel, static, x0, P0, use_gps=False)
    return data, yaw_rate, accel, static, ekf, P, details, dead


# ---------------------------------------------------------------- results


def position_error(t, position, ref_t, ref, max_gap=1.5):
    """Distance to the reference at times t, NaN where there is none nearby."""
    at = np.column_stack([np.interp(t, ref_t, ref[:, j]) for j in (0, 1)])
    after = np.clip(np.searchsorted(ref_t, t), 1, len(ref_t) - 1)
    covered = (ref_t[after] - ref_t[after - 1]) <= max_gap
    covered &= (t >= ref_t[0]) & (t <= ref_t[-1])
    error = np.linalg.norm(position - at, axis=1)
    return np.where(covered, error, np.nan)


def in_outage(t, gps_t):
    """True where t falls in a gap between GPS fixes longer than OUTAGE_GAP."""
    after = np.searchsorted(gps_t, t)
    edges = np.concatenate(([-np.inf], gps_t, [np.inf]))
    return edges[after + 1] - edges[after] > OUTAGE_GAP


def summarize(name, error):
    error = error[~np.isnan(error)]
    if len(error) == 0:
        print(f"  {name:<28} no reference available")
        return
    print(
        f"  {name:<28} mean {error.mean():8.2f}   median {np.median(error):8.2f}   "
        f"RMSE {np.sqrt((error**2).mean()):8.2f}   95% {np.percentile(error, 95):8.2f}"
        f"   max {error.max():8.2f}"
    )


def shade(axis, t, mask):
    """Shade the time spans in which mask is True."""
    edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(int), [0]))))
    for number, (start, end) in enumerate(zip(edges[::2], edges[1::2])):
        axis.axvspan(
            t[start],
            t[end - 1],
            color="orange",
            alpha=0.25,
            label="GPS outage" if number == 0 else None,
        )


def finish(axis, title, xlabel, ylabel):
    axis.set(title=title, xlabel=xlabel, ylabel=ylabel)
    axis.grid(True)
    axis.legend(fontsize=8)


def plot_trajectory(axis, data, ekf, dead=None):
    if "ref" in data:
        axis.plot(*data["ref"].T, "-", color="goldenrod", lw=2.5, label="Reference")
    if dead is not None:
        axis.plot(dead[:, E], dead[:, N], "-k", lw=0.8, label="Dead reckoning")
    axis.plot(ekf[:, E], ekf[:, N], "-r", lw=1.2, label="EKF")
    axis.plot(*data["gps"].T, ".g", ms=2, label="GPS fixes")
    axis.set_aspect("equal", adjustable="datalim")


def save_plots(out, data, yaw_rate, accel, static, ekf, P, dead, errors, outage):
    t, gps_t, gps = data["imu_t"], data["gps_t"], data["gps"]
    s = slice(None, None, 20)  # 10 Hz is plenty for plotting

    fig, axis = plt.subplots(figsize=(12, 8))
    plot_trajectory(axis, data, ekf)
    plot_covariance_ellipse(ekf[-1, E], ekf[-1, N], P)
    finish(axis, "Sensor fusion with an EKF", "East [m]", "North [m]")
    fig.savefig(out / "EKF.png", dpi=150)

    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    plot_trajectory(axes[0, 0], data, ekf, dead)
    finish(axes[0, 0], "Trajectory", "East [m]", "North [m]")
    for axis, j, name in ((axes[0, 1], E, "East"), (axes[0, 2], N, "North")):
        shade(axis, t[s], outage[s])
        axis.plot(gps_t, gps[:, j], ".g", ms=2, label="GPS")
        axis.plot(t[s], ekf[s, j], "-r", lw=1, label="EKF")
        finish(axis, f"{name} position", "Time [s]", f"{name} [m]")
    axes[1, 0].plot(t[s], np.rad2deg(ekf[s, YAW]), ".r", ms=1, label="EKF")
    finish(axes[1, 0], "Yaw (0 = east, 90 = north)", "Time [s]", "Yaw [deg]")
    axes[1, 1].plot(t[s], ekf[s, V], "-r", lw=1, label="EKF")
    finish(axes[1, 1], "Forward velocity", "Time [s]", "Velocity [m/s]")
    axes[1, 2].plot(t[s], np.rad2deg(ekf[s, BG]), label="Gyro bias [deg/s]")
    axes[1, 2].plot(t[s], ekf[s, BA], label="Accel bias [m/s²]")
    finish(axes[1, 2], "Estimated IMU biases", "Time [s]", "Bias")
    fig.tight_layout()
    fig.savefig(out / "EKF_analysis_1.png", dpi=150)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    for axis, values, title, unit in (
        (axes[0, 0], data["accel"], "Raw acceleration", "Acceleration [m/s²]"),
        (axes[0, 1], data["gyro"], "Raw angular velocity", "Rate [rad/s]"),
    ):
        for j, name in enumerate("XYZ"):
            axis.plot(t, values[:, j], lw=0.3, label=name)
        finish(axis, title, "Time [s]", unit)
    axes[1, 0].plot(t[s], (accel - ekf[:, BA])[s], lw=0.4, label="Forward acceleration")
    axes[1, 0].plot(t[s], static[s], lw=0.8, label="Standstill detected (0/1)")
    finish(axes[1, 0], "Filter input, bias removed", "Time [s]", "Acceleration [m/s²]")
    axes[1, 1].plot(t[s], (yaw_rate - ekf[:, BG])[s], lw=0.4, label="Yaw rate")
    finish(axes[1, 1], "Filter input, bias removed", "Time [s]", "Rate [rad/s]")
    fig.tight_layout()
    fig.savefig(out / "EKF_analysis_2_IMU.png", dpi=150)

    if errors is None:
        return
    gps_error, ekf_error, dead_error = errors
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    shade(axes[0], t[s], outage[s])
    axes[0].plot(t[s], ekf_error[s], "-r", lw=0.8, label="EKF")
    axes[0].plot(gps_t, gps_error, ".g", ms=2, label="GPS")
    axes[0].set_yscale("log")
    finish(axes[0], "Distance to reference", "Time [s]", "Error [m], log scale")
    shade(axes[1], t[s], outage[s])
    axes[1].plot(t[s], dead_error[s], "-k", lw=0.8, label="Dead reckoning")
    axes[1].plot(t[s], ekf_error[s], "-r", lw=0.8, label="EKF")
    axes[1].set_yscale("log")
    finish(axes[1], "EKF and dead reckoning", "Time [s]", "Error [m], log scale")
    for error, color, name in ((gps_error, "g", "GPS"), (ekf_error, "r", "EKF")):
        error = np.sort(error[~np.isnan(error)])
        share = np.arange(1, len(error) + 1) / len(error)
        axes[2].plot(error, share, color=color, label=name)
    axes[2].set_xscale("log")
    finish(axes[2], "Share of samples below an error", "Error [m]", "Share")
    fig.tight_layout()
    fig.savefig(out / "EKF_analysis_3_errors.png", dpi=150)


def plot_wheel_speed(out, data, ekf, without, outage):
    """Compare the filter with and without wheel speed."""
    t, s = data["imu_t"], slice(None, None, 20)
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    known = np.vstack([data["gps"], ekf[:, :2]])
    low, high = known.min(axis=0) - 300, known.max(axis=0) + 300
    axes[0].plot(*data["gps"].T, ".g", ms=2, label="GPS fixes")
    for axis, j, k in ((axes[0], E, N), (axes[1], None, V)):
        for states, style, label in (
            (without, "-b", "Without wheel speed"),
            (ekf, "-r", "With wheel speed"),
        ):
            x = t[s] if j is None else states[s, j]
            axis.plot(x, states[s, k], style, lw=1, label=label)
    axes[0].set_aspect("equal")
    axes[0].set(xlim=(low[0], high[0]), ylim=(low[1], high[1]))
    finish(axes[0], "Trajectory", "East [m]", "North [m]")
    shade(axes[1], t[s], outage[s])
    finish(axes[1], "Forward velocity", "Time [s]", "Velocity [m/s]")
    shade(axes[2], t[s], outage[s])
    apart = np.linalg.norm(ekf[:, :2] - without[:, :2], axis=1)
    axes[2].plot(t[s], apart[s], "-k", lw=1, label="Distance between the two")
    axes[2].set_yscale("symlog", linthresh=1)
    finish(axes[2], "Effect on the position", "Time [s]", "Distance [m], log scale")
    fig.tight_layout()
    fig.savefig(out / "EKF_analysis_4_wheel_speed.png", dpi=150)


def plot_fixes(out, data, ekf, details):
    """Show which GPS fixes were used and how far they were from the prediction."""
    t, gps_t, gps = data["imu_t"], data["gps_t"], data["gps"]
    kinds = (("accepted", ".g", "Used"), ("rejected", ".m", "Rejected"))
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))
    axes[0].plot(ekf[::20, E], ekf[::20, N], "-r", lw=0.8, label="EKF")
    for name, style, label in kinds:
        mask = details[name]
        axes[0].plot(*gps[mask].T, style, ms=3, label=label)
        axes[1].plot(gps_t[mask], details["distance"][mask], style, ms=3, label=label)
    axes[0].set_aspect("equal", adjustable="datalim")
    finish(axes[0], "GPS fixes", "East [m]", "North [m]")
    axes[1].set_yscale("log")
    finish(axes[1], "Fix to prediction", "Time [s]", "Distance [m], log scale")

    # Close-up of 40 s around the rejected fix that is furthest away.
    if details["rejected"].any():
        worst = np.argmax(np.where(details["rejected"], details["distance"], -1))
        near = np.abs(t - gps_t[worst]) < 20
        axes[2].plot(ekf[near, E], ekf[near, N], "-r", lw=1.5, label="EKF")
        for name, style, label in kinds:
            mask = details[name] & (np.abs(gps_t - gps_t[worst]) < 20)
            axes[2].plot(*gps[mask].T, style, ms=5, label=label)
        title = f"Largest false jump, 40 s around {gps_t[worst]:.0f} s"
        axes[2].set_aspect("equal", adjustable="datalim")
        finish(axes[2], title, "East [m]", "North [m]")
    else:
        axes[2].set_axis_off()
    fig.tight_layout()
    fig.savefig(out / "EKF_analysis_5_gps_fixes.png", dpi=150)


def plot_uncertainty(out, t, spread, errors, outage):
    """Show the filter's own position uncertainty next to the measured error."""
    s = slice(None, None, 20)
    fig, axis = plt.subplots(figsize=(12, 5.5))
    shade(axis, t[s], outage[s])
    axis.plot(t[s], spread[s], "-b", lw=1.2, label="Filter's standard deviation")
    if errors is not None:
        axis.plot(t[s], errors[1][s], "-r", lw=0.8, label="Distance to reference")
    axis.set_yscale("log")
    finish(axis, "Position uncertainty", "Time [s]", "Position [m], log scale")
    fig.tight_layout()
    fig.savefig(out / "EKF_analysis_6_uncertainty.png", dpi=150)


def main():
    base_dir = pathlib.Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--bag", type=pathlib.Path, default=base_dir / BAG_NAME)
    parser.add_argument("--csv-dir", type=pathlib.Path, default=base_dir / "csv")
    parser.add_argument("--output-dir", type=pathlib.Path, default=base_dir)
    parser.add_argument(
        "--no-wheel-speed", action="store_true", help="use only GPS and IMU"
    )
    parser.add_argument("--show", action="store_true", help="open the plots")
    args = parser.parse_args()

    paths = csv_paths(args.csv_dir)
    use_wheels = not args.no_wheel_speed
    needed = [GPS_TOPIC, IMU_TOPIC] + [WHEEL_TOPIC] * use_wheels
    if not all(paths[topic].exists() for topic in needed):
        if not args.bag.exists():
            parser.error(f"CSV files missing in {args.csv_dir}, no bag at {args.bag}")
        extract_bag_to_csv(args.bag, args.csv_dir)
    data, yaw_rate, accel, static, ekf, P, details, dead = estimate(
        args.csv_dir, use_wheels
    )

    t, gps_t = data["imu_t"], data["gps_t"]
    outage = in_outage(t, gps_t)
    print(f"\nWheel speed: {'used' if use_wheels else 'not used'}")
    print(f"First GPS fix: {t[0]:.0f} s after the recording starts")
    print(f"Duration: {t[-1] - t[0]:.0f} s")
    print(f"Samples: {len(t)} IMU, {len(gps_t)} GPS")
    print(f"Starting yaw: {np.rad2deg(ekf[0, YAW]):.1f} deg")
    print(f"Standing still: {100 * static.mean():.0f}% of the drive")
    print(f"GPS outages: {100 * outage.mean():.0f}% of the drive")
    print(f"GPS fixes rejected: {details['rejected'].sum()}", end=", ")
    print(f"filter resets: {details['resets']}")
    print(f"EKF speed range: {ekf[:, V].min():.1f} to {ekf[:, V].max():.1f} m/s")

    errors = None
    if "ref" in data:
        ref_t, ref = data["ref_t"], data["ref"]
        errors = (
            position_error(gps_t, data["gps"], ref_t, ref),
            position_error(t, ekf[:, :2], ref_t, ref),
            position_error(t, dead[:, :2], ref_t, ref),
        )
        print("\nDistance to the reference track [m]")
        summarize("GPS", errors[0])
        summarize("EKF", errors[1])
        summarize("EKF, GPS available", errors[1][~outage])
        summarize("EKF, during GPS outages", errors[1][outage])
        summarize("Dead reckoning", errors[2])

    args.output_dir.mkdir(parents=True, exist_ok=True)
    save_plots(
        args.output_dir, data, yaw_rate, accel, static, ekf, P, dead, errors, outage
    )
    plot_fixes(args.output_dir, data, ekf, details)
    plot_uncertainty(args.output_dir, t, details["spread"], errors, outage)
    if use_wheels:
        print("\nRunning again without wheel speed, for the comparison plot")
        without = estimate(args.csv_dir, False)[4]
        plot_wheel_speed(args.output_dir, data, ekf, without, outage)
    print(f"\nPlots saved in {args.output_dir}")
    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
