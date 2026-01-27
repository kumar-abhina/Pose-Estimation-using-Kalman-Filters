import sys
import pathlib

sys.path.append(str(pathlib.Path(__file__).parent.parent.parent))

import math
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

from utils.plot import plot_covariance_ellipse

# from scipy.spatial.transform import Rotation as R
from scipy.signal import butter, filtfilt, detrend, lfilter
from scipy.integrate import cumulative_trapezoid
import tqdm
import math
import tqdm
import seaborn as sns
from pyproj import Proj, transform

# Covariance for EKF simulation
Q = (
    np.diag(
        [
            0.1,  # variance of location on x-axis
            0.1,  # variance of location on y-axis
            np.deg2rad(1.0),  # variance of yaw angle
            1.0,  # variance of velocity
        ]
    )
    ** 2
)  # predict state covariance
R = np.diag([1.0, 1.0]) ** 2  # Observation x,y position covariance

#  Simulation parameter
INPUT_NOISE = np.diag([1.0, np.deg2rad(30.0)]) ** 2
GPS_NOISE = np.diag([0.5, 0.5]) ** 2

DT = 0.005  # time tick [s]
SIM_TIME = 5000.0  # simulation time [s]

show_animation = False


def _safe_getattr(obj, attr, default=np.nan):
    if obj is None:
        return default
    return getattr(obj, attr, default)


def _extract_stamp(msg, fallback_secs, fallback_nsecs):
    header = getattr(msg, "header", None)
    stamp = getattr(header, "stamp", None)
    secs = _safe_getattr(stamp, "secs", fallback_secs)
    nsecs = _safe_getattr(stamp, "nsecs", fallback_nsecs)
    return int(secs), int(nsecs)


def _iter_bag_messages(bag_path, topics):
    try:
        import rosbag
    except ImportError:
        rosbag = None

    if rosbag is not None:
        with rosbag.Bag(str(bag_path), "r") as bag:
            for topic, msg, t in bag.read_messages(topics=topics):
                yield topic, msg, t.secs, t.nsecs
        return

    try:
        from rosbags.rosbag1 import Reader
        from rosbags.typesys import Stores, get_typestore
    except ImportError as exc:
        raise RuntimeError(
            "Missing ROS bag reader. Install ROS1 python (rosbag) or "
            "pip install rosbags."
        ) from exc

    # Create typestore for ROS1 with standard message types
    typestore = get_typestore(Stores.ROS1_NOETIC)

    with Reader(str(bag_path)) as reader:
        connections = [c for c in reader.connections if c.topic in topics]
        for connection, timestamp, rawdata in reader.messages(connections=connections):
            # Use the standard typestore to deserialize
            try:
                msg = typestore.deserialize_ros1(rawdata, connection.msgtype)
            except Exception:
                # Skip messages that can't be deserialized
                continue
            secs = int(timestamp // 1_000_000_000)
            nsecs = int(timestamp % 1_000_000_000)
            yield connection.topic, msg, secs, nsecs


def extract_bag_to_csv(
    bag_path,
    gps_topic,
    imu_topic,
    output_dir,
    ground_truth_topic=None,
    overwrite=False,
):
    bag_path = pathlib.Path(bag_path)
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    gps_csv = output_dir / "gps-fix.csv"
    imu_csv = output_dir / "imu-imu_uncompensated.csv"
    gnd_csv = output_dir / "vehicle-gps-fix.csv" if ground_truth_topic else None

    if (
        not overwrite
        and gps_csv.exists()
        and imu_csv.exists()
        and (not ground_truth_topic or gnd_csv.exists())
    ):
        return gps_csv, imu_csv, gnd_csv

    topics = [gps_topic, imu_topic]
    if ground_truth_topic:
        topics.append(ground_truth_topic)

    gps_rows = []
    imu_rows = []
    gnd_rows = []

    for topic, msg, secs, nsecs in _iter_bag_messages(bag_path, topics):
        stamp_secs, stamp_nsecs = _extract_stamp(msg, secs, nsecs)
        if topic == gps_topic:
            gps_rows.append(
                {
                    "header.stamp.secs": stamp_secs,
                    "header.stamp.nsecs": stamp_nsecs,
                    "latitude": float(_safe_getattr(msg, "latitude")),
                    "longitude": float(_safe_getattr(msg, "longitude")),
                    "altitude": float(_safe_getattr(msg, "altitude")),
                }
            )
        elif topic == imu_topic:
            orientation = getattr(msg, "orientation", None)
            angular_velocity = getattr(msg, "angular_velocity", None)
            linear_acceleration = getattr(msg, "linear_acceleration", None)
            imu_rows.append(
                {
                    "header.stamp.secs": stamp_secs,
                    "header.stamp.nsecs": stamp_nsecs,
                    "orientation.x": float(_safe_getattr(orientation, "x")),
                    "orientation.y": float(_safe_getattr(orientation, "y")),
                    "orientation.z": float(_safe_getattr(orientation, "z")),
                    "orientation.w": float(_safe_getattr(orientation, "w")),
                    "angular_velocity.x": float(
                        _safe_getattr(angular_velocity, "x")
                    ),
                    "angular_velocity.y": float(
                        _safe_getattr(angular_velocity, "y")
                    ),
                    "angular_velocity.z": float(
                        _safe_getattr(angular_velocity, "z")
                    ),
                    "linear_acceleration.x": float(
                        _safe_getattr(linear_acceleration, "x")
                    ),
                    "linear_acceleration.y": float(
                        _safe_getattr(linear_acceleration, "y")
                    ),
                    "linear_acceleration.z": float(
                        _safe_getattr(linear_acceleration, "z")
                    ),
                }
            )
        elif ground_truth_topic and topic == ground_truth_topic:
            gnd_rows.append(
                {
                    "header.stamp.secs": stamp_secs,
                    "header.stamp.nsecs": stamp_nsecs,
                    "latitude": float(_safe_getattr(msg, "latitude")),
                    "longitude": float(_safe_getattr(msg, "longitude")),
                    "altitude": float(_safe_getattr(msg, "altitude")),
                }
            )

    if not gps_rows:
        raise RuntimeError(f"No GPS messages found on topic: {gps_topic}")
    if not imu_rows:
        raise RuntimeError(f"No IMU messages found on topic: {imu_topic}")

    pd.DataFrame(gps_rows).to_csv(gps_csv, index=False)
    pd.DataFrame(imu_rows).to_csv(imu_csv, index=False)
    if gnd_csv and gnd_rows:
        pd.DataFrame(gnd_rows).to_csv(gnd_csv, index=False)

    return gps_csv, imu_csv, gnd_csv


class deadReckoning:
    def __init__(self, gpsCsv, imuCsv):
        self.gpsCsv = gpsCsv
        self.imuCsv = imuCsv
        self.dt = 1.0 / 200
        self.imu_data = pd.read_csv(self.imuCsv)
        self.gps_data = pd.read_csv(self.gpsCsv)

    def getfwdVel2(self, plot=False):
        linX = (
            self.imu_data["linear_acceleration.x"].to_numpy()
            - self.imu_data["linear_acceleration.x"][0]
        )
        linY = (
            self.imu_data["linear_acceleration.y"].to_numpy()
            - self.imu_data["linear_acceleration.y"][0]
        )
        linZ = (
            self.imu_data["linear_acceleration.z"].to_numpy()
            - self.imu_data["linear_acceleration.z"][0]
        )

        nyquist = 0.5 * self.dt
        cutoff = 0.001  # 1 Hz
        normal_cutoff = cutoff / nyquist
        print("Normal Cutoff: ", normal_cutoff)
        b, a = butter(2, normal_cutoff, btype="high", analog=False)
        filtered_data = lfilter(b, a, linX)

        static = []
        for i in tqdm.tqdm(range(1, len(linX))):
            delX = linX[i] - linX[i - 1]
            delY = linY[i] - linY[i - 1]
            delZ = linZ[i] - linZ[i - 1]
            if abs(delX) < 0.3 and abs(delY) < 0.3 and abs(delZ) < 0.3:
                static.append(filtered_data[i])

        static = np.array(static)
        avg = np.mean(static)
        filtered_data = filtered_data - avg

        fwdVel = cumulative_trapezoid(filtered_data, dx=self.dt, initial=0)
        fwdVel[fwdVel < 0.0] = 0.0

        if plot:
            plt.plot(linX, label="Unfiltered")
            plt.plot(filtered_data, label="Filtered")
            plt.legend()
            plt.grid()
            plt.show()
        return fwdVel

    def getfwdVel(self, plot=False):
        linX = detrend(
            self.imu_data["linear_acceleration.x"].to_numpy()
            - self.imu_data["linear_acceleration.x"][0]
        )
        linY = detrend(
            self.imu_data["linear_acceleration.y"].to_numpy()
            - self.imu_data["linear_acceleration.y"][0]
        )
        linZ = detrend(
            self.imu_data["linear_acceleration.z"].to_numpy()
            - self.imu_data["linear_acceleration.z"][0]
        )

        staticfwdVel = []
        for i in tqdm.tqdm(range(1, len(linX))):
            delX = linX[i] - linX[i - 1]
            delY = linY[i] - linY[i - 1]
            delZ = linZ[i] - linZ[i - 1]
            delAcc = np.sqrt(delX**2 + delY**2 + delZ**2)
            if abs(delAcc) < 0.3:
                staticfwdVel.append(self.imu_data["linear_acceleration.x"][i])

        staticfwdVel = np.array(staticfwdVel)
        avgAngVel = np.mean(staticfwdVel)

        angVel = []
        for i in tqdm.tqdm(range(len(linX))):
            angVel.append(self.imu_data["linear_acceleration.x"][i] - avgAngVel)

        fwdVelAdjusted = cumulative_trapezoid(angVel, dx=self.dt, initial=0)
        fwdVelAdjusted[fwdVelAdjusted < 0] = 0

        linXBias = np.mean(self.imu_data["linear_acceleration.x"])
        linX = self.imu_data["linear_acceleration.x"] - linXBias
        fwdvelUnadjusted = cumulative_trapezoid(linX, dx=self.dt, initial=0)
        fwdvelUnadjusted[fwdvelUnadjusted < 0] = 0.0

        if plot:
            plt.plot(fwdVelAdjusted, label="Resulant Filtered Velocity")
            plt.plot(fwdvelUnadjusted, label="Resulant UnFiltered Velocity")
            plt.title("Filtered Forward Velocity")
            plt.xlabel("Time")
            plt.ylabel("Velocity m/s")
            plt.legend()
            plt.grid()
            plt.savefig("Filtered Forward Velocity.png")
            plt.show()

        return fwdVelAdjusted

    def to_eulers(self, w, x, y, z):
        siny_cosp = 2 * (w * z + x * y)
        cosy_cosp = 1 - 2 * (y * y + z * z)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        return np.degrees(yaw)

    def removeBiasYaw(self, plot=False):
        linX = detrend(
            self.imu_data["linear_acceleration.x"].to_numpy()
            - self.imu_data["linear_acceleration.x"][0]
        )
        linY = detrend(
            self.imu_data["linear_acceleration.y"].to_numpy()
            - self.imu_data["linear_acceleration.y"][0]
        )
        linZ = detrend(
            self.imu_data["linear_acceleration.z"].to_numpy()
            - self.imu_data["linear_acceleration.z"][0]
        )

        staticYaw = []
        for i in tqdm.tqdm(range(1, len(linX))):
            delX = linX[i] - linX[i - 1]
            delY = linY[i] - linY[i - 1]
            delZ = linZ[i] - linZ[i - 1]
            delAcc = np.sqrt(delX**2 + delY**2 + delZ**2)
            w, x, y, z = (
                self.imu_data["orientation.w"][i],
                self.imu_data["orientation.x"][i],
                self.imu_data["orientation.y"][i],
                self.imu_data["orientation.z"][i],
            )
            if (
                abs(delX) < 0.3
                and abs(delY) < 0.3
                and abs(delZ) < 0.3
                and abs(delAcc) < 0.3
            ):
                staticYaw.append(self.to_eulers(w, x, y, z))

        # Bias removal from static yaw estimates
        staticYaw = np.array(staticYaw)
        avgYaw = np.mean(staticYaw)

        yaw = []
        unfilteredYaw = []
        print("Avg Yaw: ", avgYaw)
        for i in tqdm.tqdm(range(len(linX))):
            w, x, y, z = (
                self.imu_data["orientation.w"][i],
                self.imu_data["orientation.x"][i],
                self.imu_data["orientation.y"][i],
                self.imu_data["orientation.z"][i],
            )
            yaw.append(self.to_eulers(w, x, y, z) - avgYaw)
            unfilteredYaw.append(self.to_eulers(w, x, y, z))

        if plot:
            plt.plot(yaw, label="Yaw")
            plt.plot(unfilteredYaw, label="Unfiltered Yaw")
            plt.xlabel("Time")
            plt.ylabel("Yaw Angle degrees")
            plt.legend()
            plt.grid()
            plt.savefig("YawFiltered.png")
            plt.show()

        return yaw

    def converttoUTM(self, gps):
        c = 0
        utmX = []
        utmY = []
        lat = gps["latitude"]
        long = gps["longitude"]
        myProj = Proj(proj="utm", zone="19", ellps="WGS84")
        for i in range(len(lat)):
            if np.isnan(lat[i]) != True:
                utmx, utmy = myProj(long[i], lat[i])
                if c == 0:
                    iniX = utmx
                    iniY = utmy
                    c += 1
                utmX.append(utmx - iniX)
                utmY.append(utmy - iniY)
            else:
                utmX.append(long[i])
                utmY.append(lat[i])

        return utmX, utmY

    def estTraj(self, plot=False):
        fv = np.unwrap(self.getfwdVel())
        yaw = self.removeBiasYaw()[: len(fv)]

        print("Yaw: ", len(yaw))
        print("FV: ", len(fv))
        Vn = fv * np.cos(yaw) + np.sin(yaw) * fv
        Ve = fv * np.sin(yaw) - np.cos(yaw) * fv

        Xe = np.zeros_like(Ve)
        Xe[0] = Ve[0]
        Xe[1:] = cumulative_trapezoid(Ve, dx=self.dt)
        Xe = Xe / 3
        Xn = np.zeros_like(Vn)
        Xn[0] = Vn[0]
        Xn[1:] = cumulative_trapezoid(Vn, dx=self.dt)
        Xn = Xn / 3

        utmx, utmy = self.converttoUTM(self.gps_data)
        if plot:
            plt.plot(Xe, Xn, label="Estimated IMU Trajectory")
            plt.plot(utmx, utmy, label="GPS Trajectory")
            plt.xlabel("East [m]")
            plt.ylabel("North [m]")
            plt.legend()
            plt.grid()
            plt.title("Estimated Trajectory using Dead Reckoning")
            plt.savefig("Estimated Trajectory.png")
            plt.show()

        X = Xe
        Y = Xn
        return X, Y

    def getGPSVel(self, plot=False):
        utmx, utmy = self.converttoUTM(self.gps_data)
        print("UTMX: ", utmx)
        time = (
            self.gps_data["header.stamp.secs"] - self.gps_data["header.stamp.secs"][0]
        )
        velX = []
        velY = []
        finalVel = []
        for i in range(1, len(utmx)):
            # print("utmX: ", utmx[i])
            if not np.isnan(utmx[i]) and not np.isnan(utmy[i]):
                dt = time[i] - time[i - 1]
                velX.append((utmx[i] - utmx[i - 1]) / dt)
                velY.append((utmy[i] - utmy[i - 1]) / dt)

        for i in range(len(velX)):
            finalVel.append(np.sqrt(velX[i] ** 2 + velY[i] ** 2))
            # finalVel[i] = finalVel[i] *  9.1/3/6

        gpsVel = np.array(finalVel)
        print("GPS Vel: ", gpsVel)
        fv = np.unwrap(self.getfwdVel())

        if plot:
            plt.plot(gpsVel, label="GPS Velocity")
            # plt.plot(fv, label="IMU Velocity")
            plt.xlabel("Time")
            plt.ylabel("Velocity m/s")
            plt.legend()
            plt.grid()
            # plt.get_current_fig_manager().window.state("zoomed")
            plt.title("GPS Velocity")
            plt.savefig("GPS Velocity.png")
            plt.show()
        return gpsVel

    def getangVel(self, plot):
        linX = detrend(
            self.imu_data["linear_acceleration.x"].to_numpy()
            - self.imu_data["linear_acceleration.x"][0]
        )
        linY = detrend(
            self.imu_data["linear_acceleration.y"].to_numpy()
            - self.imu_data["linear_acceleration.y"][0]
        )
        linZ = detrend(
            self.imu_data["linear_acceleration.z"].to_numpy()
            - self.imu_data["linear_acceleration.z"][0]
        )
        staticAngVel = []
        for i in tqdm.tqdm(range(1, len(linX))):
            delX = linX[i] - linX[i - 1]
            delY = linY[i] - linY[i - 1]
            delZ = linZ[i] - linZ[i - 1]
            delAcc = np.sqrt(delX**2 + delY**2 + delZ**2)
            if (
                abs(delX) < 0.3
                and abs(delY) < 0.3
                and abs(delZ) < 0.3
                and abs(delAcc) < 0.3
            ):
                staticAngVel.append(self.imu_data["angular_velocity.z"][i])

        staticAngVel = np.array(staticAngVel)
        avgAngVel = np.mean(staticAngVel)

        angVel = []
        for i in tqdm.tqdm(range(len(linX))):
            angVel.append(self.imu_data["angular_velocity.z"][i] - avgAngVel)

        if plot:
            plt.plot(angVel, label="Angular Velocity")
            plt.xlabel("Time")
            plt.ylabel("Angular Velocity")
            plt.legend()
            plt.grid()
            plt.title("Angular Velocity")
            plt.savefig("Angular Velocity.png")
            plt.show()

        return angVel


def calc_input():
    v = 1.0  # [m/s]
    yawrate = 0.1  # [rad/s]
    u = np.array([[v], [yawrate]])
    return u


def observation(xTrue, xd, u):
    xTrue = motion_model(xTrue, u)

    # add noise to gps x-y
    # z = observation_model(xTrue) + GPS_NOISE @ np.random.randn(2, 1)
    # print
    # add noise to input
    ud = u + INPUT_NOISE @ np.random.randn(2, 1)

    xd = motion_model(xd, ud)

    return xTrue, xd, ud


def motion_model(x, u):
    F = np.array([[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 0], [0, 0, 0, 0]])

    B = np.array(
        [
            [DT * math.cos(x[2, 0]), 0],
            [DT * math.sin(x[2, 0]), 0],
            [0.0, DT],
            [1.0, 0.0],
        ]
    )

    x = F @ x + B @ u

    return x


def observation_model(x):
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])

    z = H @ x

    return z


def jacob_f(x, u):
    """
    Jacobian of Motion Model

    motion model
    x_{t+1} = x_t+v*dt*cos(yaw)
    y_{t+1} = y_t+v*dt*sin(yaw)
    yaw_{t+1} = yaw_t+omega*dt
    v_{t+1} = v{t}
    so
    dx/dyaw = -v*dt*sin(yaw)
    dx/dv = dt*cos(yaw)
    dy/dyaw = v*dt*cos(yaw)
    dy/dv = dt*sin(yaw)
    """
    yaw = x[2, 0]
    v = u[0, 0]
    jF = np.array(
        [
            [1.0, 0.0, -DT * v * math.sin(yaw), DT * math.cos(yaw)],
            [0.0, 1.0, DT * v * math.cos(yaw), DT * math.sin(yaw)],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )

    return jF


def jacob_h():
    # Jacobian of Observation Model
    jH = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])

    return jH


def ekf_estimation(xEst, PEst, z, u):
    #  Predict
    xPred = motion_model(xEst, u)
    jF = jacob_f(xEst, u)
    PPred = jF @ PEst @ jF.T + Q

    #  Update
    jH = jacob_h()
    zPred = observation_model(xPred)
    y = z - zPred
    S = jH @ PPred @ jH.T + R
    K = PPred @ jH.T @ np.linalg.inv(S)
    xEst = xPred + K @ y
    PEst = (np.eye(len(xEst)) - K @ jH) @ PPred
    return xEst, PEst


def main():
    base_dir = pathlib.Path(__file__).resolve().parent
    bag_path = base_dir / "2023-10-19-14-14-38-filtered.bag"
    output_dir = base_dir / "csv"

    # Update these to match the bag's topic names.
    gps_topic = "/gps/fix"
    imu_topic = "/imu/imu_uncompensated"
    ground_truth_topic = "/vehicle/gps/fix"

    if bag_path.exists():
        gpsCsv, imuCsv, gdnTruth = extract_bag_to_csv(
            bag_path,
            gps_topic,
            imu_topic,
            output_dir,
            ground_truth_topic=ground_truth_topic,
        )
    else:
        gpsCsv = output_dir / "gps-fix.csv"
        imuCsv = output_dir / "imu-imu_uncompensated.csv"
        gdnTruth = output_dir / "vehicle-gps-fix.csv"

    gndTruth = None
    if gdnTruth and pathlib.Path(gdnTruth).exists():
        gndTruth = pd.read_csv(gdnTruth)

    dk = deadReckoning(gpsCsv, imuCsv)
    plot = False
    fwdVel = dk.getfwdVel2(plot)
    # fwdVel = dk.getfwdVel(plot)
    yaw = dk.removeBiasYaw(plot)
    utmx, utmY = dk.converttoUTM(dk.gps_data)
    gndX, gndY = (None, None)
    if gndTruth is not None:
        gndX, gndY = dk.converttoUTM(gndTruth)
    yawRates = dk.getangVel(plot)
    print(__file__ + " start!!")

    time = 0.0

    # State Vector [x y yaw v]'
    xEst = np.zeros((4, 1))
    xTrue = np.zeros((4, 1))
    PEst = np.eye(4)

    xDR = np.zeros((4, 1))  # Dead reckoning

    # history
    hxEst = xEst
    hxTrue = xTrue
    hxDR = xTrue
    hz = np.zeros((2, 1))

    k = 0
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]])
    z = np.array([[0], [0], [0], [0]])
    z = H @ z
    for i in tqdm.tqdm(range(len(fwdVel))):
        v = fwdVel[i]
        yawrate = yawRates[i]
        u = np.array([[v], [yawrate]])
        xTrue, xDR, ud = observation(xTrue, xDR, u)
        if i < len(utmx):
            if np.isnan(utmx[i]) != True and np.isnan(utmY[i]) != True:
                z = np.array([[utmx[i]], [utmY[k]], [yaw[i]], [v]])
                z = H @ z
                xEst, PEst = ekf_estimation(xEst, PEst, z, ud)
            k += 1
            # store data history
            hxEst = np.hstack((hxEst, xEst))
            hxDR = np.hstack((hxDR, xDR))
            hxTrue = np.hstack((hxTrue, xTrue))
            hz = np.hstack((hz, z))
        if show_animation:
            plt.cla()
            # for stopping simulation with the esc key.
            plt.gcf().canvas.mpl_connect(
                "key_release_event",
                lambda event: [exit(0) if event.key == "escape" else None],
            )
            plt.plot(hz[0, :], hz[1, :], ".g")
            plt.plot(hxTrue[0, :].flatten(), hxTrue[1, :].flatten(), "-b")
            plt.plot(hxDR[0, :].flatten(), hxDR[1, :].flatten(), "-k")
            plt.plot(hxEst[0, :].flatten(), hxEst[1, :].flatten(), "-r")
            plot_covariance_ellipse(xEst[0, 0], xEst[1, 0], PEst)
            plt.axis("equal")
            plt.grid(True)
            plt.pause(0.001)

    # ==================== COMPREHENSIVE ANALYSIS PLOTS ====================
    output_dir = base_dir
    
    # Create figure with multiple subplots
    fig = plt.figure(figsize=(16, 12))
    
    # Plot 1: Main Trajectory Comparison
    ax1 = fig.add_subplot(2, 3, 1)
    ax1.plot(hz[0, :], hz[1, :], ".g", markersize=1, alpha=0.5, label="GPS Measurements")
    ax1.plot(hxDR[0, :].flatten(), hxDR[1, :].flatten(), "-k", linewidth=1, label="Dead Reckoning")
    ax1.plot(hxEst[0, :].flatten(), hxEst[1, :].flatten(), "-r", linewidth=1.5, label="EKF Estimate")
    if gndX is not None and gndY is not None:
        ax1.plot(gndX, gndY, "-y", linewidth=1, label="Ground Truth")
    ax1.set_xlabel("East [m]")
    ax1.set_ylabel("North [m]")
    ax1.set_title("Trajectory Comparison")
    ax1.legend(fontsize=8)
    ax1.grid(True)
    ax1.axis("equal")
    
    # Plot 2: X Position over time
    ax2 = fig.add_subplot(2, 3, 2)
    time_idx = np.arange(hxEst.shape[1]) * DT
    ax2.plot(time_idx, hz[0, :hxEst.shape[1]], 'g.', markersize=1, alpha=0.3, label="GPS X")
    ax2.plot(time_idx, hxDR[0, :].flatten(), 'k-', linewidth=0.5, label="DR X")
    ax2.plot(time_idx, hxEst[0, :].flatten(), 'r-', linewidth=1, label="EKF X")
    ax2.set_xlabel("Time [s]")
    ax2.set_ylabel("X Position [m]")
    ax2.set_title("X Position Over Time")
    ax2.legend(fontsize=8)
    ax2.grid(True)
    
    # Plot 3: Y Position over time
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(time_idx, hz[1, :hxEst.shape[1]], 'g.', markersize=1, alpha=0.3, label="GPS Y")
    ax3.plot(time_idx, hxDR[1, :].flatten(), 'k-', linewidth=0.5, label="DR Y")
    ax3.plot(time_idx, hxEst[1, :].flatten(), 'r-', linewidth=1, label="EKF Y")
    ax3.set_xlabel("Time [s]")
    ax3.set_ylabel("Y Position [m]")
    ax3.set_title("Y Position Over Time")
    ax3.legend(fontsize=8)
    ax3.grid(True)
    
    # Plot 4: Yaw angle over time
    ax4 = fig.add_subplot(2, 3, 4)
    yaw_est = hxEst[2, :].flatten()
    ax4.plot(time_idx, np.rad2deg(yaw_est), 'r-', linewidth=1, label="EKF Yaw")
    ax4.plot(time_idx[:len(yaw)], yaw[:len(time_idx)], 'b-', linewidth=0.5, alpha=0.5, label="IMU Yaw")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Yaw [deg]")
    ax4.set_title("Yaw Angle Over Time")
    ax4.legend(fontsize=8)
    ax4.grid(True)
    
    # Plot 5: Velocity over time
    ax5 = fig.add_subplot(2, 3, 5)
    vel_est = hxEst[3, :].flatten()
    ax5.plot(time_idx, vel_est, 'r-', linewidth=1, label="EKF Velocity")
    ax5.plot(time_idx[:len(fwdVel)], fwdVel[:len(time_idx)], 'b-', linewidth=0.5, alpha=0.5, label="IMU Velocity")
    ax5.set_xlabel("Time [s]")
    ax5.set_ylabel("Velocity [m/s]")
    ax5.set_title("Velocity Over Time")
    ax5.legend(fontsize=8)
    ax5.grid(True)
    
    # Plot 6: Position Error (EKF vs GPS)
    ax6 = fig.add_subplot(2, 3, 6)
    error_x = hxEst[0, :].flatten() - hz[0, :hxEst.shape[1]]
    error_y = hxEst[1, :].flatten() - hz[1, :hxEst.shape[1]]
    error_total = np.sqrt(error_x**2 + error_y**2)
    ax6.plot(time_idx, error_total, 'r-', linewidth=0.5, label="Position Error")
    ax6.axhline(y=np.mean(error_total), color='b', linestyle='--', label=f"Mean: {np.mean(error_total):.2f}m")
    ax6.set_xlabel("Time [s]")
    ax6.set_ylabel("Error [m]")
    ax6.set_title("EKF Position Error vs GPS")
    ax6.legend(fontsize=8)
    ax6.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_dir / "EKF_analysis_1.png", dpi=150)
    print(f"Saved: {output_dir / 'EKF_analysis_1.png'}")
    
    # ==================== SECOND FIGURE: IMU Analysis ====================
    fig2 = plt.figure(figsize=(16, 10))
    
    # Plot IMU accelerations
    ax7 = fig2.add_subplot(2, 3, 1)
    imu_time = np.arange(len(dk.imu_data)) * dk.dt
    ax7.plot(imu_time, dk.imu_data["linear_acceleration.x"], 'r-', linewidth=0.3, label="Acc X")
    ax7.plot(imu_time, dk.imu_data["linear_acceleration.y"], 'g-', linewidth=0.3, label="Acc Y")
    ax7.plot(imu_time, dk.imu_data["linear_acceleration.z"], 'b-', linewidth=0.3, label="Acc Z")
    ax7.set_xlabel("Time [s]")
    ax7.set_ylabel("Acceleration [m/s²]")
    ax7.set_title("IMU Linear Accelerations")
    ax7.legend(fontsize=8)
    ax7.grid(True)
    
    # Plot IMU angular velocities
    ax8 = fig2.add_subplot(2, 3, 2)
    ax8.plot(imu_time, dk.imu_data["angular_velocity.x"], 'r-', linewidth=0.3, label="Gyro X")
    ax8.plot(imu_time, dk.imu_data["angular_velocity.y"], 'g-', linewidth=0.3, label="Gyro Y")
    ax8.plot(imu_time, dk.imu_data["angular_velocity.z"], 'b-', linewidth=0.3, label="Gyro Z")
    ax8.set_xlabel("Time [s]")
    ax8.set_ylabel("Angular Velocity [rad/s]")
    ax8.set_title("IMU Angular Velocities")
    ax8.legend(fontsize=8)
    ax8.grid(True)
    
    # Plot GPS coordinates
    ax9 = fig2.add_subplot(2, 3, 3)
    ax9.plot(utmx, utmY, 'g-', linewidth=1, label="GPS Path")
    ax9.scatter(utmx[0], utmY[0], c='green', s=100, marker='o', label="Start")
    ax9.scatter(utmx[-1], utmY[-1], c='red', s=100, marker='x', label="End")
    ax9.set_xlabel("East [m]")
    ax9.set_ylabel("North [m]")
    ax9.set_title("GPS Trajectory (UTM)")
    ax9.legend(fontsize=8)
    ax9.grid(True)
    ax9.axis("equal")
    
    # Plot Forward Velocity from IMU
    ax10 = fig2.add_subplot(2, 3, 4)
    ax10.plot(imu_time[:len(fwdVel)], fwdVel, 'b-', linewidth=0.5)
    ax10.set_xlabel("Time [s]")
    ax10.set_ylabel("Velocity [m/s]")
    ax10.set_title("Forward Velocity (from IMU integration)")
    ax10.grid(True)
    
    # Plot Yaw from IMU
    ax11 = fig2.add_subplot(2, 3, 5)
    ax11.plot(imu_time[:len(yaw)], yaw, 'b-', linewidth=0.5)
    ax11.set_xlabel("Time [s]")
    ax11.set_ylabel("Yaw [deg]")
    ax11.set_title("Yaw Angle (from IMU orientation)")
    ax11.grid(True)
    
    # Plot Yaw Rate
    ax12 = fig2.add_subplot(2, 3, 6)
    ax12.plot(imu_time[:len(yawRates)], yawRates, 'b-', linewidth=0.3)
    ax12.set_xlabel("Time [s]")
    ax12.set_ylabel("Yaw Rate [rad/s]")
    ax12.set_title("Yaw Rate (Angular Velocity Z)")
    ax12.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_dir / "EKF_analysis_2_IMU.png", dpi=150)
    print(f"Saved: {output_dir / 'EKF_analysis_2_IMU.png'}")
    
    # ==================== THIRD FIGURE: Error Analysis ====================
    fig3 = plt.figure(figsize=(14, 10))
    
    # Dead Reckoning Error
    ax13 = fig3.add_subplot(2, 2, 1)
    dr_error_x = hxDR[0, :].flatten() - hz[0, :hxDR.shape[1]]
    dr_error_y = hxDR[1, :].flatten() - hz[1, :hxDR.shape[1]]
    dr_error_total = np.sqrt(dr_error_x**2 + dr_error_y**2)
    ax13.plot(time_idx[:len(dr_error_total)], dr_error_total, 'k-', linewidth=0.5, label="DR Error")
    ax13.plot(time_idx[:len(error_total)], error_total, 'r-', linewidth=0.5, label="EKF Error")
    ax13.set_xlabel("Time [s]")
    ax13.set_ylabel("Position Error [m]")
    ax13.set_title("Position Error Comparison: DR vs EKF")
    ax13.legend(fontsize=8)
    ax13.grid(True)
    
    # Error histogram
    ax14 = fig3.add_subplot(2, 2, 2)
    ax14.hist(error_total[~np.isnan(error_total)], bins=50, alpha=0.7, color='red', label=f"EKF (μ={np.nanmean(error_total):.2f}m)")
    ax14.hist(dr_error_total[~np.isnan(dr_error_total)], bins=50, alpha=0.5, color='black', label=f"DR (μ={np.nanmean(dr_error_total):.2f}m)")
    ax14.set_xlabel("Position Error [m]")
    ax14.set_ylabel("Frequency")
    ax14.set_title("Error Distribution")
    ax14.legend(fontsize=8)
    ax14.grid(True)
    
    # X and Y error separately
    ax15 = fig3.add_subplot(2, 2, 3)
    ax15.plot(time_idx, error_x, 'r-', linewidth=0.5, label="X Error")
    ax15.plot(time_idx, error_y, 'b-', linewidth=0.5, label="Y Error")
    ax15.set_xlabel("Time [s]")
    ax15.set_ylabel("Error [m]")
    ax15.set_title("EKF X and Y Position Errors")
    ax15.legend(fontsize=8)
    ax15.grid(True)
    
    # Cumulative error
    ax16 = fig3.add_subplot(2, 2, 4)
    cumulative_ekf = np.nancumsum(error_total) / np.arange(1, len(error_total)+1)
    cumulative_dr = np.nancumsum(dr_error_total) / np.arange(1, len(dr_error_total)+1)
    ax16.plot(time_idx[:len(cumulative_ekf)], cumulative_ekf, 'r-', linewidth=1, label="EKF Cumulative Avg")
    ax16.plot(time_idx[:len(cumulative_dr)], cumulative_dr, 'k-', linewidth=1, label="DR Cumulative Avg")
    ax16.set_xlabel("Time [s]")
    ax16.set_ylabel("Cumulative Avg Error [m]")
    ax16.set_title("Cumulative Average Error")
    ax16.legend(fontsize=8)
    ax16.grid(True)
    
    plt.tight_layout()
    plt.savefig(output_dir / "EKF_analysis_3_errors.png", dpi=150)
    print(f"Saved: {output_dir / 'EKF_analysis_3_errors.png'}")
    
    # ==================== ORIGINAL MAIN PLOT ====================
    plt.figure(figsize=(12, 8))
    plt.plot(hz[0, :], hz[1, :], ".g", markersize=2, alpha=0.5, label="GPS Measurements")
    plt.plot(hxTrue[0, :].flatten(), hxTrue[1, :].flatten(), "-b", linewidth=1, label="GPS")
    plt.plot(hxDR[0, :].flatten(), hxDR[1, :].flatten(), "-k", linewidth=1, label="Dead Reckoning")
    plt.plot(hxEst[0, :].flatten(), hxEst[1, :].flatten(), "-r", linewidth=1.5, label="EKF")
    if gndX is not None and gndY is not None:
        plt.plot(gndX, gndY, "-y", linewidth=1, label="Ground Truth")
    plot_covariance_ellipse(xEst[0, 0], xEst[1, 0], PEst)
    plt.xlabel("East [m]")
    plt.ylabel("North [m]")
    plt.title("EKF Localization: GPS + IMU Sensor Fusion")
    plt.axis("equal")
    plt.grid(True)
    plt.legend()
    plt.savefig(output_dir / "EKF.png", dpi=150)
    print(f"Saved: {output_dir / 'EKF.png'}")
    
    # Print summary statistics
    print("\n" + "="*50)
    print("EKF ANALYSIS SUMMARY")
    print("="*50)
    print(f"Total samples processed: {hxEst.shape[1]}")
    print(f"Time duration: {time_idx[-1]:.2f} seconds")
    print(f"\nPosition Error Statistics (EKF vs GPS):")
    print(f"  Mean Error: {np.nanmean(error_total):.3f} m")
    print(f"  Std Error:  {np.nanstd(error_total):.3f} m")
    print(f"  Max Error:  {np.nanmax(error_total):.3f} m")
    print(f"  Min Error:  {np.nanmin(error_total):.3f} m")
    print(f"\nDead Reckoning Error Statistics:")
    print(f"  Mean Error: {np.nanmean(dr_error_total):.3f} m")
    print(f"  Std Error:  {np.nanstd(dr_error_total):.3f} m")
    print(f"\nImprovement: {(np.nanmean(dr_error_total) - np.nanmean(error_total)) / np.nanmean(dr_error_total) * 100:.1f}% reduction in mean error")
    print("="*50)
    
    plt.show()


if __name__ == "__main__":
    main()
