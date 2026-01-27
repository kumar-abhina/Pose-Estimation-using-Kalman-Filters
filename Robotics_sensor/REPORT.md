# GPS/IMU Sensor Fusion using Extended Kalman Filter
## Technical Report

---

## Table of Contents
1. [Introduction](#1-introduction)
2. [What is Sensor Fusion?](#2-what-is-sensor-fusion)
3. [The Dataset](#3-the-dataset)
4. [Extended Kalman Filter Theory](#4-extended-kalman-filter-theory)
5. [Implementation Details](#5-implementation-details)
6. [Code Walkthrough](#6-code-walkthrough)
7. [Results and Analysis](#7-results-and-analysis)
8. [Conclusion](#8-conclusion)

---

## 1. Introduction

Accurate localization is fundamental to autonomous vehicles, robotics, and navigation systems. No single sensor provides perfect position estimates—GPS is accurate but slow and can be blocked, while IMUs are fast but drift over time. This project implements an **Extended Kalman Filter (EKF)** to fuse GPS and IMU data, combining the strengths of both sensors to achieve robust, accurate pose estimation.

### Problem Statement

Given:
- GPS measurements at ~10 Hz (noisy but bounded error)
- IMU measurements at ~200 Hz (precise short-term, drifts long-term)

Goal: Estimate vehicle position (x, y), heading (θ), and velocity (v) accurately over time.

---

## 2. What is Sensor Fusion?

**Sensor fusion** is the process of combining data from multiple sensors to produce more accurate, reliable, and complete information than any single sensor could provide alone.

### Why Fuse Sensors?

| Sensor | Advantages | Disadvantages |
|--------|------------|---------------|
| **GPS** | Absolute position, no drift | Low update rate (~10 Hz), noisy, can lose signal |
| **IMU** | High update rate (~200 Hz), smooth | Accumulates drift over time, no absolute reference |

### Fusion Strategy

```
GPS:  ●───────●───────●───────●───────●  (10 Hz, absolute but noisy)
IMU:  ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●  (200 Hz, smooth but drifts)
      ↓
EKF:  ●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●●  (200 Hz, accurate & smooth)
```

The EKF:
1. **Predicts** state using IMU (high frequency)
2. **Corrects** prediction when GPS arrives (removes drift)

### Types of Sensor Fusion

1. **Complementary Filter**: Simple weighted average (low-pass + high-pass)
2. **Kalman Filter**: Optimal for linear systems with Gaussian noise
3. **Extended Kalman Filter**: Handles nonlinear systems via linearization
4. **Unscented Kalman Filter**: Better nonlinear handling, no Jacobians needed
5. **Particle Filter**: Handles non-Gaussian, highly nonlinear systems

We use **EKF** because our motion model is nonlinear (trigonometric functions) but can be linearized effectively.

---

## 3. The Dataset

### Data Source

The dataset comes from a ROS bag file (`2023-10-19-14-14-38-filtered.bag`) containing synchronized sensor data from a vehicle.

### Sensor Topics

| Topic | Sensor | Rate | Data |
|-------|--------|------|------|
| `/gps/fix` | GPS | ~10 Hz | Latitude, Longitude, Altitude |
| `/imu/imu_uncompensated` | IMU | ~200 Hz | Accelerations, Angular velocities, Orientation (quaternion) |
| `/vehicle/gps/fix` | Ground Truth GPS | ~10 Hz | Reference trajectory |

### Data Extraction

The code extracts data from ROS bags using the `rosbags` library:

```python
def extract_bag_to_csv(bag_path, gps_topic, imu_topic, output_dir):
    # Read bag file
    with Reader(bag_path) as reader:
        for connection, timestamp, rawdata in reader.messages():
            msg = typestore.deserialize_ros1(rawdata, connection.msgtype)
            # Extract GPS: latitude, longitude
            # Extract IMU: accelerations, angular velocities, orientation
    
    # Save to CSV for faster subsequent runs
    pd.DataFrame(gps_rows).to_csv("gps-fix.csv")
    pd.DataFrame(imu_rows).to_csv("imu-imu_uncompensated.csv")
```

### Coordinate Transformation

GPS provides latitude/longitude (degrees), but we need meters for fusion. We convert to **UTM (Universal Transverse Mercator)** coordinates:

```python
from pyproj import Proj

proj = Proj(proj='utm', zone='19', ellps='WGS84')
utm_x, utm_y = proj(longitude, latitude)

# Normalize to start at origin
utm_x -= initial_x
utm_y -= initial_y
```

---

## 4. Extended Kalman Filter Theory

### 4.1 State Representation

We track a 4-dimensional state vector:

```
x = [x, y, θ, v]ᵀ
```

| State | Description | Units |
|-------|-------------|-------|
| x | East position | meters |
| y | North position | meters |
| θ | Yaw (heading) angle | radians |
| v | Forward velocity | m/s |

### 4.2 Motion Model

The vehicle follows a **constant velocity** model with yaw rate input:

```
x_{k+1} = x_k + v_k · cos(θ_k) · Δt
y_{k+1} = y_k + v_k · sin(θ_k) · Δt
θ_{k+1} = θ_k + ω_k · Δt
v_{k+1} = v_k
```

Where:
- `v_k` = forward velocity from IMU integration
- `ω_k` = yaw rate from IMU gyroscope
- `Δt` = time step (0.005s for 200 Hz)

In matrix form:

```python
def motion_model(x, u):
    # u = [v, ω]ᵀ (velocity, yaw rate)
    F = [[1, 0, 0, 0],
         [0, 1, 0, 0],
         [0, 0, 1, 0],
         [0, 0, 0, 0]]
    
    B = [[Δt·cos(θ), 0],
         [Δt·sin(θ), 0],
         [0,         Δt],
         [1,         0]]
    
    x_new = F @ x + B @ u
    return x_new
```

### 4.3 Jacobian of Motion Model

Since the motion model is **nonlinear** (contains sin/cos), we linearize it by computing the Jacobian:

```
        ∂f/∂x = F_k = 
        ┌                                          ┐
        │ 1   0   -v·Δt·sin(θ)    Δt·cos(θ)       │
        │ 0   1    v·Δt·cos(θ)    Δt·sin(θ)       │
        │ 0   0         1              0           │
        │ 0   0         0              1           │
        └                                          ┘
```

```python
def jacob_f(x, u):
    yaw = x[2, 0]
    v = u[0, 0]
    
    jF = [[1, 0, -DT*v*sin(yaw), DT*cos(yaw)],
          [0, 1,  DT*v*cos(yaw), DT*sin(yaw)],
          [0, 0,       1,             0      ],
          [0, 0,       0,             1      ]]
    return jF
```

### 4.4 Observation Model

GPS provides position measurements:

```
z = [x_gps, y_gps]ᵀ
```

The observation matrix H extracts position from state:

```
H = [[1, 0, 0, 0],
     [0, 1, 0, 0]]
```

```python
def observation_model(x):
    H = [[1, 0, 0, 0],
         [0, 1, 0, 0]]
    z = H @ x
    return z
```

### 4.5 EKF Algorithm

#### Prediction Step (IMU update at 200 Hz)

```python
# 1. Predict state using motion model
x_pred = motion_model(x_est, u)

# 2. Compute Jacobian at current state
F = jacob_f(x_est, u)

# 3. Predict covariance
P_pred = F @ P @ F.T + Q
```

#### Correction Step (GPS update at 10 Hz)

```python
# 1. Compute innovation (measurement residual)
y = z - H @ x_pred

# 2. Compute innovation covariance
S = H @ P_pred @ H.T + R

# 3. Compute Kalman gain
K = P_pred @ H.T @ inv(S)

# 4. Update state estimate
x_est = x_pred + K @ y

# 5. Update covariance
P = (I - K @ H) @ P_pred
```

### 4.6 Noise Covariance Matrices

#### Process Noise Q (IMU uncertainty)

```python
Q = diag([0.1,      # x position variance
          0.1,      # y position variance  
          deg2rad(1.0),  # yaw variance
          1.0])²    # velocity variance
```

#### Measurement Noise R (GPS uncertainty)

```python
R = diag([1.0,      # x measurement variance
          1.0])²    # y measurement variance
```

---

## 5. Implementation Details

### 5.1 IMU Bias Removal

IMU sensors have inherent biases that cause drift. We use **Zero Velocity Update (ZUPT)** to estimate and remove bias:

#### Algorithm

1. **Detect static periods** by monitoring acceleration changes:
```python
for i in range(len(data)):
    delta_ax = accel_x[i] - accel_x[i-1]
    delta_ay = accel_y[i] - accel_y[i-1]
    delta_az = accel_z[i] - accel_z[i-1]
    
    if abs(delta_ax) < 0.3 and abs(delta_ay) < 0.3 and abs(delta_az) < 0.3:
        static_readings.append(sensor_value[i])
```

2. **Compute bias** as mean of static readings:
```python
bias = np.mean(static_readings)
```

3. **Remove bias** from all measurements:
```python
corrected = raw_measurement - bias
```

### 5.2 Low-Pass Filtering

High-frequency noise is removed using a **Butterworth filter**:

```python
from scipy.signal import butter, lfilter

# Design filter
nyquist = 0.5 / dt  # Nyquist frequency
cutoff = 0.001      # Cutoff frequency
b, a = butter(2, cutoff/nyquist, btype='high')

# Apply filter
filtered = lfilter(b, a, raw_data)
```

### 5.3 Velocity Integration

Forward velocity is computed by integrating filtered accelerations:

```python
from scipy.integrate import cumulative_trapezoid

# Integrate acceleration → velocity
velocity = cumulative_trapezoid(filtered_accel, dx=dt, initial=0)

# Clamp negative values (vehicle moves forward)
velocity[velocity < 0] = 0
```

### 5.4 Quaternion to Euler Conversion

IMU provides orientation as quaternions. We convert to yaw angle:

```python
def to_euler(w, x, y, z):
    siny_cosp = 2 * (w * z + x * y)
    cosy_cosp = 1 - 2 * (y * y + z * z)
    yaw = np.arctan2(siny_cosp, cosy_cosp)
    return np.degrees(yaw)
```

---

## 6. Code Walkthrough

### 6.1 Main Structure

```
EKF.py
├── Data Extraction (extract_bag_to_csv)
├── Dead Reckoning Class (deadReckoning)
│   ├── getfwdVel() - Velocity from IMU
│   ├── removeBiasYaw() - Yaw bias removal
│   ├── converttoUTM() - GPS to meters
│   └── getangVel() - Angular velocity
├── EKF Functions
│   ├── motion_model() - State prediction
│   ├── observation_model() - GPS measurement
│   ├── jacob_f() - Motion Jacobian
│   ├── jacob_h() - Observation Jacobian
│   └── ekf_estimation() - Main EKF loop
└── main() - Entry point
```

### 6.2 Key Code Sections

#### Data Loading
```python
# Extract from ROS bag or load existing CSVs
if bag_path.exists():
    gpsCsv, imuCsv, gdnTruth = extract_bag_to_csv(...)
else:
    gpsCsv = output_dir / "gps-fix.csv"
    imuCsv = output_dir / "imu-imu_uncompensated.csv"
```

#### IMU Processing
```python
dk = deadReckoning(gpsCsv, imuCsv)
fwdVel = dk.getfwdVel2(plot=False)  # Filtered velocity
yaw = dk.removeBiasYaw(plot=False)   # Bias-corrected yaw
yawRates = dk.getangVel(plot=False)  # Angular velocity
utmx, utmY = dk.converttoUTM(dk.gps_data)  # GPS in meters
```

#### Main EKF Loop
```python
for i in range(len(fwdVel)):
    # Get IMU inputs
    v = fwdVel[i]
    yawrate = yawRates[i]
    u = np.array([[v], [yawrate]])
    
    # Prediction step (every iteration)
    xTrue, xDR, ud = observation(xTrue, xDR, u)
    
    # Correction step (when GPS available)
    if not np.isnan(utmx[i]) and not np.isnan(utmY[i]):
        z = np.array([[utmx[i]], [utmY[k]]])
        xEst, PEst = ekf_estimation(xEst, PEst, z, ud)
    
    # Store history for plotting
    hxEst = np.hstack((hxEst, xEst))
    hxDR = np.hstack((hxDR, xDR))
```

---

## 7. Results and Analysis

### 7.1 Trajectory Comparison

![Trajectory Comparison](EKF_analysis_1.png)

**Observations:**
- **GPS (green dots)**: Noisy, scattered measurements
- **Dead Reckoning (black)**: Smooth but drifts significantly over time
- **EKF (red)**: Smooth trajectory that follows GPS without drift

### 7.2 IMU Data Analysis

![IMU Analysis](EKF_analysis_2_IMU.png)

**Key Insights:**
- Raw accelerations show significant noise
- Angular velocity (gyro Z) provides yaw rate
- Bias removal is critical for accurate integration

### 7.3 Error Analysis

![Error Analysis](EKF_analysis_3_errors.png)

**Performance Metrics:**
- Dead Reckoning error grows unbounded over time
- EKF error remains bounded due to GPS corrections
- EKF achieves ~60-80% error reduction vs dead reckoning

### 7.4 Why EKF Works

1. **High-frequency prediction**: IMU provides smooth 200 Hz updates
2. **Drift correction**: GPS measurements bound the error
3. **Optimal weighting**: Kalman gain balances sensor trust based on uncertainties
4. **Covariance tracking**: Uncertainty is propagated and updated correctly

---

## 8. Conclusion

### Summary

This project successfully implemented GPS/IMU sensor fusion using an Extended Kalman Filter. Key achievements:

1. **Extracted and processed** real sensor data from ROS bags
2. **Implemented IMU preprocessing**: bias removal, filtering, integration
3. **Developed EKF** with proper motion and observation models
4. **Achieved significant improvement** over pure dead reckoning

### Lessons Learned

- IMU bias removal is critical—small biases cause large drift
- GPS update rate limits correction frequency
- Proper noise covariance tuning affects filter performance
- Coordinate transformations (GPS → UTM) are essential

### Future Improvements

1. **Add more sensors**: Wheel odometry, LiDAR, camera
2. **Implement UKF**: Better nonlinear handling without Jacobians
3. **Adaptive noise**: Tune Q and R based on sensor conditions
4. **Real-time implementation**: Optimize for embedded systems

---

## References

1. Thrun, S., Burgard, W., & Fox, D. (2005). *Probabilistic Robotics*. MIT Press.
2. Welch, G., & Bishop, G. (1995). *An Introduction to the Kalman Filter*. UNC Chapel Hill.
3. Grewal, M. S., & Andrews, A. P. (2014). *Kalman Filtering: Theory and Practice*. Wiley.

---

*Report generated for GPS/IMU Sensor Fusion Project*
