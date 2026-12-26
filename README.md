# Extended Kalman Filter (EKF) for GPS, IMU and Wheel-Speed Fusion

This project estimates where a car is, which way it points and how fast it drives. An Extended Kalman Filter combines three sensors:

- **IMU** (about 200 Hz): yaw rate and forward acceleration, used to predict the motion.
- **GPS** (about 10 Hz): position, used to correct the drift of the prediction.
- **Wheel speed** (50 Hz): keeps the speed right, also when GPS is missing, and shows when a GPS fix can't be true.

The data is a 51-minute recording of a real drive. GPS is missing for 22% of the time after the first fix, including one gap of 462 seconds.

[REPORT.md](Robotics_sensor/REPORT.md) has more detail on the data, the design choices and the results.

## Results

![Trajectory](Robotics_sensor/EKF.png)

The same recording, with and without wheel speed:

| | GPS + IMU | GPS + IMU + wheel speed |
|---|---|---|
| Estimated speed range | -17.7 to 175.0 m/s | -0.1 to 20.7 m/s |
| Distance to the first good fix after the 462 s gap | 1,277 m | 151 m |
| Median distance to the car's own GPS, while GPS is available | 3.80 m | 3.57 m |

Wheel speed matters most when GPS is missing. Without it, small errors in the acceleration add up until the speed is impossible. With it, the filter was 151 m off after driving about 2.8 km without GPS.

The car's own GPS is a second receiver in the car. It is a useful comparison but not an exact one: it has errors of its own, so the small difference in the last row doesn't show that one version is more accurate.

### Trajectory Comparison
![EKF Analysis](Robotics_sensor/EKF_analysis_1.png)

The EKF (red) follows the GPS fixes (green) and continues through the outages (shaded). Dead reckoning (black) uses the IMU and wheel speed but no GPS, so it drifts. The reference (yellow) is the car's own GPS. The green points away from the track are false fixes, which the filter rejects.

### IMU Data Analysis
![IMU Analysis](Robotics_sensor/EKF_analysis_2_IMU.png)

Top: raw IMU signals. Bottom: forward acceleration and yaw rate after subtracting the estimated biases, with the detected standstills.

### Error Analysis
![Error Analysis](Robotics_sensor/EKF_analysis_3_errors.png)

Distance to the car's own GPS over time, on a log scale. The error grows during the outages and drops again once GPS returns.

### Effect of Wheel Speed
![Effect of wheel speed](Robotics_sensor/EKF_analysis_4_wheel_speed.png)

The same drive with wheel speed (red) and without it (blue). Without it, the speed climbs to 175 m/s in the long outage and the track leaves the map; the blue line continues for kilometers outside the frame. At worst the two versions are 18.6 km apart. While GPS is available, they typically differ by less than half a meter.

### GPS Fixes
![GPS fixes](Robotics_sensor/EKF_analysis_5_gps_fixes.png)

The fixes that the filter used (green) and rejected (purple), and how far each one was from the prediction. The right plot shows the largest false jump: GPS comes back 700 m away, and the filter stays on the road. The single green point at 151 m is the first fix after the long outage, which the filter uses to correct its drift.

### Position Uncertainty
![Position uncertainty](Robotics_sensor/EKF_analysis_6_uncertainty.png)

The filter's own estimate of its position error (blue) and the distance to the car's own GPS (red). When GPS returned after the long outage, the filter expected an error of about 378 m and was 151 m off. Outside that outage it is too confident, see [Limitations](#limitations).

---

## Extended Kalman Filter Theory

### State Vector

The EKF tracks six values:

```
x = [E, N, θ, v, b_g, b_a]ᵀ
```

Where:
- `E, N` - East and north position in meters, measured from the first GPS fix
- `θ` - Yaw angle in radians, 0 = east, counterclockwise
- `v` - Forward velocity (m/s)
- `b_g` - Gyro bias (rad/s)
- `b_a` - Accelerometer bias (m/s²)

### Motion Model (Prediction Step)

The inputs are the yaw rate `ω` and the forward acceleration `a` from the IMU:

```
E_{k+1}   = E_k + v_k · cos(θ_k) · Δt
N_{k+1}   = N_k + v_k · sin(θ_k) · Δt
θ_{k+1}   = θ_k + (ω - b_g) · Δt
v_{k+1}   = v_k + (a - b_a) · Δt
b_g, b_a    stay the same
```

`Δt` is the real time between two IMU samples.

**State Transition Matrix (Jacobian):**

```
      ┌                                                    ┐
      │ 1   0   -v·sin(θ)·Δt   cos(θ)·Δt     0      0      │
      │ 0   1    v·cos(θ)·Δt   sin(θ)·Δt     0      0      │
F =   │ 0   0         1            0        -Δt     0      │
      │ 0   0         0            1         0     -Δt     │
      │ 0   0         0            0         1      0      │
      │ 0   0         0            0         0      1      │
      └                                                    ┘
```

### Observation Models (Correction Step)

Each measurement reads part of the state directly:

| Measurement | Value | Reads | When |
|---|---|---|---|
| GPS | `[E_gps, N_gps]` | `E, N` | At every fix that passes the checks below |
| Wheel speed | `v_wheel` | `v` | Every 20 IMU samples (about 0.1 s) |
| Zero velocity | `0` | `v` | Every 20 IMU samples while standing still |
| Gyro at standstill | `ω` | `b_g` | Together with zero velocity |

For GPS, the observation matrix is:

```
      ┌                        ┐
H =   │ 1   0   0   0   0   0  │
      │ 0   1   0   0   0   0  │
      └                        ┘
```

The others have a single row, with a 1 in the column of `v` or `b_g`.

### EKF Algorithm

#### 1. Prediction Step

```python
x = f(x, ω, a)              # motion model
P = F @ P @ F.T + Q * Δt
```

#### 2. Correction Step (Update)

```python
y = z - H @ x                                  # residual
S = H @ P @ H.T + R                            # its covariance
K = P @ H.T @ inv(S)                           # Kalman gain
x = x + K @ y
P = (I - K @ H) @ P @ (I - K @ H).T + K @ R @ K.T
```

The last line is the Joseph form of the covariance update, which keeps `P` symmetric.

---

## Checking GPS Fixes

GPS can be wrong by a lot. At one point in this recording it comes back about 700 m from the car. A fix therefore has to pass two checks:

1. **Can the car have got there?** The fix may be no further from the filter's position at the last accepted fix than the distance the wheels rolled since then, plus 10.5 m for GPS noise.
2. **Does it fit the prediction?** `yᵀ S⁻¹ y` must be at most 13.8, the 99.9% chi-square limit for two values.

A fix that fails either check is ignored. In this recording, 719 of 21,871 fixes are rejected.

### Recovery

If the filter itself is wrong, it must not reject GPS forever. The filter compares how far the rejected fixes have moved with how far its own track has moved. If the two agree to within 10.5 m while the wheels roll 100 m, the fixes are believed: the uncertainty in position is raised by the size of the residual, and the fix is accepted. If they disagree, the count starts again. This recording never needs it.

With `--no-wheel-speed`, only the second check is used, and the filter trusts GPS again when more than 5 seconds have passed since the last accepted fix.

---

## Standstill and IMU Biases

IMU biases are part of the state, so the filter keeps estimating them during the drive.

The car counts as standing still when three things are true:

- the acceleration varies little over about one second
- the angular velocity varies little over the same time
- the wheel speed is zero

"Little" means less than three times the 5th percentile of the whole recording, so the limit adapts to the sensor and the engine vibration. While the car stands still, the velocity is corrected to zero, and the yaw rate that the gyro still shows is its bias.

---

## Starting Alignment

The filter starts at the first GPS fix, 274 s into this recording. Its starting values are:

- **Position:** the first fix.
- **Yaw:** the IMU only gives changes in yaw. The code compares the direction of the first 100 m of the GPS track, in steps of at least 10 m, with the yaw change from the gyro, and takes the angle that lines them up.
- **Gyro bias:** the average yaw rate while standing still before the car moves off.
- **Accelerometer bias:** the average forward acceleration while standing still in the first 10 s of the recording.
- **Velocity:** zero with a standard deviation of 5 m/s, because the car may already be moving.

---

## Timestamp Matching

The sensors run at different rates, so samples are matched by time and not by row number. GPS, IMU and wheel speed use the time at which the bag received each message. Each GPS fix is applied at the first IMU sample at or after it, and wheel speed is interpolated to the IMU times.

The car's own GPS arrives up to 1.1 s late, by a varying amount, so it uses the timestamp in its messages.

---

## Coordinate Transformation

Latitude and longitude are converted to UTM meters. The zone is worked out from the first fix, which is then used as the origin:

```python
zone = int((longitude[0] + 180) // 6) + 1
projection = Proj(proj="utm", zone=zone, ellps="WGS84")
east, north = projection(longitude, latitude)
```

---

## Noise Values

### Process Noise (Q)

`Q` is diagonal. Each value is the standard deviation that the prediction gains in one second:

| State | Standard deviation after 1 s |
|---|---|
| Position (`E`, `N`) | 0.1 m |
| Yaw | 0.01 rad |
| Velocity | 0.5 m/s |
| Gyro bias | 0.0001 rad/s |
| Accelerometer bias | 0.02 m/s² |

The velocity value is large because road slope and vibration also show up as acceleration.

### Measurement Noise (R)

| Measurement | Standard deviation |
|---|---|
| GPS position | 2.0 m per axis |
| Wheel speed | 0.1 m/s and 1.5% of the speed, combined as √(0.1² + (0.015·v)²) |
| Zero velocity | 0.05 m/s |
| Gyro at standstill | 0.005 rad/s |

The wheel-speed values come from comparing wheel speed with GPS speed where GPS was most precise. The car's own GPS was not used for them.

---

## Limitations

- **Long outages still drift.** In the 462 s outage the error grew to about 5% of the distance driven.
- **One drive only.** All results are from a single recording, so they may not hold for other roads or cars.
- **Wheel speed has no sign.** Reversing counts as driving forward. In this recording that only affects 12.5 m of parking at the end.
- **The 100 m recovery distance is a judgement.** It was chosen and tried on this same drive.
- **The filter is too confident outside the long outage.** While GPS is available it typically claims an error of 0.45 m, but the car's own GPS is about 3.6 m away. Part of that is the error of the reference. After the last GPS fix it claims at most 2.6 m, while the distance grows to about 25 m.
- **No exact reference.** This data can't show that the filter is better than GPS when GPS is good.

---

## Project Structure

```
├── README.md
├── requirements.txt
└── Robotics_sensor/
    ├── EKF.py                    # The filter, data loading and plots
    ├── utils/
    │   ├── __init__.py
    │   └── plot.py               # Covariance ellipse plotting
    ├── EKF.png                   # Trajectory
    ├── EKF_analysis_1.png        # Trajectory, position, yaw, velocity, biases
    ├── EKF_analysis_2_IMU.png    # IMU signals
    ├── EKF_analysis_3_errors.png # Distance to the car's own GPS
    ├── EKF_analysis_4_wheel_speed.png  # With and without wheel speed
    ├── EKF_analysis_5_gps_fixes.png    # Used and rejected GPS fixes
    ├── EKF_analysis_6_uncertainty.png  # The filter's own uncertainty
    ├── README.md
    └── REPORT.md                 # Technical report
```

---

## Data

The recording is a ROS 1 bag named `2023-10-19-14-14-38-filtered.bag`. It is about 0.9 GB, which is too large for this repository, so it is not included. The code reads these topics:

| Topic | Content |
|---|---|
| `/gps/fix` | GPS position |
| `/imu/imu_uncompensated` | Acceleration and angular velocity |
| `/vehicle/twist` | Wheel speed, not needed with `--no-wheel-speed` |
| `/vehicle/gps/fix` | The car's own GPS, only for comparison and optional |

ROS itself is not needed.

---

## Dependencies

Python 3.10 or newer:

```bash
pip install -r requirements.txt
```

---

## Usage

Run the filter and give it the path to the bag:

```bash
cd Robotics_sensor
python EKF.py --bag path/to/2023-10-19-14-14-38-filtered.bag
```

Without `--bag`, the script looks for the bag in `Robotics_sensor/`.

The first run saves the sensor data as CSV files in `Robotics_sensor/csv/`. Later runs use those files and don't need the bag. To use another bag, delete that folder first.

To run the version without wheel speed and keep its plots separate:

```bash
python EKF.py --no-wheel-speed --output-dir no_wheel_speed
```

| Option | Meaning |
|---|---|
| `--bag` | Path to the bag |
| `--csv-dir` | Folder for the CSV files |
| `--output-dir` | Folder for the plots; by default they replace the ones in `Robotics_sensor/` |
| `--no-wheel-speed` | Use only GPS and IMU |
| `--show` | Also open the plots in windows |

The script prints a summary and saves seven plots. With wheel speed, it also runs the filter once without it for the comparison plot. With `--no-wheel-speed`, that plot is left out.

---

## References

- Thrun, S., Burgard, W., & Fox, D. (2005). *Probabilistic Robotics*. MIT Press.
- Welch, G., & Bishop, G. (1995). *An Introduction to the Kalman Filter*. UNC Chapel Hill.
