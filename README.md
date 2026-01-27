# Extended Kalman Filter (EKF) for GPS/IMU Sensor Fusion

This project implements an Extended Kalman Filter to fuse GPS and IMU sensor data for accurate vehicle pose estimation. The EKF combines noisy GPS position measurements with high-frequency IMU data to produce smooth, accurate trajectory estimates.

## Results

### Trajectory Comparison
![EKF Analysis](Robotics_sensor/EKF_analysis_1.png)

The EKF (red) provides smoother trajectory estimates compared to raw GPS (green dots) and significantly outperforms dead reckoning (black) which drifts over time.

### IMU Data Analysis
![IMU Analysis](Robotics_sensor/EKF_analysis_2_IMU.png)

Raw IMU accelerations and angular velocities after bias removal and filtering.

### Error Analysis
![Error Analysis](Robotics_sensor/EKF_analysis_3_errors.png)

Position error comparison showing EKF's improvement over pure dead reckoning.

---

## Extended Kalman Filter Theory

### State Vector

The EKF tracks a 4-dimensional state vector:

```
x = [x, y, θ, v]ᵀ
```

Where:
- `x, y` - Position in UTM coordinates (meters)
- `θ` - Yaw angle (radians)
- `v` - Forward velocity (m/s)

### Motion Model (Prediction Step)

The vehicle follows a constant velocity motion model:

```
x_{k+1} = x_k + v_k · cos(θ_k) · Δt
y_{k+1} = y_k + v_k · sin(θ_k) · Δt
θ_{k+1} = θ_k + ω_k · Δt
v_{k+1} = v_k
```

**State Transition Matrix (Jacobian):**

```
        ┌                                          ┐
        │ 1   0   -v·Δt·sin(θ)    Δt·cos(θ)       │
F_k =   │ 0   1    v·Δt·cos(θ)    Δt·sin(θ)       │
        │ 0   0         1              0           │
        │ 0   0         0              1           │
        └                                          ┘
```

### Observation Model (Correction Step)

GPS provides position measurements:

```
z = [x_gps, y_gps]ᵀ
```

**Observation Matrix:**

```
        ┌                 ┐
H =     │ 1   0   0   0   │
        │ 0   1   0   0   │
        └                 ┘
```

### EKF Algorithm

#### 1. Prediction Step

```python
# Predict state
x̂⁻ = f(x̂, u)

# Predict covariance
P⁻ = F · P · Fᵀ + Q
```

Where:
- `Q` - Process noise covariance (models IMU uncertainty)
- `F` - Jacobian of motion model

#### 2. Correction Step (Update)

```python
# Innovation (measurement residual)
y = z - H · x̂⁻

# Innovation covariance
S = H · P⁻ · Hᵀ + R

# Kalman Gain
K = P⁻ · Hᵀ · S⁻¹

# Update state estimate
x̂ = x̂⁻ + K · y

# Update covariance
P = (I - K · H) · P⁻
```

Where:
- `R` - Measurement noise covariance (models GPS uncertainty)
- `K` - Kalman gain (balances prediction vs measurement trust)

---

## IMU Bias Removal

IMU sensors suffer from bias drift that accumulates over time. This implementation uses **Zero Velocity Update (ZUPT)** for bias estimation:

### Algorithm

1. **Detect Static Periods**: Identify when the vehicle is stationary by checking if acceleration changes are below threshold:
   ```python
   if |Δax| < 0.3 and |Δay| < 0.3 and |Δaz| < 0.3:
       # Vehicle is static
   ```

2. **Estimate Bias**: Average sensor readings during static periods:
   ```python
   bias = mean(sensor_readings_during_static)
   ```

3. **Remove Bias**: Subtract estimated bias from all measurements:
   ```python
   corrected = raw_measurement - bias
   ```

### Yaw Bias Removal

```python
# Collect yaw readings during static periods
static_yaw = []
for i in range(len(data)):
    if is_static(i):
        static_yaw.append(quaternion_to_euler(orientation[i]))

# Remove average bias
yaw_bias = mean(static_yaw)
corrected_yaw = raw_yaw - yaw_bias
```

---

## Low-Pass Filtering

High-frequency noise in IMU data is filtered using a **Butterworth Low-Pass Filter**:

### Implementation

```python
from scipy.signal import butter, lfilter

# Design 2nd order Butterworth high-pass filter
nyquist = 0.5 / dt  # Nyquist frequency
cutoff = 0.001      # Cutoff frequency (Hz)
b, a = butter(2, cutoff/nyquist, btype='high')

# Apply filter
filtered_acceleration = lfilter(b, a, raw_acceleration)
```

### Why Filter?

- **Remove DC offset**: High-pass removes constant bias
- **Reduce noise**: Smooths high-frequency sensor noise
- **Prevent drift**: Filtered integration produces less drift

---

## Velocity Integration

Forward velocity is computed by integrating filtered accelerations:

```python
from scipy.integrate import cumulative_trapezoid

# Integrate acceleration to get velocity
velocity = cumulative_trapezoid(filtered_accel, dx=dt, initial=0)

# Clamp negative velocities (vehicle moves forward)
velocity[velocity < 0] = 0
```

---

## Coordinate Transformation

GPS coordinates (latitude/longitude) are converted to UTM (meters) for fusion:

```python
from pyproj import Proj

# UTM projection for zone 19
proj = Proj(proj='utm', zone='19', ellps='WGS84')

# Convert GPS to UTM
utm_x, utm_y = proj(longitude, latitude)

# Normalize to start position
utm_x -= initial_x
utm_y -= initial_y
```

---

## Noise Covariance Matrices

### Process Noise (Q)

Models uncertainty in the motion model:

```python
Q = diag([0.1², 0.1², (1°)², 1.0²])
#        x     y    yaw    vel
```

### Measurement Noise (R)

Models GPS measurement uncertainty:

```python
R = diag([1.0², 1.0²])
#        x     y
```

---

## Project Structure

```
├── README.md
├── Robotics_sensor/
│   ├── EKF.py                    # Main EKF implementation
│   ├── utils/
│   │   ├── __init__.py
│   │   └── plot.py               # Covariance ellipse plotting
│   ├── EKF.png                   # Main trajectory plot
│   ├── EKF_analysis_1.png        # Trajectory comparison
│   ├── EKF_analysis_2_IMU.png    # IMU data analysis
│   └── EKF_analysis_3_errors.png # Error analysis
```

---

## Dependencies

```bash
pip install numpy pandas matplotlib scipy pyproj tqdm seaborn rosbags
```

---

## Usage

```bash
cd Robotics_sensor
python EKF.py
```

The script will:
1. Extract GPS/IMU data from ROS bag (or use existing CSVs)
2. Process IMU data (bias removal, filtering)
3. Run EKF fusion
4. Generate analysis plots

---

## References

- Thrun, S., Burgard, W., & Fox, D. (2005). *Probabilistic Robotics*. MIT Press.
- Welch, G., & Bishop, G. (1995). *An Introduction to the Kalman Filter*. UNC Chapel Hill.
