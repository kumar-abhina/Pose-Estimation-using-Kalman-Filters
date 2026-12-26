# GPS, IMU and Wheel-Speed Fusion using an Extended Kalman Filter
## Technical Report

The [main README](../README.md) covers the equations, noise values and usage. This report covers the data, the reasons for the design and the results in more detail.

## Table of Contents
1. [Problem](#1-problem)
2. [The Dataset](#2-the-dataset)
3. [Design Choices](#3-design-choices)
4. [Code Overview](#4-code-overview)
5. [Results](#5-results)
6. [Conclusion](#6-conclusion)

---

## 1. Problem

The goal is to estimate a car's position, yaw and speed about 200 times per second, also when GPS is missing or wrong. Each sensor covers a weakness of the others:

| Sensor | Strength | Weakness |
|--------|----------|----------|
| **GPS** | Absolute position, no drift | About 10 Hz, can drop out or jump |
| **IMU** | About 200 Hz, smooth | Errors add up over time |
| **Wheel speed** | Speed without drift | No direction, and no sign when reversing |

An Extended Kalman Filter fits this problem because the motion depends on the sine and cosine of the yaw. The filter linearizes the motion around the current estimate at each step.

---

## 2. The Dataset

The recording is a ROS 1 bag, `2023-10-19-14-14-38-filtered.bag`, 3,082 s long.

| Topic | Sensor | Rate | Messages |
|-------|--------|------|----------|
| `/gps/fix` | GPS | 10 Hz | 30,758, of which 21,871 have a fix |
| `/imu/imu_uncompensated` | IMU | 200 Hz | 616,322 |
| `/vehicle/twist` | Wheel speed | 50 Hz | 153,852 |
| `/vehicle/gps/fix` | The car's own GPS | 1 Hz | 3,046, of which 2,768 have a fix |

The first GPS fix comes 274 s after the start, so the filter runs over the remaining 2,809 s. In that time there are three gaps between fixes of more than two seconds:

| GPS returns at | Length of the gap |
|---|---|
| 1,873.6 s | 461.8 s |
| 1,943.7 s | 16.6 s |
| 2,952.5 s | 8.9 s |

The last fix is 129 s before the end of the recording.

### The reference

The car's own GPS is used for comparison only. The filter never uses it. It is not an exact reference: during the long outage it jumps by about 550 m within a second, which the car can't do. Errors measured against it during outages are therefore only rough.

---

## 3. Design Choices

### Biases in the state

The gyro in this recording shows about 2.1 deg/s while the car stands still. If that were not corrected, the yaw would make a full turn about every three minutes. The gyro and accelerometer biases are therefore part of the state and are estimated all the time, and the standstills measure the gyro bias directly.

The accelerometer bias also absorbs road slope. On a hill, gravity adds to the forward acceleration, and one sensor can't tell the two apart.

### Wheel speed

With only GPS and IMU, the speed has nothing to hold on to when GPS is missing. In the long outage the slope error built up until the filter estimated 175 m/s. The wheels never report more than 20.6 m/s. Wheel speed measures the speed directly and stops this.

The uncertainty has two parts. The first, 0.1 m/s, covers the scatter against GPS speed, which was about 0.09 m/s where GPS was most precise. The second, 1.5% of the speed, covers a scale error, for example from tire size. At higher speeds the wheel and GPS speeds differed by 1 to 1.6%.

Wheel speed also corrects the standstill detection. The IMU alone sometimes reports a standstill while the car rolls smoothly.

### Rejecting false GPS fixes

A filter that trusts GPS again after a fixed time gets pulled away when GPS stays wrong for longer than that. In this recording GPS drifts away for up to 46 seconds at a time. The rule in this project uses distance instead: rejected fixes only win if they move as far as the filter's own track, to within 10.5 m, while the wheels roll 100 m.

The 100 m is a judgement. It is about ten times the 10.5 m allowance for GPS noise, so noise alone should not be enough to pass.

---

## 4. Code Overview

```
EKF.py
├── extract_bag_to_csv()   Read the bag and save the sensors as CSV
├── load_data()            Put all sensors on one clock and in meters
├── detect_static()        Find standstills
├── initial_alignment()    Gyro bias and yaw at the first fix
├── motion_model()         Prediction
├── jacob_f()              Jacobian of the prediction
├── update()               Kalman update with an optional limit on the residual
├── run_filter()           Main loop, GPS checks and recovery
├── position_error()       Distance to the car's own GPS
├── estimate()             Load the data, set the start and run the filter
├── save_plots()           Trajectory, states, IMU signals and errors
├── plot_wheel_speed()     With and without wheel speed
├── plot_fixes()           Used and rejected GPS fixes
├── plot_uncertainty()     The filter's own uncertainty
└── main()                 Options, summary
```

For each IMU sample, `run_filter()` does the following:

1. Predict with the yaw rate and forward acceleration.
2. Every 20 samples, correct with the wheel speed, and with zero velocity and the gyro bias if the car stands still.
3. For each GPS fix that has arrived since the last sample, check it, then use or reject it.

Dead reckoning runs the same function from the same start, without GPS.

---

## 5. Results

![Trajectory](EKF.png)

### Both versions

| | GPS + IMU | GPS + IMU + wheel speed |
|---|---|---|
| Estimated speed range | -17.7 to 175.0 m/s | -0.1 to 20.7 m/s |
| Distance to the first good fix after the 462 s gap | 1,277 m | 151 m |
| GPS fixes rejected | 53 | 719 |
| Recoveries | 3 | 0 |

Distance to the car's own GPS in meters:

| | Mean | Median | RMSE | 95% | Max |
|---|---|---|---|---|---|
| GPS fixes | 8.53 | 3.85 | 41.57 | 9.18 | 706.59 |
| **With wheel speed** | | | | | |
| EKF, GPS available | 6.71 | 3.57 | 32.11 | 8.46 | 418.00 |
| EKF, during outages | 146.58 | 89.41 | 209.73 | 490.67 | 551.07 |
| EKF, whole drive | 37.48 | 4.55 | 102.39 | 254.62 | 551.07 |
| Dead reckoning | 95.50 | 85.09 | 124.11 | 268.80 | 405.77 |
| **Without wheel speed** | | | | | |
| EKF, GPS available | 9.05 | 3.80 | 46.79 | 9.99 | 706.60 |
| EKF, during outages | 3285.94 | 1069.32 | 5927.49 | 15812.19 | 18741.27 |
| EKF, whole drive | 730.07 | 4.98 | 2780.75 | 4633.85 | 18741.27 |
| Dead reckoning | 14488.58 | 18814.79 | 19954.61 | 38654.21 | 61754.39 |

- With GPS available, both versions and the GPS fixes themselves are about equally far from the car's own GPS. The differences are too small to rank them.
- Wheel speed makes the large difference in the outages.
- With wheel speed, dead reckoning ends the long outage closer to the reference than the EKF. The reference is unreliable there, so this comparison doesn't say which one is better.

### Effect of wheel speed

![Effect of wheel speed](EKF_analysis_4_wheel_speed.png)

The two versions only separate when GPS is missing or wrong. The largest distance between them is 18.6 km, at 1,721 s.

### Rejected fixes

![GPS fixes](EKF_analysis_5_gps_fixes.png)

The 719 rejected fixes fall into four stretches:

| Time | Rejected fixes | Distance between filter and fix |
|---|---|---|
| 1,244 to 1,290 s | 465 | 8 to 21 m |
| 1,399 to 1,412 s | 114 | 8 to 62 m |
| 1,924 to 1,948 s | 72 | 8 to 700 m |
| 2,936 to 2,953 s | 68 | 8 to 201 m |

The third stretch contains the largest jump. At 1,943.7 s GPS comes back 700 m from the filter's position and moves around for about 5 s. The filter ignores this and accepts GPS again at 1,948.5 s, when the two are 5 m apart. Without wheel speed, the filter jumps to the false position.

### Uncertainty

![Position uncertainty](EKF_analysis_6_uncertainty.png)

In the long outage the filter's standard deviation for the position peaks at 465 m. When GPS returned it was 378 m and the filter was 151 m off, so the error was within what the filter expected.

Outside that outage the filter is too confident. Two causes are likely. It treats GPS errors as independent from one fix to the next, but they drift slowly together. And it takes reversing for driving forward, which matters while parking at the end.

### Recovery

The recovery rule is not needed in this recording. To try it, the filter was started at 1,960 s with a wrong position, up to 1,000 m away, and a yaw error of up to 40 degrees. It was back within 5 m of GPS after about 100 m of driving.

---

## 6. Conclusion

- Wheel speed is what makes long GPS outages manageable: 151 m of error instead of 1,277 m after 462 s.
- Knowing how far the car can have moved makes it possible to reject false GPS fixes.
- Matching samples by timestamp matters, because the sensors run at different rates and GPS has gaps.

The limitations are listed in the [main README](../README.md#limitations). Useful next steps would be:

1. Test on other recordings.
2. Use the gear position to give wheel speed a sign.
3. Estimate the scale of the wheel speed in the filter.
4. Compare with a more accurate reference, such as post-processed RTK GPS.

---

## References

1. Thrun, S., Burgard, W., & Fox, D. (2005). *Probabilistic Robotics*. MIT Press.
2. Welch, G., & Bishop, G. (1995). *An Introduction to the Kalman Filter*. UNC Chapel Hill.
3. Grewal, M. S., & Andrews, A. P. (2014). *Kalman Filtering: Theory and Practice*. Wiley.
