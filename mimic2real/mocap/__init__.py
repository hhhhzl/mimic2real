"""Motion capture (OptiTrack Motive) as the robot's odometry.

  natnet      Motive's NatNet stream: parser, UDP source, raw log, and encoders for simulation
  pelvis      the pelvis position and velocity from captured poses and the IMU (Kalman filter)
  odometry    ``MocapOdometry``: receiver thread + estimator, in RoboJuDo's odometry conventions

Standard library and numpy only, so it loads and is tested without RoboJuDo or the Unitree SDK.
The robot environment (``mimic2real.deploy.unitree_env``) uses it with ``odometry_type="MOCAP"``.
"""
