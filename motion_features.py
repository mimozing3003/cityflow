"""Experimental planar telemetry features. Retrain before using new conventions."""
import numpy as np


def telemetry(velocity_xy, acceleration_xy, yaw_deg, dt=.1):
    """Last six or more contiguous samples ending now, yaw positive toward +y."""
    v, a, yaw = [np.asarray(t, float) for t in (velocity_xy, acceleration_xy, yaw_deg)]
    if (yaw.ndim != 1 or len(yaw) < 6 or v.shape != (len(yaw), 2)
            or a.shape != v.shape or dt != .1
            or not all(np.isfinite(t).all() for t in (v, a, yaw))):
        raise ValueError("Expected aligned finite 10 Hz planar telemetry, at least six frames")
    angle = np.unwrap(np.deg2rad(yaw))
    forward = np.column_stack((np.cos(angle), np.sin(angle)))
    c, s = forward[-1]
    vx, vy = v[-1] @ np.array([[c, -s], [s, c]])
    speeds = np.linalg.norm(v, axis=1)
    acc = (a * forward).sum(axis=1)
    omega = (angle[-1] - angle[-2]) / dt
    return np.array([vx, vy, speeds[-1], acc[-1], (speeds[-1]-speeds[-6])/(5*dt),
                     omega, omega/max(speeds[-1], .1), (acc[-1]-acc[-2])/dt])
