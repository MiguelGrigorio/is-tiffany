import numpy as np
import time

class PoseKalman:
    """
    Constant Velocity Kalman Filter for planar pose:
    state = [x, y, yaw, vx, vy, yaw_rate]
    """

    def __init__(self,
                 process_variance=(0.05, 0.05, 0.1, 0.5, 0.5, 1.0),
                 measurement_variance=(0.05, 0.05, 2.0),
                 initial_state=(0, 0, 0, 0, 0, 0)):

        self.x = np.array(initial_state, dtype=np.float64).reshape(6, 1)
        self.P = np.eye(6, dtype=np.float64)

        self.Q_base = np.diag(process_variance).astype(np.float64)
        self.R = np.diag(measurement_variance).astype(np.float64)

        self.H = np.zeros((3, 6), dtype=np.float64)
        self.H[0, 0] = 1.0
        self.H[1, 1] = 1.0
        self.H[2, 2] = 1.0

        self.last_timestamp = None

    def predict(self, dt: float):
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        Q = self.Q_base * dt

        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q

    def update(self, measurement):
        z = np.array(measurement, dtype=np.float64).reshape(3, 1)

        y = z - (self.H @ self.x)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (np.eye(6) - K @ self.H) @ self.P

    def step(self, measurement=None, timestamp=None):
        now = timestamp or time.time()

        if self.last_timestamp is None:
            dt = 0.0
        else:
            dt = max(now - self.last_timestamp, 1e-6)

        self.predict(dt)

        if measurement is not None:
            self.update(measurement)

        self.last_timestamp = now
        return tuple(self.x.flatten())