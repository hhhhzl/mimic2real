"""A point in 3-D space under a known acceleration plus white noise, seen
by position measurements: the Kalman filter behind the pelvis estimate
(numpy only).

Copied from our internal deployment code (``deploy/perception/filters.py``, commit 2a192637);
``transition``, ``process_noise`` and ``propagate`` rewritten without ``np.kron`` and
``np.concatenate`` per call (same results, several times faster), and ``copy`` added.

State (position, velocity), 6 wide. Between measurements the point moves
with `acceleration` and a white-noise acceleration of spectral density
`noise`^2 per axis.
"""

from dataclasses import dataclass

import numpy as np

_H = np.hstack((np.eye(3), np.zeros((3, 3))))
_EYE6 = np.eye(6)
# process_noise(dt, noise) = noise^2 (dt^3/3 _Q3 + dt^2/2 _Q2 + dt _Q1)
_Q3 = np.kron(np.array([[1.0, 0.0], [0.0, 0.0]]), np.eye(3))
_Q2 = np.kron(np.array([[0.0, 1.0], [1.0, 0.0]]), np.eye(3))
_Q1 = np.kron(np.array([[0.0, 0.0], [0.0, 1.0]]), np.eye(3))


def transition(dt):
    F = _EYE6.copy()
    F[0, 3] = F[1, 4] = F[2, 5] = dt
    return F


def process_noise(dt, noise):
    q = noise**2
    return (q * dt**3 / 3) * _Q3 + (q * dt**2 / 2) * _Q2 + (q * dt) * _Q1


def propagate(x, P, dt, acceleration, noise):
    """(x, P) ``dt`` later."""
    if dt <= 0.0:
        return x.copy(), P.copy()
    F = transition(dt)
    a = np.asarray(acceleration, np.float64)
    x = F @ x
    x[:3] += 0.5 * dt**2 * a
    x[3:] += dt * a
    return x, F @ P @ F.T + process_noise(dt, noise)


@dataclass
class PointFilter:
    x: np.ndarray  # [6] position, velocity
    P: np.ndarray  # [6, 6]
    time: float  # when the state holds

    @classmethod
    def start(cls, position, time, *, position_std, velocity_std, velocity=None):
        x = np.concatenate((position, np.zeros(3) if velocity is None else velocity))
        P = np.diag(np.repeat([position_std**2, velocity_std**2], 3))
        return cls(x.astype(np.float64), P, float(time))

    def copy(self):
        return PointFilter(self.x.copy(), self.P.copy(), self.time)

    def predict(self, time, acceleration=(0.0, 0.0, 0.0), noise=0.0):
        """Move the state to ``time`` (never backwards)."""
        if time > self.time:
            self.x, self.P = propagate(
                self.x, self.P, time - self.time, acceleration, noise
            )
            self.time = float(time)

    def at(self, time, acceleration=(0.0, 0.0, 0.0), noise=0.0):
        """(x, P) at ``time``, the state left as it is."""
        return propagate(self.x, self.P, time - self.time, acceleration, noise)

    def distance(self, position, std):
        """Squared Mahalanobis distance of a measured position."""
        y = np.asarray(position) - self.x[:3]
        S = self.P[:3, :3] + std**2 * np.eye(3)
        return float(y @ np.linalg.solve(S, y))

    def update(self, position, std):
        y = np.asarray(position) - self.x[:3]
        S = self.P[:3, :3] + std**2 * np.eye(3)
        K = np.linalg.solve(S, self.P[:3, :]).T  # P H^T S^-1
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ _H
        R = std**2 * np.eye(3)
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T  # Joseph form
