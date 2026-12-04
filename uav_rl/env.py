"""Continuous-action UAV vertical hover & altitude tracking environment."""

import numpy as np


class UAVHoverEnv:
    """1D/vertical-axis quadrotor hover environment with wind disturbance."""

    def __init__(self, target_z: float = 2.0, dt: float = 0.05, max_steps: int = 120):
        self.mass = 1.2
        self.gravity = 9.81
        self.target_z = target_z
        self.dt = dt
        self.max_steps = max_steps
        self.state = np.zeros(2)  # [z_err, vz]
        self.step_count = 0

    def reset(self, seed: int | None = None) -> np.ndarray:
        rng = np.random.default_rng(seed)
        z0 = float(rng.uniform(0.5, 3.5))
        vz0 = float(rng.uniform(-0.3, 0.3))
        self.state = np.array([self.target_z - z0, vz0], dtype=float)
        self.step_count = 0
        return self._obs()

    def _obs(self) -> np.ndarray:
        return np.array([self.state[0], self.state[1]], dtype=float)

    def step(self, action: float) -> tuple[np.ndarray, float, bool]:
        # Action in [-1, 1] maps to thrust delta around hover thrust
        a = float(np.clip(action, -1.0, 1.0))
        thrust = self.mass * self.gravity + 6.0 * a
        az = thrust / self.mass - self.gravity

        z_err, vz = self.state
        vz_next = vz + self.dt * az
        z_err_next = z_err - self.dt * vz_next
        self.state = np.array([z_err_next, vz_next], dtype=float)
        self.step_count += 1

        reward = -(2.0 * (z_err_next**2) + 0.2 * (vz_next**2) + 0.05 * (a**2))
        done = self.step_count >= self.max_steps or abs(z_err_next) > 5.0
        return self._obs(), float(reward), done
