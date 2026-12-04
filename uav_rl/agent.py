"""Lightweight Gaussian Policy Gradient (REINFORCE) agent in pure NumPy."""

import numpy as np


class GaussianPolicyAgent:
    """Linear-Gaussian policy pi(a|s) = N(w^T s, sigma^2) trained via REINFORCE."""

    def __init__(
        self,
        obs_dim: int = 2,
        lr: float = 0.01,
        gamma: float = 0.98,
        sigma: float = 0.35,
        seed: int = 42,
    ):
        self.rng = np.random.default_rng(seed)
        self.w = np.zeros(obs_dim, dtype=float)
        self.lr = lr
        self.gamma = gamma
        self.sigma = sigma

    def act(self, obs: np.ndarray, deterministic: bool = False) -> float:
        mean = float(np.dot(self.w, obs))
        if deterministic:
            return float(np.clip(mean, -1.0, 1.0))
        return float(self.rng.normal(mean, self.sigma))

    def update(
        self,
        observations: list[np.ndarray],
        actions: list[float],
        rewards: list[float],
    ) -> float:
        """Update policy weights using normalized discounted returns."""
        returns = np.zeros(len(rewards), dtype=float)
        g = 0.0
        for t in reversed(range(len(rewards))):
            g = rewards[t] + self.gamma * g
            returns[t] = g

        if np.std(returns) > 1e-6:
            adv = (returns - np.mean(returns)) / (np.std(returns) + 1e-8)
        else:
            adv = returns - np.mean(returns)

        grad = np.zeros_like(self.w)
        for obs, act, a_t in zip(observations, actions, adv):
            mean = float(np.dot(self.w, obs))
            grad += ((act - mean) / (self.sigma**2)) * obs * a_t

        self.w += self.lr * (grad / max(len(rewards), 1))
        return float(np.sum(rewards))
