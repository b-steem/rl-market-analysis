"""SARSA(0) with linear function approximation for Q(s, a).

Q(s, a) = w_a^T * phi(s), where phi(s) is the (normalized) feature vector.
Each action has its own weight vector; we stack them in W [n_actions x n_features+1]
with a bias term.

Actions are indexed by the environment's action enumeration.
"""
from __future__ import annotations
import numpy as np

class SarsaLinearAgent:
    def __init__(
        self,
        n_features: int,
        n_actions: int,
        alpha: float = 0.02,
        gamma: float = 0.99,
        epsilon: float = 0.05,
        seed: int | None = 42,
    ):
        self.n_features = n_features + 1  # +1 for bias
        self.n_actions = n_actions
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.rng = np.random.default_rng(seed)
        # weights per action
        self.W = np.zeros((n_actions, self.n_features), dtype=np.float64)

    def _phi(self, s: np.ndarray) -> np.ndarray:
        """Augment state with bias term."""
        if s.ndim == 1:
            return np.concatenate([s, np.array([1.0])], axis=0)
        else:
            bias = np.ones((s.shape[0], 1))
            return np.concatenate([s, bias], axis=1)

    def q_values(self, s: np.ndarray) -> np.ndarray:
        """Return Q(s, :) for all actions."""
        phi = self._phi(s)
        return self.W @ phi

    def select_action(self, s: np.ndarray) -> int:
        """Epsilon-greedy action selection."""
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        q = self.q_values(s)
        return int(np.argmax(q))

    def update(self, s, a, r, s_next, a_next) -> float:
        """SARSA(0) update. Returns TD error delta."""
        phi = self._phi(s)
        q_sa = float(self.W[a] @ phi)
        if s_next is None:
            target = r
        else:
            q_snext_anext = float(self.W[a_next] @ self._phi(s_next))
            target = r + self.gamma * q_snext_anext
        delta = target - q_sa
        self.W[a] += self.alpha * delta * phi
        return float(delta)

    def greedy_action(self, s: np.ndarray) -> int:
        q = self.q_values(s)
        return int(np.argmax(q))

    def freeze(self):
        """No-op for linear agent; kept for API compatibility."""
        pass