"""Knapsack environment for deep reinforcement learning.

The environment models the 0/1 knapsack problem as a sequential decision
process. At each step the agent sees one item and decides whether to skip it
(action 0) or put it into the knapsack (action 1). The episode ends after all
items have been considered.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class Instance:
    """A single 0/1 knapsack instance."""

    weights: np.ndarray
    values: np.ndarray
    capacity: float
    distribution: str


class KnapsackEnv:
    """OpenAI-Gym-like environment for 0/1 knapsack.

    Parameters
    ----------
    n_items:
        Number of items in every generated instance.
    distribution:
        One of ``trap``, ``uniform``, ``correlated`` or ``mixed``.
    seed:
        Seed used by the NumPy random generator.
    sort_by_density:
        If true, items are presented in decreasing value/weight order. This
        makes the classical greedy baseline and the RL policy directly
        comparable: the agent may still decide to skip a high-density item.
    """

    def __init__(
        self,
        n_items: int = 25,
        distribution: str = "mixed",
        seed: int = 42,
        sort_by_density: bool = True,
    ) -> None:
        self.n_items = int(n_items)
        self.distribution = distribution
        self.rng = np.random.default_rng(seed)
        self.sort_by_density = bool(sort_by_density)
        self.reset()

    @property
    def state_dim(self) -> int:
        return 10

    @property
    def action_dim(self) -> int:
        return 2

    def reset(self) -> np.ndarray:
        self.instance = self._generate_instance()
        self.weights = self.instance.weights.astype(np.float32)
        self.values = self.instance.values.astype(np.float32)
        self.capacity = float(self.instance.capacity)
        self.n = len(self.weights)
        self.t = 0
        self.remaining_capacity = float(self.capacity)
        self.total_value = 0.0

        self.value_scale = max(float(np.max(self.values)), 1.0)
        self.weight_scale = max(float(self.capacity), float(np.max(self.weights)), 1.0)
        self.density_scale = max(float(np.max(self.values / (self.weights + 1e-9))), 1.0)
        return self._state()

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, dict]:
        """Apply an action and return ``next_state, reward, done, info``."""
        if self.t >= self.n:
            return self._state(), 0.0, True, {}

        weight = float(self.weights[self.t])
        value = float(self.values[self.t])
        reward = 0.0
        feasible = True

        if int(action) == 1:
            if weight <= self.remaining_capacity:
                self.remaining_capacity -= weight
                self.total_value += value
                reward = value / self.value_scale
            else:
                # The negative reward teaches the agent not to choose infeasible
                # items. The item is then skipped, as in a real decision process.
                feasible = False
                reward = -0.5

        self.t += 1
        done = self.t >= self.n
        info = {
            "selected_value": self.total_value,
            "remaining_capacity": self.remaining_capacity,
            "feasible": feasible,
        }
        return self._state(), float(reward), done, info

    def _state(self) -> np.ndarray:
        """Return a normalized 10-dimensional feature vector.

        The state contains current-item information, capacity information and
        summaries of the remaining items. The full remaining list is not passed
        to the network, so the policy must learn a compact decision rule.
        """
        if self.t >= self.n:
            return np.zeros(self.state_dim, dtype=np.float32)

        weight = float(self.weights[self.t])
        value = float(self.values[self.t])
        density = value / (weight + 1e-9)

        remaining_weights = self.weights[self.t :]
        remaining_values = self.values[self.t :]
        remaining_density = remaining_values / (remaining_weights + 1e-9)

        return np.array(
            [
                weight / self.weight_scale,
                value / self.value_scale,
                density / self.density_scale,
                self.remaining_capacity / self.capacity,
                self.t / self.n,
                float(np.max(remaining_weights)) / self.weight_scale,
                float(np.max(remaining_values)) / self.value_scale,
                float(np.mean(remaining_weights)) / self.weight_scale,
                float(np.mean(remaining_values)) / self.value_scale,
                float(np.max(remaining_density)) / self.density_scale,
            ],
            dtype=np.float32,
        )

    def _generate_instance(self) -> Instance:
        if self.distribution == "uniform":
            weights, values, capacity = self._uniform_instance()
        elif self.distribution == "correlated":
            weights, values, capacity = self._correlated_instance()
        elif self.distribution == "trap":
            weights, values, capacity = self._trap_instance()
        elif self.distribution == "mixed":
            r = self.rng.random()
            if r < 0.65:
                weights, values, capacity = self._trap_instance()
            elif r < 0.85:
                weights, values, capacity = self._uniform_instance()
            else:
                weights, values, capacity = self._correlated_instance()
        else:
            raise ValueError(
                f"Unknown distribution {self.distribution!r}. Expected trap, uniform, correlated or mixed."
            )

        if self.sort_by_density:
            order = np.argsort(-(values / (weights + 1e-9)))
            weights = weights[order]
            values = values[order]

        return Instance(weights=weights, values=values, capacity=float(capacity), distribution=self.distribution)

    def _uniform_instance(self) -> Tuple[np.ndarray, np.ndarray, int]:
        weights = self.rng.integers(1, 51, size=self.n_items).astype(np.float32)
        values = self.rng.integers(10, 101, size=self.n_items).astype(np.float32)
        capacity = max(1, int(0.40 * float(np.sum(weights))))
        return weights, values, capacity

    def _correlated_instance(self) -> Tuple[np.ndarray, np.ndarray, int]:
        weights = self.rng.integers(1, 51, size=self.n_items).astype(np.float32)
        noise = self.rng.integers(-10, 31, size=self.n_items).astype(np.float32)
        values = np.maximum(1.0, weights * 2.0 + noise).astype(np.float32)
        capacity = max(1, int(0.40 * float(np.sum(weights))))
        return weights, values, capacity

    def _trap_instance(self) -> Tuple[np.ndarray, np.ndarray, int]:
        """Generate an instance family where value-density greedy is misled.

        A large high-value item has slightly lower density than two or three
        medium decoy items. Greedy takes decoys first and usually loses the large
        item, while a learned policy can reserve capacity for the future item.
        """
        capacity = int(self.rng.integers(45, 71))
        anchor_value = float(self.rng.integers(110, 151))
        anchor_weight = float(capacity)

        weights = [anchor_weight]
        values = [anchor_value]

        decoy_count = 2 + int(self.rng.integers(0, 2))
        for _ in range(decoy_count):
            decoy_weight = float(max(2, int(0.40 * capacity + self.rng.integers(-1, 2))))
            decoy_value = float(0.43 * anchor_value + self.rng.normal(0, 1))
            # Ensure the decoy density exceeds the anchor density, but the best
            # feasible decoy combination stays below the anchor's total value.
            decoy_value = max(decoy_value, decoy_weight * (anchor_value / capacity) * 1.02)
            decoy_value = min(decoy_value, 0.455 * anchor_value)
            weights.append(decoy_weight)
            values.append(decoy_value)

        while len(weights) < self.n_items:
            filler_weight = float(self.rng.integers(2, 15))
            filler_value = float(filler_weight * (anchor_value / capacity) * self.rng.uniform(0.03, 0.20))
            weights.append(filler_weight)
            values.append(max(0.5, filler_value))

        return np.array(weights, dtype=np.float32), np.array(values, dtype=np.float32), capacity
