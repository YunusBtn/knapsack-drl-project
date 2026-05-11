"""Classical baselines for the 0/1 knapsack problem."""
from __future__ import annotations

import numpy as np


def greedy_value_density(weights: np.ndarray, values: np.ndarray, capacity: float) -> float:
    """Value-density greedy baseline.

    Items are sorted by descending value/weight ratio and selected if they fit.
    This is fast but not guaranteed to be optimal for 0/1 knapsack.
    """
    order = np.argsort(-(values / (weights + 1e-9)))
    remaining = float(capacity)
    total = 0.0
    for idx in order:
        weight = float(weights[idx])
        if weight <= remaining:
            remaining -= weight
            total += float(values[idx])
    return float(total)


def dynamic_programming_optimal(weights: np.ndarray, values: np.ndarray, capacity: float) -> float:
    """Pseudo-polynomial dynamic programming optimum for integer weights."""
    cap = int(capacity)
    dp = np.zeros(cap + 1, dtype=np.float32)
    for weight, value in zip(weights.astype(int), values.astype(np.float32)):
        if weight <= cap:
            # NumPy evaluates the right-hand side before assignment, so each item
            # is used at most once. This is the vectorized equivalent of the
            # descending-capacity 0/1 knapsack update.
            dp[weight:] = np.maximum(dp[weight:], dp[:-weight] + value)
    return float(np.max(dp))
