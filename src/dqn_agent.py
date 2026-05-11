"""Deep Q-Network agent used in the knapsack experiments."""
from __future__ import annotations

import random
from collections import deque, namedtuple
from typing import Deque, Optional

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

# Single-threaded execution is much faster and more reproducible for this small
# neural network on typical laptops and teaching-lab machines.
torch.set_num_threads(1)

Transition = namedtuple("Transition", "state action reward next_state done")


class QNetwork(nn.Module):
    def __init__(self, state_dim: int = 10, action_dim: int = 2, hidden_dim: int = 64) -> None:
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, action_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class DQNAgent:
    def __init__(
        self,
        state_dim: int = 10,
        action_dim: int = 2,
        hidden_dim: int = 64,
        learning_rate: float = 7e-4,
        gamma: float = 0.99,
        replay_size: int = 20_000,
        seed: int = 42,
    ) -> None:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.q_network = QNetwork(state_dim, action_dim, hidden_dim)
        self.target_network = QNetwork(state_dim, action_dim, hidden_dim)
        self.target_network.load_state_dict(self.q_network.state_dict())
        self.optimizer = torch.optim.Adam(self.q_network.parameters(), lr=learning_rate)
        self.replay_buffer: Deque[Transition] = deque(maxlen=replay_size)
        self.learn_steps = 0
        self.environment_steps = 0

    def act(self, state: np.ndarray, epsilon: float = 0.0) -> int:
        if random.random() < epsilon:
            return random.randrange(self.action_dim)
        with torch.no_grad():
            tensor_state = torch.tensor(state, dtype=torch.float32).unsqueeze(0)
            q_values = self.q_network(tensor_state)
            return int(torch.argmax(q_values, dim=1).item())

    def remember(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: float) -> None:
        self.replay_buffer.append(Transition(state, int(action), float(reward), next_state, float(done)))

    def learn(self, batch_size: int = 64, learn_every: int = 2, target_update_every: int = 100) -> Optional[float]:
        self.environment_steps += 1
        if len(self.replay_buffer) < batch_size or self.environment_steps % learn_every != 0:
            return None

        batch = random.sample(self.replay_buffer, batch_size)
        states = torch.tensor(np.stack([t.state for t in batch]), dtype=torch.float32)
        actions = torch.tensor([t.action for t in batch], dtype=torch.int64).view(-1, 1)
        rewards = torch.tensor([t.reward for t in batch], dtype=torch.float32).view(-1, 1)
        next_states = torch.tensor(np.stack([t.next_state for t in batch]), dtype=torch.float32)
        dones = torch.tensor([t.done for t in batch], dtype=torch.float32).view(-1, 1)

        predicted_q = self.q_network(states).gather(1, actions)
        with torch.no_grad():
            target_q = rewards + (1.0 - dones) * self.gamma * self.target_network(next_states).max(dim=1, keepdim=True)[0]

        loss = F.smooth_l1_loss(predicted_q, target_q)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.q_network.parameters(), max_norm=5.0)
        self.optimizer.step()

        self.learn_steps += 1
        if self.learn_steps % target_update_every == 0:
            self.target_network.load_state_dict(self.q_network.state_dict())
        return float(loss.detach().item())

    def state_dict(self) -> dict:
        return {
            "q_network": self.q_network.state_dict(),
            "target_network": self.target_network.state_dict(),
            "gamma": self.gamma,
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
        }

    def load_state_dict(self, checkpoint: dict) -> None:
        self.q_network.load_state_dict(checkpoint["q_network"])
        self.target_network.load_state_dict(checkpoint.get("target_network", checkpoint["q_network"]))
        self.gamma = float(checkpoint.get("gamma", self.gamma))
