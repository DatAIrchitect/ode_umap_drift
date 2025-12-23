from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import torch
import torch.nn as nn


class VelocityNetwork(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, output_dim: int = 12):
        """Small MLP that maps (state, time) features to velocity vectors."""
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.net(inputs)


@dataclass
class SnapshotNormalizer:
    snapshots: np.ndarray

    def __post_init__(self) -> None:
        self.mean = self.snapshots.mean(axis=(0, 1))
        self.std = self.snapshots.std(axis=(0, 1)) + 1e-6

    def normalize(self, snapshots: np.ndarray) -> np.ndarray:
        """Normalize snapshots using dataset-wide mean/std."""
        return (snapshots - self.mean) / self.std

    def denormalize(self, snapshots: np.ndarray) -> np.ndarray:
        """Revert normalized snapshots back to original scale."""
        return snapshots * self.std + self.mean


class NeuralODEPredictor(nn.Module):
    def __init__(self, state_dim: int, hidden_dim: int = 256, solver: str = "rk4"):
        super().__init__()
        self.state_dim = state_dim
        self.velocity_net = VelocityNetwork(state_dim + 1, hidden_dim, state_dim)
        self.solver = solver

    def forward(self, initial_state: torch.Tensor, t_span: torch.Tensor) -> torch.Tensor:
        if self.solver == "rk4":
            return self.rk4_integrate(initial_state, t_span)
        return self.euler_integrate(initial_state, t_span)

    def velocity(self, state: torch.Tensor, t_value: torch.Tensor) -> torch.Tensor:
        """Helper that computes dx/dt for a batch of states at time t."""
        t_column = torch.ones(state.shape[0], 1, device=state.device) * t_value
        features = torch.cat([state, t_column], dim=1)
        return self.velocity_net(features)

    def euler_integrate(self, state: torch.Tensor, t_span: torch.Tensor) -> torch.Tensor:
        """Explicit Euler integration over the timeline."""
        trajectory = [state]
        for idx in range(len(t_span) - 1):
            t_curr = t_span[idx]
            dt = t_span[idx + 1] - t_curr
            velocity = self.velocity(state, t_curr)
            state = state + velocity * dt
            trajectory.append(state)
        return torch.stack(trajectory, dim=0)

    def rk4_integrate(self, state: torch.Tensor, t_span: torch.Tensor) -> torch.Tensor:
        """Classic fourth-order Runge-Kutta integrator."""
        trajectory = [state]
        for idx in range(len(t_span) - 1):
            t_curr = t_span[idx]
            dt = t_span[idx + 1] - t_curr
            k1 = self.velocity(state, t_curr)
            k2 = self.velocity(state + 0.5 * dt * k1, t_curr + 0.5 * dt)
            k3 = self.velocity(state + 0.5 * dt * k2, t_curr + 0.5 * dt)
            k4 = self.velocity(state + dt * k3, t_curr + dt)
            state = state + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            trajectory.append(state)
        return torch.stack(trajectory, dim=0)


def geometry_preservation_loss(
    predicted: torch.Tensor,
    target: torch.Tensor,
    sample_points: int = 200,
    k: int = 5,
) -> torch.Tensor:
    """
    Encourage local geometry consistency by matching kNN distance profiles
    between predicted and target trajectories.
    """
    seq_len, n_points, _ = target.shape
    if n_points <= k + 1:
        return torch.tensor(0.0, device=target.device)

    sample = min(sample_points, n_points)
    idx = torch.randperm(n_points, device=target.device)[:sample]
    pred_subset = predicted[:, idx, :]
    target_subset = target[:, idx, :]

    total = 0.0
    for t in range(seq_len):
        pred_dist = torch.cdist(pred_subset[t], pred_subset[t], p=2)
        target_dist = torch.cdist(target_subset[t], target_subset[t], p=2)
        pred_knn, _ = torch.topk(pred_dist, k=k + 1, dim=1, largest=False)
        target_knn, _ = torch.topk(target_dist, k=k + 1, dim=1, largest=False)
        total = total + torch.mean((pred_knn[:, 1:] - target_knn[:, 1:]) ** 2)

    return total / seq_len


def train_neural_ode(
    snapshots: np.ndarray,
    t_values: np.ndarray,
    epochs: int = 300,
    lr: float = 1e-3,
    seq_length: int = 16,
    batch_size: int = 32,
    geometry_weight: float = 0.2,
    geometry_sample: int = 200,
    geometry_k: int = 5,
    solver: str = "rk4",
) -> Tuple[NeuralODEPredictor, List[float]]:
    """Train the Neural ODE with MSE + optional geometry regularization."""
    print(f"\nTraining Neural ODE for {epochs} epochs...")
    snapshots_tensor = torch.from_numpy(snapshots).float()
    t_tensor = torch.from_numpy(t_values).float()

    state_dim = snapshots.shape[2]
    model = NeuralODEPredictor(state_dim=state_dim, hidden_dim=256, solver=solver)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    losses: List[float] = []

    epoch_iter = range(epochs)
    for epoch in epoch_iter:
        total_loss = 0.0
        for _ in range(batch_size):
            start = np.random.randint(0, len(snapshots) - seq_length)
            end = start + seq_length

            initial_state = snapshots_tensor[start]
            times = t_tensor[start:end]
            target = snapshots_tensor[start:end]

            predicted = model(initial_state, times)
            mse_loss = torch.mean((predicted - target) ** 2)
            geom_loss = torch.tensor(0.0, device=target.device)
            if geometry_weight > 0:
                geom_loss = geometry_preservation_loss(
                    predicted,
                    target,
                    sample_points=geometry_sample,
                    k=geometry_k,
                )
            loss = mse_loss + geometry_weight * geom_loss

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        epoch_loss = total_loss / batch_size
        losses.append(epoch_loss)
        print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.6f}")

    return model, losses


def predict_future(
    model: NeuralODEPredictor,
    last_snapshot: np.ndarray,
    future_times: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Integrate the trained model forward from the last snapshot."""
    print("\nPredicting future timesteps...")
    future_times_tensor = torch.from_numpy(future_times).float()
    with torch.no_grad():
        init = torch.from_numpy(last_snapshot).float()
        preds = model(init, future_times_tensor)
    return preds.numpy(), future_times
