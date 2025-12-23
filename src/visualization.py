from __future__ import annotations

from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation
from umap import UMAP

from .modeling import NeuralODEPredictor, SnapshotNormalizer


def visualize_results(
    snapshots_umap: np.ndarray,
    snapshots_norm: np.ndarray,
    t_values: np.ndarray,
    model: NeuralODEPredictor,
    predictions_umap: np.ndarray,
    pred_times: np.ndarray,
    cluster_labels: np.ndarray | None,
    normalizer: SnapshotNormalizer,
    umap_model: UMAP,
    holdout_umap: np.ndarray,
    holdout_times: np.ndarray,
    predicted_holdout_umap: np.ndarray,
) -> None:
    """Render six-panel summary figure covering history, forecasts, and errors."""
    print("\nCreating visualization...")
    fig = plt.figure(figsize=(18, 12))

    ax1 = plt.subplot(2, 3, 1)
    n_show = min(12, len(snapshots_umap))
    indices = np.linspace(0, len(snapshots_umap) - 1, n_show, dtype=int)
    total = len(snapshots_umap)
    for idx in indices:
        alpha = 0.3 + 0.7 * (idx / total)
        if cluster_labels is not None:
            scatter = ax1.scatter(
                snapshots_umap[idx, :, 0],
                snapshots_umap[idx, :, 1],
                c=cluster_labels,
                cmap="tab10",
                s=8,
                alpha=alpha,
            )
        else:
            scatter = ax1.scatter(
                snapshots_umap[idx, :, 0], snapshots_umap[idx, :, 1], s=8, alpha=alpha
            )
    ax1.set_title("Training UMAP Snapshots")
    ax1.set_xlabel("UMAP 1")
    ax1.set_ylabel("UMAP 2")
    ax1.grid(True, alpha=0.3)
    if cluster_labels is not None:
        legend1 = ax1.legend(*scatter.legend_elements(), title="Label")
        ax1.add_artist(legend1)

    ax2 = plt.subplot(2, 3, 2)
    ax2.scatter(
        snapshots_umap[-1, :, 0],
        snapshots_umap[-1, :, 1],
        alpha=0.3,
        s=10,
        c="steelblue",
        label="Last observed",
    )
    pred_indices = np.linspace(0, len(predictions_umap) - 1, 5, dtype=int)
    for idx in pred_indices:
        ax2.scatter(
            predictions_umap[idx, :, 0],
            predictions_umap[idx, :, 1],
            alpha=0.7,
            s=8,
            marker="^",
            label=f"t={pred_times[idx]:.2f}",
        )
    ax2.set_title("Future Predictions")
    ax2.set_xlabel("UMAP 1")
    ax2.set_ylabel("UMAP 2")
    ax2.legend(loc="upper right", fontsize=8)
    ax2.grid(True, alpha=0.3)

    ax3 = plt.subplot(2, 3, 3)
    overlay_steps = min(5, len(holdout_umap))
    indices = np.linspace(0, len(holdout_umap) - 1, overlay_steps, dtype=int)
    for idx in indices:
        ax3.scatter(
            holdout_umap[idx, :, 0],
            holdout_umap[idx, :, 1],
            s=10,
            alpha=0.6,
            c=f"C{idx%10}",
            marker="o",
            label=f"Actual t={holdout_times[idx]:.2f}",
        )
        ax3.scatter(
            predicted_holdout_umap[idx, :, 0],
            predicted_holdout_umap[idx, :, 1],
            s=10,
            alpha=0.85,
            marker="^",
            edgecolor="black",
            linewidth=0.3,
            c=f"C{idx%10}",
            label=f"Pred t={holdout_times[idx]:.2f}",
        )
    ax3.set_title("Holdout vs Predicted Drift (sampled)")
    ax3.set_xlabel("UMAP 1")
    ax3.set_ylabel("UMAP 2")
    ax3.grid(True, alpha=0.3)
    ax3.legend(fontsize=8, loc="upper right")

    ax4 = plt.subplot(2, 3, 4)
    point_indices = np.random.choice(snapshots_umap.shape[1], size=6, replace=False)
    for pt in point_indices:
        true_traj = snapshots_umap[:, pt, :]
        ax4.plot(
            true_traj[:, 0],
            true_traj[:, 1],
            "o-",
            alpha=0.4,
            linewidth=1.5,
            markersize=3,
        )
        with torch.no_grad():
            init_norm = torch.from_numpy(snapshots_norm[-1, pt, :]).float().unsqueeze(0)
            future_norm = model(init_norm, torch.from_numpy(pred_times).float())
        future_highdim = normalizer.denormalize(future_norm.numpy())[:, 0, :]
        future_umap = np.stack(
            [umap_model.transform(future_highdim[i][None, :])[0] for i in range(len(future_highdim))]
        )
        ax4.plot(
            future_umap[:, 0],
            future_umap[:, 1],
            "^--",
            alpha=0.7,
            linewidth=1.5,
        )
    ax4.set_title("Tracked Point Trajectories")
    ax4.set_xlabel("UMAP 1")
    ax4.set_ylabel("UMAP 2")
    ax4.grid(True, alpha=0.3)

    ax5 = plt.subplot(2, 3, 5)
    holdout_errors = np.sqrt(np.sum((predicted_holdout_umap - holdout_umap) ** 2, axis=2)).mean(axis=1)
    ax5.plot(holdout_times, holdout_errors, marker="o")
    ax5.set_title("Holdout Prediction Error (UMAP space)")
    ax5.set_xlabel("Time")
    ax5.set_ylabel("Mean point error")
    ax5.grid(True, alpha=0.3)

    ax6 = plt.subplot(2, 3, 6)
    with torch.no_grad():
        seq_len = 12
        errors = []
        for i in range(len(snapshots_norm) - seq_len):
            initial = torch.from_numpy(snapshots_norm[i]).float()
            times = torch.from_numpy(t_values[i : i + seq_len]).float()
            target = snapshots_norm[i : i + seq_len]
            predicted = model(initial, times).numpy()
            err = np.mean(np.sqrt(np.sum((predicted - target) ** 2, axis=2)))
            errors.append(err)
    ax6.plot(errors, linewidth=2)
    ax6.set_title("Training Reconstruction Error (normalized)")
    ax6.set_xlabel("Starting Time Index")
    ax6.set_ylabel("RMSE")
    ax6.grid(True, alpha=0.3)

    plt.tight_layout()
    output_path = Path("artifacts/neural_ode_results_v3.png")
    plt.savefig(output_path, dpi=150)
    print(f"Saved visualization to: {output_path}")
    plt.close(fig)


def plot_actual_vs_predicted(
    last_snapshot: np.ndarray,
    actual_future: np.ndarray,
    predicted_future: np.ndarray,
    future_times: np.ndarray,
) -> None:
    """Plot actual vs predicted holdout drift and an overlay comparison."""
    print("Creating actual vs. predicted drift chart...")
    fig, axes = plt.subplots(1, 3, figsize=(20, 6))

    color_values = np.linspace(0, 1, len(future_times))
    cmap = plt.get_cmap("plasma")
    label_indices = np.linspace(0, len(future_times) - 1, min(5, len(future_times)), dtype=int)

    def plot_sequence(ax, title, snapshots, marker, face_alpha):
        ax.scatter(
            last_snapshot[:, 0],
            last_snapshot[:, 1],
            s=10,
            alpha=0.2,
            c="black",
            label="Last observed",
        )
        for idx, color_value in enumerate(color_values):
            color = cmap(color_value)
            label = f"t={future_times[idx]:.2f}" if idx in label_indices else None
            ax.scatter(
                snapshots[idx, :, 0],
                snapshots[idx, :, 1],
                s=10,
                alpha=face_alpha,
                marker=marker,
                color=color,
                label=label,
            )
        ax.set_title(title)
        ax.set_xlabel("UMAP 1")
        ax.set_ylabel("UMAP 2")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="upper right")

    plot_sequence(axes[0], "Actual Holdout Drift", actual_future, "o", 0.7)
    plot_sequence(axes[1], "Predicted Drift", predicted_future, "^", 0.9)

    overlay_ax = axes[2]
    overlay_ax.scatter(
        last_snapshot[:, 0],
        last_snapshot[:, 1],
        s=10,
        alpha=0.2,
        c="black",
        label="Last observed",
    )
    for idx, color_value in enumerate(color_values):
        color = cmap(color_value)
        label = f"Actual t={future_times[idx]:.2f}" if idx in label_indices else None
        overlay_ax.scatter(
            actual_future[idx, :, 0],
            actual_future[idx, :, 1],
            s=10,
            color=color,
            alpha=0.6,
            marker="o",
            label=label,
        )
        overlay_ax.scatter(
            predicted_future[idx, :, 0],
            predicted_future[idx, :, 1],
            s=10,
            edgecolor="black",
            linewidth=0.3,
            color=color,
            alpha=0.9,
            marker="^",
            label=None,
        )
    overlay_ax.set_title("Overlay: Actual vs Predicted")
    overlay_ax.set_xlabel("UMAP 1")
    overlay_ax.set_ylabel("UMAP 2")
    overlay_ax.grid(True, alpha=0.3)

    handles, labels = overlay_ax.get_legend_handles_labels()
    seen = set()
    final_handles = []
    final_labels = []
    for handle, label in zip(handles, labels):
        if label not in seen:
            final_handles.append(handle)
            final_labels.append(label)
            seen.add(label)
    overlay_ax.legend(final_handles, final_labels, fontsize=8, loc="upper right")

    plt.tight_layout()
    path = Path("artifacts/actual_vs_predicted_drift_v3.png")
    plt.savefig(path, dpi=150)
    print(f"Saved actual vs predicted drift plot to: {path}")
    plt.close(fig)


def create_animation(
    snapshots: np.ndarray,
    predictions: np.ndarray,
    t_values: np.ndarray,
    pred_times: np.ndarray,
    holdout_snapshots: np.ndarray,
    holdout_times: np.ndarray,
) -> None:
    """Create GIF showing training frames then forecast frames with holdout overlays."""
    print("Creating animation...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    combined = np.concatenate([snapshots, predictions], axis=0)

    xlim = (combined[..., 0].min() - 1, combined[..., 0].max() + 1)
    ylim = (combined[..., 1].min() - 1, combined[..., 1].max() + 1)
    holdout_len = len(holdout_snapshots)

    def update(frame: int):
        ax1.clear()
        ax2.clear()

        if frame < len(snapshots):
            ax1.scatter(
                snapshots[frame, :, 0], snapshots[frame, :, 1], s=10, alpha=0.6, c="tab:blue"
            )
            ax1.set_title(f"Training Snapshot t={t_values[frame]:.2f}")
            ax2.text(
                0.5,
                0.5,
                "Holdout not reached yet",
                ha="center",
                va="center",
                fontsize=12,
            )
            ax2.set_axis_off()
        else:
            idx = frame - len(snapshots)
            current_pred = predictions[idx]
            ax1.scatter(
                current_pred[:, 0],
                current_pred[:, 1],
                s=10,
                alpha=0.6,
                c="tab:red",
                label="Prediction",
            )

            if idx > 0 and (idx - 1) < holdout_len:
                actual = holdout_snapshots[idx - 1]
                ax1.scatter(
                    actual[:, 0],
                    actual[:, 1],
                    s=10,
                    alpha=0.6,
                    c="tab:green",
                    label="Actual holdout",
                )
                ax1.legend(fontsize=8)

                ax2.scatter(
                    actual[:, 0],
                    actual[:, 1],
                    s=10,
                    alpha=0.6,
                    c="tab:green",
                    label="Actual",
                )
                ax2.scatter(
                    current_pred[:, 0],
                    current_pred[:, 1],
                    s=10,
                    alpha=0.6,
                    c="tab:red",
                    marker="^",
                    label="Predicted",
                )
                ax2.set_title(f"Holdout vs Pred t={holdout_times[idx - 1]:.2f}")
                ax2.grid(True, alpha=0.3)
                ax2.set_xlabel("UMAP 1")
                ax2.set_ylabel("UMAP 2")
                ax2.legend(fontsize=8)
            else:
                ax2.text(
                    0.5,
                    0.5,
                    "Beyond holdout horizon",
                    ha="center",
                    va="center",
                    fontsize=12,
                )
                ax2.set_axis_off()

            ax1.set_title(f"Prediction t={pred_times[idx]:.2f}")

        ax1.set_xlim(*xlim)
        ax1.set_ylim(*ylim)
        ax1.grid(True, alpha=0.3)
        ax1.set_xlabel("UMAP 1")
        ax1.set_ylabel("UMAP 2")

    anim = FuncAnimation(fig, update, frames=len(combined), interval=80, repeat=True)
    path = Path("artifacts/neural_ode_animation_v3.gif")
    anim.save(path, writer="pillow", fps=12)
    print(f"Saved animation to: {path}")
    plt.close(fig)


def chamfer_distance(actual: np.ndarray, predicted: np.ndarray) -> float:
    """Chamfer distance between two 2D point clouds."""
    a = torch.from_numpy(actual).float()
    b = torch.from_numpy(predicted).float()
    dist_matrix = torch.cdist(a, b, p=2)
    d1 = torch.min(dist_matrix, dim=1).values
    d2 = torch.min(dist_matrix, dim=0).values
    return (d1.mean() + d2.mean()).item()


def centroid_covariance_errors(
    actual: np.ndarray, predicted: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute centroid drift and covariance deviation per timestep."""
    centroid_error = np.linalg.norm(actual.mean(axis=1) - predicted.mean(axis=1), axis=1)
    cov_diff = []
    for i in range(actual.shape[0]):
        cov_a = np.cov(actual[i].T)
        cov_b = np.cov(predicted[i].T)
        cov_diff.append(np.linalg.norm(cov_a - cov_b))
    return centroid_error, np.array(cov_diff)
