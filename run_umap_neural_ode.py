from __future__ import annotations

import numpy as np

from src.data_pipeline import build_textual_snapshots, create_umap_embeddings
from src.modeling import SnapshotNormalizer, predict_future, train_neural_ode
from src.visualization import (
    centroid_covariance_errors,
    chamfer_distance,
    create_animation,
    plot_actual_vs_predicted,
    visualize_results,
)


def main() -> None:
    """End-to-end execution of the v3 pipeline (data, training, viz, metrics)."""
    print("=" * 70)
    print("Neural ODE with Real HF Embeddings (v3)")
    print("=" * 70)

    HOLDOUT_STEPS = 40
    TRAIN_EPOCHS = 300
    EXTRA_FORECAST_STEPS = 80

    snapshots_latent, t_values, cluster_labels, _ = build_textual_snapshots(
        n_timesteps=280,
        points_per_label=200,
        latent_dim=12,
        smooth_factor=0.08,
    )
    print(f"Latent snapshot tensor: {snapshots_latent.shape}")

    if HOLDOUT_STEPS >= len(snapshots_latent):
        raise ValueError(
            f"Holdout timesteps ({HOLDOUT_STEPS}) must be less than total snapshots "
            f"({len(snapshots_latent)}). Reduce HOLDOUT_STEPS or increase n_timesteps."
        )
    if HOLDOUT_STEPS < 10:
        raise ValueError("Holdout timesteps is too small for meaningful validation.")

    train_highdim = snapshots_latent[:-HOLDOUT_STEPS]
    holdout_highdim = snapshots_latent[-HOLDOUT_STEPS:]
    train_times = t_values[:-HOLDOUT_STEPS]
    holdout_times = t_values[-HOLDOUT_STEPS:]
    print(f"Training snapshots (latent): {train_highdim.shape}, Holdout snapshots: {holdout_highdim.shape}")

    train_umap, umap_model = create_umap_embeddings(train_highdim)
    holdout_umap = np.stack([umap_model.transform(snap) for snap in holdout_highdim], axis=0)
    print(f"UMAP train shape: {train_umap.shape}, holdout shape: {holdout_umap.shape}")

    normalizer = SnapshotNormalizer(train_highdim)
    train_snapshots_norm = normalizer.normalize(train_highdim)

    model, losses = train_neural_ode(
        train_snapshots_norm,
        train_times,
        epochs=TRAIN_EPOCHS,
        lr=1e-3,
        seq_length=18,
        batch_size=36,
        geometry_weight=0.3,
        geometry_sample=300,
        geometry_k=6,
        solver="rk4",
    )
    model.loss_history = losses

    dt = train_times[1] - train_times[0]
    prediction_horizon = HOLDOUT_STEPS + EXTRA_FORECAST_STEPS
    pred_time_values = train_times[-1] + dt * np.arange(prediction_horizon)
    predictions_norm, pred_times = predict_future(
        model,
        train_snapshots_norm[-1],
        pred_time_values,
    )
    predictions_highdim = normalizer.denormalize(predictions_norm)
    predictions_umap = np.stack(
        [umap_model.transform(snapshot) for snapshot in predictions_highdim],
        axis=0,
    )
    print(f"Predicted {len(predictions_umap)} future steps (Δt={dt:.3f})")

    predicted_holdout_umap = predictions_umap[1 : HOLDOUT_STEPS + 1]

    visualize_results(
        train_umap,
        train_snapshots_norm,
        train_times,
        model,
        predictions_umap,
        pred_times,
        cluster_labels,
        normalizer,
        umap_model,
        holdout_umap,
        holdout_times,
        predicted_holdout_umap,
    )
    create_animation(
        train_umap,
        predictions_umap,
        train_times,
        pred_times,
        holdout_umap,
        holdout_times,
    )

    plot_actual_vs_predicted(
        train_umap[-1],
        holdout_umap,
        predicted_holdout_umap,
        holdout_times,
    )

    print("=" * 70)
    holdout_errors_umap = np.sqrt(np.sum((predicted_holdout_umap - holdout_umap) ** 2, axis=2))
    print(
        f"Holdout UMAP space error (mean ± std): "
        f"{holdout_errors_umap.mean():.4f} ± {holdout_errors_umap.std():.4f}"
    )
    print(f"Holdout UMAP space error (median): {np.median(holdout_errors_umap):.4f}")
    print(f"Holdout UMAP space error (max): {holdout_errors_umap.max():.4f}")

    chamfers = np.array(
        [chamfer_distance(holdout_umap[i], predicted_holdout_umap[i]) for i in range(len(holdout_umap))]
    )
    print(
        f"Chamfer distance (UMAP) mean ± std: {chamfers.mean():.4f} ± {chamfers.std():.4f} "
        f"(median {np.median(chamfers):.4f})"
    )
    centroid_err, cov_err = centroid_covariance_errors(holdout_umap, predicted_holdout_umap)
    print(
        f"Centroid drift error mean ± std: {centroid_err.mean():.4f} ± {centroid_err.std():.4f} "
        f"(median {np.median(centroid_err):.4f})"
    )
    print(
        f"Covariance deviation mean ± std: {cov_err.mean():.4f} ± {cov_err.std():.4f} "
        f"(median {np.median(cov_err):.4f})"
    )

    predicted_holdout_highdim = predictions_highdim[1 : HOLDOUT_STEPS + 1]
    holdout_errors_highdim = np.sqrt(np.sum((predicted_holdout_highdim - holdout_highdim) ** 2, axis=2))
    print(f"\nHoldout latent-space error (mean): {holdout_errors_highdim.mean():.4f}")
    print(f"Holdout latent-space error (median): {np.median(holdout_errors_highdim):.4f}")
    print(f"\nFinal training loss: {losses[-1]:.6f}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
