# Predicting UMAP Drift with Neural ODEs

This document explains **why** the project exists, the **theory** behind it, how UMAP fits into the loop, and where the work might go next. Treat everything here as exploratory–results depend on the chosen embeddings, preprocessing, and ODE training hyperparameters.

## Motivation

High-dimensional embeddings (text, audio, sensor data) are often visualized with UMAP to show clusters and semantic drift. We rarely get a forward-looking view: *where will the manifold move next?* This repo experiments with using Neural Ordinary Differential Equations to learn manifold dynamics directly, then projecting forecasts into UMAP for interpretation. The goals:

- Track how semantic clusters drift (e.g., topic clusters in news or company blogs).
- Produce interpretable visuals/metrics for future layout changes without recomputing UMAP from scratch.
- Explore the feasibility/limitations of predictive manifold modeling using real embeddings (AG News in v3).

## Theory in Short

1. **Latent Trajectories.** We embed real texts with a sentence transformer and compress them via PCA. Each document becomes a point in a latent space (12D in v3). We keep point identities consistent across time by evolving their coordinates smoothly, so trajectories are well-defined.
2. **Neural ODE.** A neural network `f(x, t)` learns the velocity field `dx/dt`. Training integrates `f` over randomly sampled time windows (RK4 solver) and minimizes multi-step reconstruction error plus a kNN geometry-preservation regularizer. The model captures a continuous-time flow rather than discrete jumps.
3. **Forecasting.** Starting from the last observed latent snapshot, we integrate `f` forward to get predicted latent positions at future timestamps.
4. **UMAP’s Role.** We fit a 2D UMAP transformer on the training snapshots once. For visualization, we map both the true latent snapshots and the predictions through this fixed transformer. UMAP is therefore a “camera” onto the latent space; it does **not** drive the dynamics.
5. **Validation.** We reserve a holdout window (default 40 timesteps) and compare predicted vs actual UMAP layouts with RMSE, Chamfer distance, centroid drift, and covariance deviation, plus the original latent-space errors. Low values indicate the forecasted manifold matches the real one.

## Why UMAP?

- **Consistent framing.** Fitting once and using `.transform()` preserves the coordinate basis, so predicted pathways line up with historical visuals.
- **Interpretability.** Stakeholders expect a 2D picture; UMAP provides a familiar manifold layout even though learning happens in higher dimensions.
- **Noise filtering.** UMAP’s locality structure helps highlight macro-drift while suppressing small latent perturbations.

UMAP also introduces limitations: distortion can exaggerate differences, and it is insensitive to true latent motion that happens orthogonal to the 2D plane. We treat UMAP primarily as an interpretive tool, not a training target.

## Future Directions

1. **Distributional Training.** Current loss assumes consistent point identities. Real datasets with churn require set-based losses (Chamfer/Sinkhorn) or even stochastic differential equations to represent multiple plausible futures.
2. **Adaptive Solvers / SDEs.** RK4 reduces drift, but long-range forecasts may benefit from adaptive solvers (Dormand–Prince) or stochastic ODEs to capture multi-modal behavior.
3. **Alternate Embeddings/Data.** Swap AG News for domain-specific corpora (blogs, social media, research abstracts). Provide cached embeddings for reproducibility.
4. **Topology Metrics.** Persistence diagrams/images would quantify whether holes/loops survive the forecast, complementing Chamfer and covariance metrics.
5. **Streaming/Online Mode.** Incrementally retrain or fine-tune the ODE as new data arrives, perhaps combining predictive drift with streaming UMAP updates.
6. **Interactive Tooling.** Wrap the pipeline into a notebook or small app that lets analysts select clusters, inspect drift, and overlay new points.

## Experimental Disclaimer

- This is not a production-ready forecasting engine. It is a research probe to understand whether Neural ODEs can predict UMAP drift using real embeddings.
- Results depend heavily on data preprocessing, latent dimensionality, solver choice, and hyperparameters.
- Forecasts should be interpreted qualitatively (direction/magnitude of drift), not as precise coordinates.

With those caveats in mind, the repo shows a concrete, validated example of manifold forecasting. Use it as a template, dataset, or playground to explore your own embeddings. Pull requests and exploratory branches are welcome.
