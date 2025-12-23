from __future__ import annotations

import math
from typing import Dict, List, Tuple

import numpy as np
from datasets import load_dataset
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from tqdm.auto import tqdm
from umap import UMAP

HF_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


def fetch_ag_news_texts(
    points_per_label: int,
    timesteps: int,
    extra_buffer: int = 40,
    seed: int = 21,
) -> Dict[int, List[str]]:
    """
    Load AG News texts and return enough samples per label to cover
    the training + holdout window.
    """
    dataset = load_dataset("ag_news", split="train")
    dataset = dataset.shuffle(seed=seed)

    label_to_texts: Dict[int, List[str]] = {0: [], 1: [], 2: [], 3: []}
    needed_per_label = points_per_label + timesteps + extra_buffer

    for record in dataset:
        label = int(record["label"])
        if len(label_to_texts[label]) < needed_per_label:
            label_to_texts[label].append(record["text"])
        if all(len(texts) >= needed_per_label for texts in label_to_texts.values()):
            break

    if not all(len(texts) >= needed_per_label for texts in label_to_texts.values()):
        raise RuntimeError(
            "Not enough AG News samples were collected. "
            "Try reducing `points_per_label` or `timesteps`."
        )

    return label_to_texts


def encode_texts(model: SentenceTransformer, texts: List[str], batch_size: int = 64) -> np.ndarray:
    """Embed a list of texts with the provided SentenceTransformer."""
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=False,
    )
    return embeddings.astype(np.float32)


def build_textual_snapshots(
    n_timesteps: int = 220,
    points_per_label: int = 200,
    latent_dim: int = 12,
    smooth_factor: float = 0.08,
    seed: int = 21,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, PCA]:
    """
    Build latent trajectories for each news label.

    Returns:
        snapshots: (T, N, latent_dim) latent coordinates over time
        t_values: (T,) time stamps
        cluster_labels: (N,) label per point
        pca: fitted PCA model used for compression
    """
    label_texts = fetch_ag_news_texts(points_per_label, n_timesteps, seed=seed)
    embed_model = SentenceTransformer(HF_MODEL_NAME)

    base_embeddings = []
    trend_embeddings: Dict[int, np.ndarray] = {}

    for label in range(4):
        base_texts = label_texts[label][:points_per_label]
        trend_texts = label_texts[label][points_per_label : points_per_label + n_timesteps + 20]

        base_emb = encode_texts(embed_model, base_texts)
        trend_emb = encode_texts(embed_model, trend_texts)

        base_embeddings.append(base_emb)
        trend_embeddings[label] = trend_emb

    all_for_pca = np.vstack(base_embeddings + list(trend_embeddings.values()))
    pca = PCA(n_components=latent_dim, random_state=seed)
    pca.fit(all_for_pca)

    base_latent = np.vstack([pca.transform(arr) for arr in base_embeddings])
    trend_latent = {label: pca.transform(arr) for label, arr in trend_embeddings.items()}

    total_points = base_latent.shape[0]
    cluster_labels = np.repeat(np.arange(4), points_per_label)
    rng = np.random.default_rng(seed)
    noise_basis = rng.normal(scale=0.5, size=(total_points, latent_dim))

    snapshots = [base_latent.copy()]
    states = base_latent.copy()
    label_indices = {label: np.where(cluster_labels == label)[0] for label in range(4)}

    for t in range(1, n_timesteps):
        for label in range(4):
            target = trend_latent[label][t % trend_latent[label].shape[0]]
            idx = label_indices[label]
            states[idx] = (
                (1 - smooth_factor) * states[idx]
                + smooth_factor * target
                + 0.03 * math.sin(0.03 * t) * noise_basis[idx]
            )

        angle = 0.12 * math.sin(0.02 * t)
        c, s = math.cos(angle), math.sin(angle)
        rotation = np.array([[c, -s], [s, c]])
        states[:, :2] = states[:, :2] @ rotation

        snapshots.append(states.copy())

    t_values = np.linspace(0, n_timesteps * 0.2, n_timesteps)
    return np.stack(snapshots), t_values, cluster_labels, pca


def create_umap_embeddings(
    high_dim_snapshots: np.ndarray,
    n_neighbors: int = 40,
    min_dist: float = 0.08,
    random_state: int = 21,
) -> Tuple[np.ndarray, UMAP]:
    """Fit UMAP on the first snapshot and transform all subsequent snapshots."""
    umap_model = UMAP(
        n_components=2,
        n_neighbors=n_neighbors,
        min_dist=min_dist,
        metric="euclidean",
        random_state=random_state,
    )

    embeddings = []
    first_embedding = umap_model.fit_transform(high_dim_snapshots[0])
    embeddings.append(first_embedding)

    for snapshot in tqdm(
        high_dim_snapshots[1:], desc="UMAP transforming snapshots", leave=False
    ):
        embeddings.append(umap_model.transform(snapshot))

    return np.stack(embeddings, axis=0), umap_model
