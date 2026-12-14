"""Describe review profiles independently of the supervised text models."""

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler

from .data import FEEDBACK, RATING, RECOMMENDED, SEED


def review_features(frame: pd.DataFrame) -> np.ndarray:
    """
    Standardize age, stars and log-transformed feedback for Euclidean distances.

    Args:
        frame: Validated reviews including rows without text.

    Returns:
        A dense matrix containing only three numeric descriptors.
    """
    # Compress the long upper tail of vote counts without discarding popular reviews.
    features = frame[['Age', RATING, FEEDBACK]].copy()
    features[FEEDBACK] = np.log1p(features[FEEDBACK])
    return StandardScaler().fit_transform(features)


def segment(frame: pd.DataFrame) -> tuple[dict, np.ndarray, np.ndarray]:
    """
    Compare cluster separation and initialization stability on all reviews.

    Args:
        frame: Review records in source order.

    Returns:
        Cluster diagnostics, two principal coordinates per row and selected labels.
    """
    # Score the same sampled rows at every k and compare three independent initializations.
    features = review_features(frame)
    scores = []
    partitions = {}
    for k in range(2, 7):
        runs = [
            KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(features)
            for seed in (SEED, SEED + 1, SEED + 2)
        ]
        partitions[k] = runs[0]
        stability = [adjusted_rand_score(a, b) for a, b in combinations(runs, 2)]
        separation = silhouette_score(features, runs[0], sample_size=min(len(frame), 2000), random_state=SEED)
        scores.append({'k': k, 'silhouette': float(separation), 'stability': float(np.mean(stability))})

    # Choose by separation, using stability as a tie breaker.
    best = max(scores, key=lambda row: (row['silhouette'], row['stability']))
    labels = partitions[int(best['k'])]
    profiles = frame.assign(cluster=labels).groupby('cluster').agg(
        reviews=(RATING, 'size'), mean_age=('Age', 'mean'), mean_stars=(RATING, 'mean'),
        mean_feedback=(FEEDBACK, 'mean'), recommended_share=(RECOMMENDED, 'mean'),
    )

    # Project for visualization only after clustering in the full feature space.
    projection = PCA(n_components=2)
    coordinates = projection.fit_transform(features)
    summary = {
        'selected': best['k'], 'scores': scores, 'profiles': profiles.reset_index().to_dict('records'),
        'explained_variance': projection.explained_variance_ratio_.tolist(),
    }
    return summary, coordinates, labels
