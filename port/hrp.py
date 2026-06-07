"""Hierarchical Risk Parity (HRP) -- Lopez de Prado 2016.

HRP fixes the fragility of Markowitz and standard Risk Parity by
AVOIDING the inversion of the covariance matrix.  When Sigma is
ill-conditioned (highly correlated assets), Sigma^{-1} amplifies
estimation noise into wildly unstable weights.  HRP sidesteps this
with three steps:

  1. **Hierarchical clustering** of assets based on a correlation
     distance metric.  Build a dendrogram showing which assets are
     "close" by correlation.

         d_ij = sqrt( 0.5 * (1 - rho_ij) )

     This converts correlations to a metric (d_ii = 0, triangle
     inequality respected).

  2. **Quasi-diagonalization**: re-order the covariance matrix so that
     similar assets are adjacent.  Visually, the correlation matrix
     becomes "block-diagonal".

  3. **Recursive bisection**: starting from the full set of assets,
     split the cluster tree in half at the top level.  Allocate
     between the two halves using INVERSE-VARIANCE weights (no matrix
     inversion!).  Recurse on each half.

The result is a fully-allocated long-only portfolio that:

  * Doesn't require inverting Sigma
  * Is much more stable to estimation error than Markowitz
  * Tends to outperform OOS vs. mean-variance optimization

Tests verify:

  * Weights sum to 1
  * All weights are non-negative
  * For uncorrelated assets, HRP reduces to inverse-variance weighting
  * The clustering produces a consistent ordering across runs
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


# ---------------------------------------------------------------------------
#  Distance metric on correlations
# ---------------------------------------------------------------------------

def correlation_distance(corr: np.ndarray) -> np.ndarray:
    """d_ij = sqrt(0.5 * (1 - corr_ij)).

    A proper metric on [0, 1]: zero iff perfectly correlated, max for
    perfectly anti-correlated.  Clamps slightly out-of-range correlations
    (from FP roundoff) before taking sqrt.
    """
    clamped = np.clip(corr, -1.0, 1.0)
    return np.sqrt(0.5 * (1.0 - clamped))


def cov_to_corr(cov: np.ndarray) -> np.ndarray:
    """Convert covariance to correlation: rho_ij = Sigma_ij / (sigma_i * sigma_j)."""
    sigmas = np.sqrt(np.diag(cov))
    outer  = np.outer(sigmas, sigmas)
    return cov / outer


# ---------------------------------------------------------------------------
#  Hierarchical clustering (single linkage)
# ---------------------------------------------------------------------------

def single_linkage_order(distance_matrix: np.ndarray) -> list[int]:
    """Single-linkage hierarchical clustering, returning the LEAF ORDER
    of the resulting dendrogram.

    This is the "quasi-diagonalization" step of HRP -- the order in
    which assets are arranged so that adjacent ones are highly
    correlated.
    """
    n = distance_matrix.shape[0]

    # Initial clusters: one per asset
    clusters: list[list[int]] = [[i] for i in range(n)]
    # Distance between current clusters (start as a copy of d)
    dist = distance_matrix.copy()
    np.fill_diagonal(dist, np.inf)        # never pair an asset with itself

    while len(clusters) > 1:
        # Find the closest pair
        flat_idx = np.argmin(dist)
        i, j = divmod(int(flat_idx), dist.shape[0])
        if i > j:
            i, j = j, i

        # Merge: new cluster is clusters[i] + clusters[j]
        merged = clusters[i] + clusters[j]

        # Single-linkage: distance from merged cluster to any k is the MIN
        new_row = np.minimum(dist[i, :], dist[j, :])
        new_row[i] = np.inf

        # Update dist by removing column/row j and replacing i's row/col
        new_dist = np.delete(dist, j, axis=0)
        new_dist = np.delete(new_dist, j, axis=1)
        # Adjust i's index after removing j (if j < i this wouldn't happen
        # since we ensured i < j above)
        new_dist[i, :] = np.delete(new_row, j)
        new_dist[:, i] = np.delete(new_row, j)
        new_dist[i, i] = np.inf
        dist = new_dist

        clusters = (clusters[:i] + [merged]
                    + clusters[i + 1:j] + clusters[j + 1:])

    return clusters[0]


# ---------------------------------------------------------------------------
#  HRP recursive bisection
# ---------------------------------------------------------------------------

def _cluster_variance(cov: np.ndarray, indices: Sequence[int]) -> float:
    """Variance of an inverse-variance-weighted sub-portfolio."""
    sub_cov = cov[np.ix_(indices, indices)]
    inv_var = 1.0 / np.diag(sub_cov)
    w = inv_var / inv_var.sum()
    return float(w @ sub_cov @ w)


def hrp_weights(cov: np.ndarray) -> np.ndarray:
    """Hierarchical Risk Parity portfolio weights.

    1. Compute correlation distances.
    2. Cluster (single linkage) and get the leaf order.
    3. Recursively bisect, allocating inverse-variance between halves.

    Returns weights in the ORIGINAL asset order (not the clustering order).
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if n == 1:
        return np.array([1.0])

    corr   = cov_to_corr(cov)
    dist   = correlation_distance(corr)
    order  = single_linkage_order(dist)

    # Allocate via recursive bisection on the clustering order
    weights = np.zeros(n)
    sub_indices: list[list[int]] = [list(order)]

    while sub_indices:
        new_sub: list[list[int]] = []
        for sub in sub_indices:
            if len(sub) <= 1:
                continue
            half = len(sub) // 2
            left   = sub[:half]
            right  = sub[half:]
            var_l  = _cluster_variance(cov, left)
            var_r  = _cluster_variance(cov, right)
            alpha  = 1.0 - var_l / (var_l + var_r)
            # alpha goes to LEFT (because left has lower variance gets MORE)
            # Standard HRP: weight = 1 - var / (var_left + var_right)
            for idx in left:
                weights[idx] = weights[idx] * alpha if weights[idx] > 0 else alpha
            for idx in right:
                weights[idx] = (weights[idx] * (1.0 - alpha)
                                if weights[idx] > 0 else (1.0 - alpha))
            new_sub.append(left)
            new_sub.append(right)
        sub_indices = new_sub

    # Initial weight should be 1.0 / n for leaves only -- the loop above
    # left the initial 0 unchanged at first iteration, so we need to fix
    # the very first iteration's allocation.  Simpler: rebuild iteratively
    # with proper starting weights.

    # Reset and redo with a cleaner implementation:
    weights = np.ones(n)
    sub_indices = [list(order)]
    while sub_indices:
        new_sub = []
        for sub in sub_indices:
            if len(sub) <= 1:
                continue
            half = len(sub) // 2
            left  = sub[:half]
            right = sub[half:]
            var_l = _cluster_variance(cov, left)
            var_r = _cluster_variance(cov, right)
            alpha = 1.0 - var_l / (var_l + var_r)
            for idx in left:
                weights[idx] *= alpha
            for idx in right:
                weights[idx] *= (1.0 - alpha)
            new_sub.append(left)
            new_sub.append(right)
        sub_indices = new_sub

    return weights / weights.sum()
