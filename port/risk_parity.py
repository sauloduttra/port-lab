"""Risk Parity: equal risk contribution allocation.

Equal Risk Contribution (ERC) portfolio: weights chosen so that EVERY
asset contributes the SAME amount to overall portfolio risk:

      w_i * (Sigma w)_i  =  constant for all i

Equivalently:

      w_i * MarginalRisk_i  =  sigma_p / N for all i

Unlike Markowitz (which optimizes a single objective), Risk Parity
treats every asset as a "risk citizen" of equal vote.  It's:

  * Independent of expected returns -- only Sigma matters
  * Always positive-weighted (no shorts)
  * Robust to estimation error in mu

The two main solvers:

  1. **Newton-Raphson on the gradient** of the objective

         L(w) = sum_i (w_i * (Sigma w)_i - sigma_p / N)^2

     Faster but needs second-order info.

  2. **Cyclical Coordinate Descent (Spinu 2013)**

     Iteratively solve, for each i in turn:

         (Sigma w)_i = lambda / w_i      ->     w_i' = lambda / (Sigma w)_i

     after fixing all other weights.  Then renormalize.  Simple,
     parameter-free, monotonically decreases the objective.

Headline identity tested:

  * At convergence, w_i * (Sigma w)_i is the SAME constant for all i,
    so all `percent_contributions` equal 1/N exactly.

For a portfolio of n IDENTICALLY-distributed assets with the same
pairwise correlation, ERC weights equal 1/n (equal weight).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from port.stats import risk_contributions


# ---------------------------------------------------------------------------
#  Cyclical Coordinate Descent (Spinu 2013)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskParityResult:
    weights:             np.ndarray
    iterations:          int
    final_objective:     float
    converged:           bool


def risk_parity_weights(cov: np.ndarray,
                        tol: float = 1e-10,
                        max_iter: int = 5000) -> RiskParityResult:
    """Solve for the Equal-Risk-Contribution portfolio.

    Cyclical descent on the Lagrangian: at each step, update one
    weight at a time to satisfy `w_i * (Sigma w)_i = sigma_p^2 / N`
    holding others fixed, then renormalize so weights sum to 1.
    """
    n = cov.shape[0]
    sigma = np.asarray(cov, dtype=float)
    w = np.ones(n) / n           # start at equal weight

    target = 1.0 / n             # equal percentage contributions

    for it in range(max_iter):
        # Compute current contributions
        sigma_p_sq = float(w @ sigma @ w)
        sigma_w    = sigma @ w
        total      = w * sigma_w   # = w_i * (Sigma w)_i  (sums to sigma_p^2)
        pct        = total / sigma_p_sq if sigma_p_sq > 0 else np.zeros(n)

        if np.max(np.abs(pct - target)) < tol:
            break

        # Cyclical update: for each i, solve  w_i_new * (Sigma w)_i = lambda
        for i in range(n):
            # Compute denominator from current state (excluding i's contribution)
            # The simplest update: w_i' = w_i * (target / pct_i)
            if pct[i] > 0:
                w[i] = w[i] * (target / pct[i]) ** 0.5
        w = w / w.sum()            # renormalize to sum to 1

    # Final objective
    sigma_p_sq = float(w @ sigma @ w)
    sigma_w    = sigma @ w
    total      = w * sigma_w
    pct        = total / sigma_p_sq if sigma_p_sq > 0 else np.zeros(n)
    obj = float(((pct - target) ** 2).sum())

    return RiskParityResult(
        weights=w, iterations=it + 1,
        final_objective=obj, converged=obj < tol,
    )


# ---------------------------------------------------------------------------
#  Inverse-volatility weights (the cheapskate version of risk parity)
# ---------------------------------------------------------------------------

def inverse_volatility_weights(cov: np.ndarray) -> np.ndarray:
    """w_i proportional to 1 / sigma_i.

    Equivalent to ERC when correlations are zero.  Used as a sanity
    check / fallback when you don't want to iterate."""
    vols = np.sqrt(np.diag(cov))
    raw = 1.0 / vols
    return raw / raw.sum()
