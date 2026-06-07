"""Markowitz mean-variance portfolio optimization (1952).

The mean-variance problem in its purest form:

    minimize    w^T Sigma w
    subject to  w^T mu = mu_target
                w^T 1   = 1

Closed-form solution (no other constraints): solve a 2x2 system in
two Lagrange multipliers.  The full efficient frontier is then a
parabola in (mu_p, sigma_p^2) space.

Three canonical portfolios you can always extract in closed form:

  * **Global Minimum-Variance Portfolio (GMV)**

        w_GMV  =  Sigma^{-1} 1  /  (1^T Sigma^{-1} 1)

      Minimum-risk fully-invested portfolio; independent of mu.

  * **Maximum-Sharpe (Tangency) Portfolio**

        w_TAN  proportional to  Sigma^{-1} (mu - r_f * 1)
              (then renormalize so weights sum to 1)

      Tangency point of the capital market line.

  * **Mean-variance portfolio targeting a return mu_target**

        w  =  GMV  +  k * (Sigma^{-1} (mu - mu_GMV * 1))
              where k is chosen so w^T mu = mu_target.

For constrained problems (long-only, position limits, sector caps),
fall back to `scipy.optimize.minimize` with SLSQP.

Tests verify:

  * GMV minimises variance over all fully-invested portfolios
  * GMV is unique when Sigma is positive-definite
  * Tangency portfolio maximises (mu - r_f)/sigma
  * Two-asset frontier matches the closed-form parabola
  * Equal-weight portfolio is GMV iff Sigma * 1 is proportional to 1
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from port.stats import portfolio_return, portfolio_variance, portfolio_volatility


# ---------------------------------------------------------------------------
#  Closed-form portfolios
# ---------------------------------------------------------------------------

def gmv_portfolio(cov: np.ndarray) -> np.ndarray:
    """Global Minimum-Variance portfolio (unconstrained, fully invested):

        w_GMV = Sigma^{-1} 1 / (1^T Sigma^{-1} 1)
    """
    n = cov.shape[0]
    ones = np.ones(n)
    inv = np.linalg.solve(cov, ones)
    return inv / inv.sum()


def tangency_portfolio(expected_returns: np.ndarray, cov: np.ndarray,
                       risk_free: float = 0.0) -> np.ndarray:
    """Maximum-Sharpe portfolio:

        w proportional to  Sigma^{-1} (mu - r_f * 1)

    Returns the normalised vector summing to 1.
    """
    mu = np.asarray(expected_returns) - risk_free
    inv_mu = np.linalg.solve(cov, mu)
    return inv_mu / inv_mu.sum()


def mean_variance_portfolio(target_return: float,
                            expected_returns: np.ndarray,
                            cov: np.ndarray) -> np.ndarray:
    """Minimum-variance portfolio with both constraints:

        minimise  w^T Sigma w
        s.t.      w^T mu = target_return
                  w^T 1  = 1

    Closed-form via Lagrange multipliers.  See Markowitz 1952.
    """
    n = cov.shape[0]
    mu = np.asarray(expected_returns, dtype=float)
    ones = np.ones(n)
    inv_mu   = np.linalg.solve(cov, mu)
    inv_ones = np.linalg.solve(cov, ones)
    A = mu   @ inv_ones
    B = mu   @ inv_mu
    C = ones @ inv_ones
    D = B * C - A * A
    lam = (C * target_return - A) / D
    gam = (B - A * target_return) / D
    return lam * inv_mu + gam * inv_ones


# ---------------------------------------------------------------------------
#  Efficient frontier
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrontierPoint:
    target_return:  float
    weights:        np.ndarray
    volatility:     float


def efficient_frontier(expected_returns: np.ndarray, cov: np.ndarray,
                       n_points: int = 50) -> list[FrontierPoint]:
    """Trace the full efficient frontier from min-vol to max expected.

    Returns `n_points` portfolios spanning the achievable mean range.
    """
    mu = np.asarray(expected_returns, dtype=float)
    mu_min, mu_max = float(mu.min()), float(mu.max())
    targets = np.linspace(mu_min, mu_max, n_points)
    out = []
    for t in targets:
        w = mean_variance_portfolio(t, mu, cov)
        out.append(FrontierPoint(
            target_return=t,
            weights=w,
            volatility=portfolio_volatility(w, cov),
        ))
    return out


# ---------------------------------------------------------------------------
#  Constrained (long-only) Markowitz via scipy SLSQP
# ---------------------------------------------------------------------------

def long_only_min_variance(cov: np.ndarray,
                           expected_returns: Optional[np.ndarray] = None,
                           target_return: Optional[float] = None) -> np.ndarray:
    """Minimum-variance with long-only constraint (w >= 0).

    If `target_return` is given, also enforces `w^T mu = target_return`.
    Solved via SLSQP from scipy.optimize.
    """
    from scipy.optimize import minimize
    n = cov.shape[0]
    w0 = np.ones(n) / n
    cov_arr = np.asarray(cov)

    def objective(w: np.ndarray) -> float:
        return float(w @ cov_arr @ w)

    constraints = [{"type": "eq", "fun": lambda w: w.sum() - 1.0}]
    if target_return is not None and expected_returns is not None:
        mu = np.asarray(expected_returns, dtype=float)
        constraints.append(
            {"type": "eq", "fun": lambda w: w @ mu - target_return}
        )

    bounds = [(0.0, 1.0)] * n
    result = minimize(objective, w0, method="SLSQP",
                      bounds=bounds, constraints=constraints,
                      options={"ftol": 1e-12, "maxiter": 500})
    if not result.success:
        raise RuntimeError(f"SLSQP failed: {result.message}")
    return result.x
