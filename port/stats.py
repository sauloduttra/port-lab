"""Portfolio statistics: return, variance, Sharpe, risk contributions.

For a vector of weights `w` (length N, summing to 1 for a fully-invested
portfolio), expected returns `mu` (length N), and covariance matrix
`sigma` (N x N), the canonical statistics are:

      Portfolio return    : mu_p     = w^T mu
      Portfolio variance  : sigma_p² = w^T Sigma w
      Portfolio vol       : sigma_p  = sqrt(w^T Sigma w)
      Sharpe ratio        : SR       = (mu_p - r_f) / sigma_p

Risk Contributions (used heavily by Risk Parity):

      Marginal RC_i  =  (Sigma w)_i / sigma_p
      Total    RC_i  =  w_i * Marginal_RC_i  =  w_i (Sigma w)_i / sigma_p
      Pct      RC_i  =  Total RC_i / sigma_p =  w_i (Sigma w)_i / (w^T Sigma w)

The identity that makes risk contributions sensible:

      sum_i Total RC_i  =  sigma_p
      sum_i Pct RC_i    =  1

Both follow from Euler's homogeneous function theorem applied to the
variance function (homogeneous of degree 2 in w).  Tests verify these.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
#  Return / variance / Sharpe
# ---------------------------------------------------------------------------

def portfolio_return(weights: np.ndarray, expected_returns: np.ndarray) -> float:
    """mu_p = w^T mu."""
    return float(np.asarray(weights) @ np.asarray(expected_returns))


def portfolio_variance(weights: np.ndarray, cov: np.ndarray) -> float:
    """sigma_p^2 = w^T Sigma w."""
    w = np.asarray(weights)
    return float(w @ cov @ w)


def portfolio_volatility(weights: np.ndarray, cov: np.ndarray) -> float:
    """sigma_p = sqrt(w^T Sigma w)."""
    return float(np.sqrt(portfolio_variance(weights, cov)))


def sharpe_ratio(weights: np.ndarray, expected_returns: np.ndarray,
                 cov: np.ndarray, risk_free: float = 0.0) -> float:
    """SR = (mu_p - r_f) / sigma_p.

    Undefined for zero-variance portfolio; raises in that case."""
    sigma = portfolio_volatility(weights, cov)
    if sigma == 0.0:
        raise ValueError("portfolio variance is zero; Sharpe is undefined")
    return (portfolio_return(weights, expected_returns) - risk_free) / sigma


# ---------------------------------------------------------------------------
#  Risk Contributions (the engine of Risk Parity)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class RiskContributions:
    """Three views of how each asset contributes to portfolio risk."""
    marginal:    np.ndarray   # d sigma_p / d w_i  =  (Sigma w)_i / sigma_p
    total:       np.ndarray   # w_i * marginal_i   (sums to sigma_p)
    percent:     np.ndarray   # total_i / sigma_p   (sums to 1)


def risk_contributions(weights: np.ndarray, cov: np.ndarray) -> RiskContributions:
    """Decompose portfolio risk into per-asset contributions.

    Euler's theorem on the variance:
        sum_i  w_i * (Sigma w)_i / sigma_p  =  sigma_p
    so the total contributions sum to sigma_p exactly -- verified in
    the test suite to floating-point precision."""
    w = np.asarray(weights, dtype=float)
    sigma_p = portfolio_volatility(w, cov)
    if sigma_p == 0.0:
        raise ValueError("zero-variance portfolio; contributions undefined")
    sigma_w = cov @ w
    marginal = sigma_w / sigma_p
    total    = w * marginal
    percent  = total / sigma_p
    return RiskContributions(marginal=marginal, total=total, percent=percent)


# ---------------------------------------------------------------------------
#  Diversification ratio (Choueifaty-Coignard 2008)
# ---------------------------------------------------------------------------

def diversification_ratio(weights: np.ndarray, cov: np.ndarray) -> float:
    """DR = sum_i (w_i * sigma_i) / sigma_p.

    Ratio of weighted-average asset volatility to portfolio volatility.
    >= 1 always; equality iff all assets are perfectly correlated."""
    w = np.asarray(weights, dtype=float)
    asset_vols = np.sqrt(np.diag(cov))
    sigma_p = portfolio_volatility(w, cov)
    if sigma_p == 0.0:
        raise ValueError("zero-variance portfolio")
    return float((w * asset_vols).sum() / sigma_p)
