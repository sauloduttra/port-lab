"""Black-Litterman (1992): Bayesian update of expected returns.

Markowitz fed with raw historical means produces extreme, unstable
weights (one good month and the optimizer dumps everything into one
asset).  Black-Litterman fixes this by:

  1. Starting from an IMPLIED equilibrium expected-return vector pi,
     reverse-engineered from market-cap weights:

           pi  =  lambda * Sigma * w_market

     where lambda is the risk-aversion coefficient (typically 2.5-3.0).
     This says "trust the market by default".

  2. Letting the manager express VIEWS as linear combinations:

           P * mu  =  Q  +  epsilon,   epsilon ~ N(0, Omega)

     where P is a (K x N) pick matrix (one row per view), Q is a (K)
     vector of view returns, and Omega is the (K x K) covariance of
     view uncertainty (diagonal in the standard formulation).

  3. Combining via Bayesian update.  Posterior expected return:

           mu_BL  =  [ (tau Sigma)^{-1}  +  P^T Omega^{-1} P ]^{-1}
                   * [ (tau Sigma)^{-1} pi  +  P^T Omega^{-1} Q ]

     `tau` is the confidence on the prior (typically 0.025-0.05).

The result is a regularized expected-return vector that produces
stable, sensible portfolio weights when fed to Markowitz.

Two algebraic identities the test suite verifies:

  * With Omega -> infinity (zero confidence in views), mu_BL -> pi
    (the prior dominates)
  * With Omega -> 0 (perfect confidence in one view), the view binds
    exactly (P * mu_BL = Q on those rows)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------------------
#  Equilibrium implied returns
# ---------------------------------------------------------------------------

def implied_equilibrium_returns(market_weights: np.ndarray, cov: np.ndarray,
                                risk_aversion: float = 2.5) -> np.ndarray:
    """pi = lambda * Sigma * w_market.

    The reverse-engineered expected returns at which the market-cap-
    weighted portfolio is the Sharpe-maximizing one for a representative
    investor with risk-aversion `lambda`.
    """
    w = np.asarray(market_weights, dtype=float)
    return risk_aversion * cov @ w


# ---------------------------------------------------------------------------
#  Black-Litterman posterior
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BlackLittermanResult:
    posterior_mean:        np.ndarray   # mu_BL
    posterior_covariance:  np.ndarray   # cov_BL


def black_litterman(
    market_weights:    np.ndarray,
    cov:               np.ndarray,
    pick_matrix:       np.ndarray,        # P, shape (K, N)
    view_returns:      np.ndarray,        # Q, length K
    view_uncertainty:  np.ndarray,        # Omega, shape (K, K)
    risk_aversion:     float = 2.5,
    tau:               float = 0.025,
) -> BlackLittermanResult:
    """Compute the Black-Litterman posterior expected returns.

      pi      = lambda * Sigma * w_market
      mu_BL   = [ (tau Sigma)^{-1} + P^T Omega^{-1} P ]^{-1}
              * [ (tau Sigma)^{-1} pi + P^T Omega^{-1} Q ]
      cov_BL  = Sigma + [ (tau Sigma)^{-1} + P^T Omega^{-1} P ]^{-1}

    """
    pi = implied_equilibrium_returns(market_weights, cov, risk_aversion)
    P  = np.atleast_2d(np.asarray(pick_matrix,      dtype=float))
    Q  = np.atleast_1d(np.asarray(view_returns,     dtype=float))
    Om = np.atleast_2d(np.asarray(view_uncertainty, dtype=float))

    tau_sigma_inv = np.linalg.inv(tau * cov)
    Om_inv        = np.linalg.inv(Om)

    A = tau_sigma_inv + P.T @ Om_inv @ P
    b = tau_sigma_inv @ pi + P.T @ Om_inv @ Q

    mu_bl  = np.linalg.solve(A, b)
    cov_bl = cov + np.linalg.inv(A)

    return BlackLittermanResult(posterior_mean=mu_bl,
                                posterior_covariance=cov_bl)


# ---------------------------------------------------------------------------
#  Standard view-uncertainty default (Idzorek 2005)
# ---------------------------------------------------------------------------

def proportional_omega(pick_matrix: np.ndarray, cov: np.ndarray,
                       tau: float = 0.025) -> np.ndarray:
    """Default Omega = diag(tau * P * Sigma * P^T).

    Each view's uncertainty scales with the prior variance of THAT
    view's portfolio (P_k * Sigma * P_k^T).  Pre-implements the
    Idzorek (2005) simplification."""
    P = np.atleast_2d(np.asarray(pick_matrix, dtype=float))
    return np.diag(np.diag(tau * P @ cov @ P.T))
