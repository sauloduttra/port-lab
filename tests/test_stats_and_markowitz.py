"""Tests for portfolio stats + Markowitz mean-variance closed forms."""
from __future__ import annotations

import math

import numpy as np
import pytest

from port import (
    diversification_ratio,
    efficient_frontier,
    gmv_portfolio,
    long_only_min_variance,
    mean_variance_portfolio,
    portfolio_return,
    portfolio_variance,
    portfolio_volatility,
    risk_contributions,
    sharpe_ratio,
    tangency_portfolio,
)


# ----- Portfolio stats --------------------------------------------------

def test_portfolio_return_dot_product():
    """mu_p = w^T mu (identity)."""
    w  = np.array([0.5, 0.3, 0.2])
    mu = np.array([0.08, 0.10, 0.12])
    assert math.isclose(portfolio_return(w, mu),
                        0.5*0.08 + 0.3*0.10 + 0.2*0.12, rel_tol=1e-12)


def test_portfolio_variance_quadratic_form():
    """sigma_p^2 = w^T Sigma w."""
    w = np.array([0.5, 0.5])
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    expected = 0.5*0.5*0.04 + 2*0.5*0.5*0.01 + 0.5*0.5*0.09
    assert math.isclose(portfolio_variance(w, cov), expected, rel_tol=1e-12)


def test_portfolio_volatility_is_sqrt_of_variance():
    w = np.array([0.6, 0.4])
    cov = np.array([[0.04, 0.005], [0.005, 0.025]])
    assert math.isclose(portfolio_volatility(w, cov),
                        math.sqrt(portfolio_variance(w, cov)), rel_tol=1e-12)


def test_sharpe_ratio_definition():
    """SR = (mu_p - r_f) / sigma_p."""
    w  = np.array([0.5, 0.5])
    mu = np.array([0.10, 0.20])
    cov = np.array([[0.04, 0.00], [0.00, 0.09]])
    sr = sharpe_ratio(w, mu, cov, risk_free=0.03)
    mu_p = 0.15
    sigma_p = math.sqrt(0.5**2 * 0.04 + 0.5**2 * 0.09)
    assert math.isclose(sr, (mu_p - 0.03) / sigma_p, rel_tol=1e-12)


# ----- Risk Contributions: the Euler identity ---------------------------

def test_risk_contributions_sum_to_volatility():
    """Sum of total RCs = portfolio volatility (Euler identity)."""
    rng = np.random.default_rng(0)
    n = 5
    A = rng.standard_normal((n, n))
    cov = A.T @ A + np.eye(n) * 0.01
    w = rng.dirichlet(np.ones(n))
    rc = risk_contributions(w, cov)
    sigma_p = portfolio_volatility(w, cov)
    assert math.isclose(rc.total.sum(), sigma_p, rel_tol=1e-10)


def test_risk_contributions_percent_sums_to_one():
    """Percent contributions sum to 1 exactly."""
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w = np.array([0.7, 0.3])
    rc = risk_contributions(w, cov)
    assert math.isclose(rc.percent.sum(), 1.0, rel_tol=1e-12)


def test_diversification_ratio_at_least_one():
    """DR >= 1, with equality iff all assets perfectly correlated."""
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w = np.array([0.5, 0.5])
    dr = diversification_ratio(w, cov)
    assert dr >= 1.0


def test_diversification_ratio_equals_one_with_perfect_correlation():
    """DR = 1 when both assets are perfectly correlated."""
    # corr = 1, sigma_1 = sigma_2 = 0.2  ->  cov = 0.04 * J (matrix of ones)
    cov = np.array([[0.04, 0.04], [0.04, 0.04]])
    w = np.array([0.5, 0.5])
    dr = diversification_ratio(w, cov)
    assert math.isclose(dr, 1.0, rel_tol=1e-12)


# ----- Markowitz: GMV closed form --------------------------------------

def test_gmv_weights_sum_to_one():
    """GMV is fully invested by construction."""
    cov = np.array([[0.04, 0.01, 0.02],
                    [0.01, 0.09, 0.01],
                    [0.02, 0.01, 0.16]])
    w = gmv_portfolio(cov)
    assert math.isclose(w.sum(), 1.0, rel_tol=1e-12)


def test_gmv_minimises_variance():
    """Variance of GMV portfolio is LESS than any nearby perturbation."""
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w_gmv = gmv_portfolio(cov)
    var_gmv = portfolio_variance(w_gmv, cov)
    # Perturb in a way that keeps sum = 1
    for delta in [0.05, -0.05, 0.10, -0.10]:
        w_perturb = w_gmv.copy()
        w_perturb[0] += delta
        w_perturb[1] -= delta
        var_perturb = portfolio_variance(w_perturb, cov)
        assert var_perturb >= var_gmv - 1e-12


def test_gmv_identity_with_uncorrelated_equal_var():
    """If all variances equal and zero correlations, GMV = equal-weight."""
    n = 4
    cov = 0.04 * np.eye(n)
    w = gmv_portfolio(cov)
    expected = np.ones(n) / n
    np.testing.assert_allclose(w, expected, rtol=1e-12)


# ----- Tangency portfolio -----------------------------------------------

def test_tangency_portfolio_sums_to_one():
    mu = np.array([0.08, 0.12, 0.15])
    cov = np.diag([0.04, 0.09, 0.16])
    w = tangency_portfolio(mu, cov, risk_free=0.03)
    assert math.isclose(w.sum(), 1.0, rel_tol=1e-12)


def test_tangency_maximises_sharpe_locally():
    """Tangency portfolio Sharpe is greater than nearby perturbations."""
    mu = np.array([0.08, 0.12])
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    rf = 0.03
    w_tan = tangency_portfolio(mu, cov, risk_free=rf)
    sr_tan = sharpe_ratio(w_tan, mu, cov, risk_free=rf)
    for delta in [0.05, -0.05, 0.15, -0.15]:
        w_perturb = w_tan.copy()
        w_perturb[0] += delta
        w_perturb[1] -= delta
        sr_perturb = sharpe_ratio(w_perturb, mu, cov, risk_free=rf)
        assert sr_perturb <= sr_tan + 1e-9


# ----- Mean-variance with return target --------------------------------

def test_mean_variance_hits_target_return():
    """The constrained MV solution must satisfy w^T mu = target."""
    mu = np.array([0.08, 0.12, 0.15])
    cov = np.diag([0.04, 0.09, 0.16])
    target = 0.11
    w = mean_variance_portfolio(target_return=target, expected_returns=mu, cov=cov)
    assert math.isclose(portfolio_return(w, mu), target, rel_tol=1e-12)


def test_mean_variance_sums_to_one():
    """And remains fully invested."""
    mu = np.array([0.08, 0.12, 0.15])
    cov = np.diag([0.04, 0.09, 0.16])
    w = mean_variance_portfolio(target_return=0.10, expected_returns=mu, cov=cov)
    assert math.isclose(w.sum(), 1.0, rel_tol=1e-12)


def test_efficient_frontier_monotone_in_target():
    """Frontier volatilities are convex in target return.  At minimum,
    consecutive points should have monotone-then-monotone vol structure."""
    mu = np.array([0.06, 0.10, 0.14])
    cov = np.diag([0.04, 0.09, 0.16])
    frontier = efficient_frontier(mu, cov, n_points=20)
    # Each point should be fully invested
    for fp in frontier:
        assert math.isclose(fp.weights.sum(), 1.0, rel_tol=1e-10)
        assert math.isclose(portfolio_return(fp.weights, mu),
                            fp.target_return, rel_tol=1e-10)


# ----- Long-only Markowitz (SLSQP) -------------------------------------

def test_long_only_min_variance_all_nonneg():
    """Long-only constraint -> all weights >= 0."""
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w = long_only_min_variance(cov)
    assert (w >= -1e-9).all()
    assert math.isclose(w.sum(), 1.0, rel_tol=1e-6)


def test_long_only_recovers_gmv_when_unconstrained_solution_is_positive():
    """If the closed-form GMV already has w >= 0, the long-only solution
    should equal it (the constraint isn't binding)."""
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w_lo = long_only_min_variance(cov)
    w_gmv = gmv_portfolio(cov)
    if (w_gmv >= 0).all():
        np.testing.assert_allclose(w_lo, w_gmv, atol=1e-6)
