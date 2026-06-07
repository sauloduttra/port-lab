"""Tests for Black-Litterman, Risk Parity, and Hierarchical Risk Parity."""
from __future__ import annotations

import math

import numpy as np

from port import (
    black_litterman,
    correlation_distance,
    cov_to_corr,
    hrp_weights,
    implied_equilibrium_returns,
    inverse_volatility_weights,
    proportional_omega,
    risk_contributions,
    risk_parity_weights,
    single_linkage_order,
)


# ----- Black-Litterman --------------------------------------------------

def test_bl_no_views_recovers_prior():
    """With extremely large view uncertainty (Omega -> infinity), the
    posterior should be essentially identical to the prior pi."""
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    w_market = np.array([0.6, 0.4])
    pi = implied_equilibrium_returns(w_market, cov, risk_aversion=2.5)

    # One view with HUGE uncertainty -> view has no information
    P = np.array([[1.0, -1.0]])
    Q = np.array([0.05])
    Omega = np.array([[1e6]])

    result = black_litterman(market_weights=w_market, cov=cov,
                             pick_matrix=P, view_returns=Q,
                             view_uncertainty=Omega,
                             risk_aversion=2.5, tau=0.025)
    # Posterior mean should be very close to prior pi
    np.testing.assert_allclose(result.posterior_mean, pi, atol=1e-4)


def test_bl_perfect_confidence_binds_view():
    """With very small view uncertainty, the posterior should honour
    the view nearly exactly: P * mu_BL ~= Q."""
    cov = np.array([[0.04, 0.01, 0.005],
                    [0.01, 0.09, 0.01],
                    [0.005, 0.01, 0.16]])
    w_market = np.array([0.4, 0.4, 0.2])
    P = np.array([[1.0, 0.0, -1.0]])   # asset 1 outperforms asset 3 by Q
    Q = np.array([0.06])
    Omega = np.array([[1e-10]])         # very tight confidence

    result = black_litterman(market_weights=w_market, cov=cov,
                             pick_matrix=P, view_returns=Q,
                             view_uncertainty=Omega)
    view_value = P @ result.posterior_mean
    np.testing.assert_allclose(view_value, Q, atol=1e-3)


def test_implied_equilibrium_dimensions():
    """pi = lambda * Sigma * w returns a vector of correct length."""
    cov = np.eye(4) * 0.04
    w   = np.array([0.25, 0.25, 0.25, 0.25])
    pi  = implied_equilibrium_returns(w, cov, risk_aversion=2.5)
    assert pi.shape == (4,)
    expected = 2.5 * 0.04 * 0.25
    np.testing.assert_allclose(pi, expected * np.ones(4), rtol=1e-12)


def test_proportional_omega_diagonal():
    """Default Omega is diagonal."""
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    P = np.array([[1.0, -1.0], [0.5, 0.5]])
    Om = proportional_omega(P, cov, tau=0.025)
    # Diagonal: off-diagonals are zero
    assert math.isclose(Om[0, 1], 0.0, abs_tol=1e-12)
    assert math.isclose(Om[1, 0], 0.0, abs_tol=1e-12)


# ----- Risk Parity ------------------------------------------------------

def test_risk_parity_weights_sum_to_one():
    """RP is fully invested."""
    cov = np.array([[0.04, 0.005, 0.01],
                    [0.005, 0.09, 0.02],
                    [0.01, 0.02, 0.16]])
    res = risk_parity_weights(cov)
    assert math.isclose(res.weights.sum(), 1.0, rel_tol=1e-10)


def test_risk_parity_weights_all_positive():
    """RP is implicitly long-only."""
    cov = np.array([[0.04, 0.005, 0.01],
                    [0.005, 0.09, 0.02],
                    [0.01, 0.02, 0.16]])
    res = risk_parity_weights(cov)
    assert (res.weights >= -1e-12).all()


def test_risk_parity_equal_contributions_at_convergence():
    """At convergence, each asset contributes the SAME percentage to
    total risk -- the defining property of ERC."""
    cov = np.array([[0.04, 0.005, 0.01],
                    [0.005, 0.09, 0.02],
                    [0.01, 0.02, 0.16]])
    res = risk_parity_weights(cov, tol=1e-12)
    rc = risk_contributions(res.weights, cov)
    n = len(res.weights)
    target = 1.0 / n
    # All percent contributions within 1e-6 of 1/N
    np.testing.assert_allclose(rc.percent, target * np.ones(n), atol=1e-6)


def test_risk_parity_equal_weight_for_identical_assets():
    """Identical assets (same variance, same correlation) -> equal weights."""
    rho = 0.3
    s2 = 0.04
    cov = np.array([[s2,         rho * s2,   rho * s2],
                    [rho * s2,   s2,         rho * s2],
                    [rho * s2,   rho * s2,   s2]])
    res = risk_parity_weights(cov)
    expected = np.array([1/3, 1/3, 1/3])
    np.testing.assert_allclose(res.weights, expected, atol=1e-6)


def test_inverse_volatility_weights_sum_to_one():
    cov = np.diag([0.04, 0.09, 0.16])
    w = inverse_volatility_weights(cov)
    assert math.isclose(w.sum(), 1.0, rel_tol=1e-12)


def test_inverse_volatility_matches_rp_for_uncorrelated_assets():
    """When correlations are zero, ERC = inverse-variance.  But the
    inverse-VOL weights match in spirit -- both proportional to 1/sigma."""
    cov = np.diag([0.04, 0.16])
    inv_vol = inverse_volatility_weights(cov)
    # Inverse-vol weighting: 1/0.2 = 5 and 1/0.4 = 2.5, normalized -> 2/3, 1/3
    np.testing.assert_allclose(inv_vol, np.array([2/3, 1/3]), rtol=1e-10)


# ----- HRP --------------------------------------------------------------

def test_correlation_distance_zero_at_perfect_correlation():
    """d_ij = 0 when corr_ij = 1."""
    corr = np.array([[1.0, 1.0], [1.0, 1.0]])
    d = correlation_distance(corr)
    np.testing.assert_allclose(d, np.zeros((2, 2)), atol=1e-12)


def test_correlation_distance_max_at_anti_correlation():
    """d_ij = 1 when corr_ij = -1."""
    corr = np.array([[1.0, -1.0], [-1.0, 1.0]])
    d = correlation_distance(corr)
    # d_12 = sqrt(0.5 * (1 - (-1))) = sqrt(1) = 1
    assert math.isclose(d[0, 1], 1.0, rel_tol=1e-12)


def test_cov_to_corr_diagonal_is_one():
    """Diagonal of correlation matrix is always 1."""
    cov = np.array([[0.04, 0.01], [0.01, 0.09]])
    corr = cov_to_corr(cov)
    np.testing.assert_allclose(np.diag(corr), np.ones(2), rtol=1e-12)


def test_hrp_weights_sum_to_one():
    """HRP is fully invested."""
    rng = np.random.default_rng(42)
    n = 6
    A = rng.standard_normal((n, n))
    cov = A.T @ A + np.eye(n) * 0.05
    w = hrp_weights(cov)
    assert math.isclose(w.sum(), 1.0, rel_tol=1e-10)


def test_hrp_weights_all_positive():
    """HRP is long-only by construction."""
    rng = np.random.default_rng(43)
    n = 5
    A = rng.standard_normal((n, n))
    cov = A.T @ A + np.eye(n) * 0.05
    w = hrp_weights(cov)
    assert (w > -1e-12).all()


def test_hrp_single_asset_returns_unit_weight():
    """Degenerate case: 1 asset -> weight is 1."""
    cov = np.array([[0.04]])
    w = hrp_weights(cov)
    assert math.isclose(w[0], 1.0, rel_tol=1e-12)


def test_single_linkage_order_returns_permutation():
    """Output is a permutation of {0, 1, ..., n-1}."""
    rng = np.random.default_rng(44)
    n = 5
    A = rng.standard_normal((n, n))
    cov = A.T @ A + np.eye(n) * 0.05
    corr = cov_to_corr(cov)
    dist = correlation_distance(corr)
    order = single_linkage_order(dist)
    assert sorted(order) == list(range(n))


def test_hrp_higher_var_assets_get_lower_weight():
    """Inside a single cluster, HRP allocates LESS to the higher-variance
    asset.  Synthetic 2-asset test."""
    cov = np.array([[0.01, 0.0], [0.0, 0.16]])
    w = hrp_weights(cov)
    # Lower-variance asset (index 0) should get more weight
    assert w[0] > w[1]
