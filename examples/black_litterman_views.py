"""Black-Litterman in action: market equilibrium + 2 explicit views.

Setup: 4-asset universe (cash, bonds, US equity, EM equity).  Market
cap weights provided.  Manager has 2 views:
  V1: US equity will outperform bonds by 4%
  V2: EM equity will return 12%

Combines via Bayesian update.
"""
from __future__ import annotations

import numpy as np

from port import (
    black_litterman,
    implied_equilibrium_returns,
    portfolio_return,
    proportional_omega,
    tangency_portfolio,
)

# Market-cap weights (cash, bonds, US equity, EM equity)
w_market = np.array([0.05, 0.40, 0.45, 0.10])

# Covariance matrix (annualized)
cov = np.array([
    [0.0004, 0.0002, 0.0001, 0.0002],
    [0.0002, 0.0049, 0.0007, 0.0010],
    [0.0001, 0.0007, 0.0289, 0.0150],
    [0.0002, 0.0010, 0.0150, 0.0441],
])

# Implied equilibrium returns
pi = implied_equilibrium_returns(w_market, cov, risk_aversion=2.5)
print("=" * 70)
print(f"  Implied equilibrium expected returns (pi):")
for name, p in zip(["Cash", "Bonds", "US eq", "EM eq"], pi):
    print(f"    {name:<10}  {p:+.4%}")
print()

# Two views:
#   V1: US equity outperforms bonds by 4%  ->  asset 3 - asset 2 = 0.04
#   V2: EM equity returns 12%              ->  asset 4 = 0.12
P = np.array([
    [0.0, -1.0, 1.0, 0.0],     # US - Bonds
    [0.0,  0.0, 0.0, 1.0],     # EM absolute
])
Q = np.array([0.04, 0.12])
Omega = proportional_omega(P, cov, tau=0.025)

print(f"  Views:")
print(f"    V1: US equity outperforms bonds by 4.00%")
print(f"    V2: EM equity will return 12.00%")
print()

# Apply Black-Litterman
result = black_litterman(market_weights=w_market, cov=cov,
                         pick_matrix=P, view_returns=Q,
                         view_uncertainty=Omega,
                         risk_aversion=2.5, tau=0.025)
print(f"  Posterior expected returns (mu_BL):")
for name, p, b in zip(["Cash", "Bonds", "US eq", "EM eq"], pi, result.posterior_mean):
    delta = b - p
    print(f"    {name:<10}  {p:+.4%}  ->  {b:+.4%}    ({delta:+.4%})")
print()

# Markowitz on the BL posterior (rf=0 for a cleaner demonstration; the
# implied returns are low here so a high rf would push tangency to cash)
w_tan = tangency_portfolio(result.posterior_mean, cov, risk_free=0.0)
print(f"  Tangency portfolio on BL posterior:")
for name, w in zip(["Cash", "Bonds", "US eq", "EM eq"], w_tan):
    print(f"    {name:<10}  {w:>7.2%}")

print()
print(f"  Reading: BL POSTERIOR shifts US equity and EM equity UP (consistent with views)")
print(f"  and shifts bonds DOWN.  The new tangency portfolio overweights US and EM.")
print(f"  Without BL, raw Markowitz on historical means would produce extreme weights.")
