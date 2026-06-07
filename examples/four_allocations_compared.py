"""Compare 4 portfolio allocation methods on the same covariance matrix:

  - Equal-Weight (1/N)
  - Markowitz Tangency
  - Equal-Risk-Contribution (ERC / Risk Parity)
  - Hierarchical Risk Parity (HRP)

Same expected returns and covariance.  Highlights how different
allocators DO different things on the SAME data.
"""
from __future__ import annotations

import numpy as np

from port import (
    gmv_portfolio,
    hrp_weights,
    portfolio_return,
    portfolio_volatility,
    risk_contributions,
    risk_parity_weights,
    sharpe_ratio,
    tangency_portfolio,
)

# 6 assets across asset-classes / sectors
np.random.seed(7)
n = 6
mu  = np.array([0.04, 0.05, 0.08, 0.10, 0.12, 0.15])
vols = np.array([0.05, 0.06, 0.12, 0.16, 0.20, 0.25])

# A realistic-looking correlation: positives in equities, low elsewhere
corr = np.array([
    [1.0,  0.3,  0.1,  0.1,  0.1,  0.1],
    [0.3,  1.0,  0.2,  0.1,  0.1,  0.1],
    [0.1,  0.2,  1.0,  0.6,  0.5,  0.4],
    [0.1,  0.1,  0.6,  1.0,  0.7,  0.5],
    [0.1,  0.1,  0.5,  0.7,  1.0,  0.6],
    [0.1,  0.1,  0.4,  0.5,  0.6,  1.0],
])
cov = corr * np.outer(vols, vols)

# Four allocations
w_ew  = np.ones(n) / n
w_tan = tangency_portfolio(mu, cov, risk_free=0.02)
w_rp  = risk_parity_weights(cov).weights
w_hrp = hrp_weights(cov)

names = ["Equal-Weight", "Tangency (Markowitz)", "Risk Parity (ERC)", "HRP"]
weights = [w_ew, w_tan, w_rp, w_hrp]

print("=" * 88)
print(f"  {'Method':<24}  {'Return':>9}  {'Vol':>9}  {'Sharpe':>9}  weights")
print("=" * 88)
for nm, w in zip(names, weights):
    ret = portfolio_return(w, mu)
    vol = portfolio_volatility(w, cov)
    sr  = sharpe_ratio(w, mu, cov, risk_free=0.02)
    print(f"  {nm:<24}  {ret:>9.4%}  {vol:>9.4%}  {sr:>9.4f}   "
          + np.array2string(w.round(3), separator=', ', suppress_small=True))

print()
print("=" * 88)
print(f"  Risk contributions (% of total risk)")
print("=" * 88)
print(f"  {'Method':<24}  asset 1   2     3     4     5     6")
for nm, w in zip(names, weights):
    rc = risk_contributions(w, cov)
    pct = rc.percent * 100
    print(f"  {nm:<24}  " + "  ".join(f"{p:5.1f}%" for p in pct))

print()
print("  Reading: Equal-Weight gives EACH asset the same DOLLAR weight (1/6 = 16.7%),")
print("           but the high-vol equities take MOST of the actual risk.")
print("           Risk Parity gives each asset 1/6 of the RISK exactly.")
print("           HRP does similar but uses clustering -- robust to estimation error.")
print("           Tangency is the highest-Sharpe choice but VERY sensitive to mu.")
