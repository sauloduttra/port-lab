"""Markowitz efficient frontier: trace it, find GMV and tangency points."""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from port import (
    efficient_frontier,
    gmv_portfolio,
    portfolio_return,
    portfolio_volatility,
    sharpe_ratio,
    tangency_portfolio,
)

# 4 assets: cash-like, bonds, equities, EM
mu  = np.array([0.03, 0.05, 0.10, 0.12])
cov = np.array([
    [0.0010, 0.0005, 0.0002, 0.0000],
    [0.0005, 0.0040, 0.0008, 0.0012],
    [0.0002, 0.0008, 0.0250, 0.0150],
    [0.0000, 0.0012, 0.0150, 0.0400],
])
rf = 0.02

# Closed-form portfolios
w_gmv = gmv_portfolio(cov)
w_tan = tangency_portfolio(mu, cov, risk_free=rf)

print("=" * 70)
print(f"  GMV portfolio:   weights = {w_gmv.round(3)}")
print(f"                   sigma   = {portfolio_volatility(w_gmv, cov):.4%}")
print(f"                   ret     = {portfolio_return(w_gmv, mu):.4%}")
print()
print(f"  Tangency:        weights = {w_tan.round(3)}")
print(f"                   sigma   = {portfolio_volatility(w_tan, cov):.4%}")
print(f"                   ret     = {portfolio_return(w_tan, mu):.4%}")
print(f"                   Sharpe  = {sharpe_ratio(w_tan, mu, cov, rf):.4f}")
print("=" * 70)

# Trace the frontier
frontier = efficient_frontier(mu, cov, n_points=80)
vols = [fp.volatility for fp in frontier]
rets = [fp.target_return for fp in frontier]

# Plot
fig, ax = plt.subplots(figsize=(9, 6))
ax.plot(vols, rets, 'b-', linewidth=2, label='Efficient frontier')
ax.scatter([portfolio_volatility(w_gmv, cov)], [portfolio_return(w_gmv, mu)],
           s=150, color='red', zorder=5, label='GMV portfolio')
ax.scatter([portfolio_volatility(w_tan, cov)], [portfolio_return(w_tan, mu)],
           s=150, color='green', zorder=5, label='Tangency portfolio')

# Individual assets
for i in range(len(mu)):
    sigma_i = np.sqrt(cov[i, i])
    ax.scatter([sigma_i], [mu[i]], s=80, color='gray', alpha=0.6)
    ax.annotate(f"Asset {i+1}", (sigma_i, mu[i]),
                xytext=(5, 5), textcoords='offset points', fontsize=9)

ax.set_xlabel("Portfolio volatility", fontsize=11)
ax.set_ylabel("Portfolio expected return", fontsize=11)
ax.set_title("Markowitz efficient frontier", fontsize=13, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("efficient_frontier.png", dpi=120)
print("  -> efficient_frontier.png")
