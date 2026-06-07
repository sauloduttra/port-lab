# port-lab

A **portfolio construction toolkit from first principles** in pure Python +
NumPy.  Covers the four canonical allocation methods used on the buy
side: **Markowitz** mean-variance, **Black-Litterman** Bayesian update,
**Risk Parity** (Equal Risk Contribution), and **Hierarchical Risk
Parity** (Lopez de Prado 2016).

**36/36 tests** verifying algebraic identities (Euler decomposition of
risk, closed-form GMV, Black-Litterman degenerate limits, ERC equal-
contribution property), every formula derived from its paper.

```
$ pytest tests/
=========================== 36 passed in 0.36s ============================
```

## Why this exists

Portfolio construction is the FINAL step in the buy-side analytical
chain.  All the upstream work — factor models (`tinystat`), cost of
capital (`corpfin-lab`), intrinsic-value DDMs (`eqval-lab`), fixed
income (`fixedalt-lab`) — produces **inputs** (expected returns and
covariances).  Allocation produces **decisions**.

Each method in this repo answers a different question:

| Question | Method |
|---|---|
| What weights minimise risk for a given return target? | **Markowitz** |
| How do I combine market wisdom with my own views? | **Black-Litterman** |
| What weights give every asset an equal vote in portfolio risk? | **Risk Parity** |
| How do I avoid inverting an ill-conditioned covariance matrix? | **HRP** |

## The 5 modules

| Module | Topic | Headline functions |
|---|---|---|
| `stats.py` | Portfolio return / variance / Sharpe + **risk contributions** | `portfolio_return`, `portfolio_volatility`, `risk_contributions`, `diversification_ratio` |
| `markowitz.py` | GMV, tangency, mean-variance frontier — all closed form | `gmv_portfolio`, `tangency_portfolio`, `mean_variance_portfolio`, `efficient_frontier`, `long_only_min_variance` |
| `black_litterman.py` | Bayesian update of equilibrium returns with views | `implied_equilibrium_returns`, `black_litterman`, `proportional_omega` |
| `risk_parity.py` | Equal Risk Contribution via cyclical descent | `risk_parity_weights`, `inverse_volatility_weights` |
| `hrp.py` | Hierarchical clustering + recursive bisection (Lopez de Prado 2016) | `correlation_distance`, `single_linkage_order`, `hrp_weights` |

## API in 30 seconds

```python
import numpy as np
from port import (
    gmv_portfolio, tangency_portfolio, mean_variance_portfolio,
    efficient_frontier, risk_parity_weights, hrp_weights,
    implied_equilibrium_returns, black_litterman,
    risk_contributions, portfolio_volatility, sharpe_ratio,
)

# 4 assets
mu  = np.array([0.04, 0.06, 0.10, 0.12])
cov = np.diag([0.01, 0.02, 0.05, 0.08]) + 0.005 * np.ones((4, 4))

# Markowitz closed forms
w_gmv = gmv_portfolio(cov)                       # min-variance
w_tan = tangency_portfolio(mu, cov, risk_free=0.02)   # max Sharpe

# Frontier
frontier = efficient_frontier(mu, cov, n_points=50)

# Risk Parity (no expected returns needed)
result = risk_parity_weights(cov)
# At convergence, each asset contributes exactly 1/4 of total risk

# Hierarchical Risk Parity (Lopez de Prado)
w_hrp = hrp_weights(cov)
# Robust to estimation error; doesn't invert Sigma

# Black-Litterman with one view: asset 3 outperforms asset 4 by 3%
w_market = np.array([0.4, 0.3, 0.2, 0.1])
P = np.array([[0, 0, 1, -1]])
Q = np.array([0.03])
Omega = np.array([[0.0001]])
bl = black_litterman(market_weights=w_market, cov=cov,
                     pick_matrix=P, view_returns=Q,
                     view_uncertainty=Omega)
print(bl.posterior_mean)
```

## The algebraic identities we actually test

36 tests, every one an identity the formula must satisfy:

### Portfolio statistics
- `portfolio_return == w^T mu` (definition)
- `portfolio_variance == w^T Sigma w` (definition)
- **`sum(total_risk_contributions) == portfolio_volatility`** (Euler's theorem)
- `sum(percent_contributions) == 1` exactly
- Diversification ratio ≥ 1 always; equality iff all assets perfectly correlated

### Markowitz
- **GMV weights sum to 1** (fully invested by construction)
- GMV is unique when Σ is positive-definite
- GMV minimises variance over all fully-invested portfolios
- GMV with `Σ = c·I` equals the equal-weight portfolio
- Tangency portfolio maximises Sharpe — verified vs. local perturbations
- Mean-variance portfolio at target μ_target satisfies `w^T μ = μ_target` exactly
- Long-only solution equals unconstrained GMV when GMV has no negative weights

### Black-Litterman
- **`Omega → ∞` recovers the prior** (no-information limit)
- **`Omega → 0` binds the view exactly** (perfect-confidence limit)
- Implied equilibrium dimensions correct: `pi = lambda · Sigma · w_market`
- Default Omega is diagonal (Idzorek 2005 simplification)

### Risk Parity
- ERC weights sum to 1 (fully invested)
- ERC weights are all non-negative (implicitly long-only)
- **At convergence, every asset contributes exactly 1/N of total risk** (the defining property)
- For N identical assets (same vol, same pairwise correlation), ERC = equal-weight
- Inverse-volatility weighting matches ERC when correlations are zero

### Hierarchical Risk Parity (Lopez de Prado 2016)
- `correlation_distance(corr=1) == 0` (perfectly correlated assets have zero distance)
- `correlation_distance(corr=-1) == 1` (anti-correlated assets at max distance)
- Diagonal of `cov_to_corr(Sigma)` is always 1
- HRP weights sum to 1 (fully invested)
- HRP weights all non-negative (long-only by construction)
- Within a single cluster, HRP allocates LESS to the higher-variance asset
- `single_linkage_order` always returns a permutation of {0, ..., n-1}

## Worked examples

```bash
PYTHONPATH=. python examples/efficient_frontier.py        # frontier + GMV + tangency
PYTHONPATH=. python examples/four_allocations_compared.py # EW vs MVO vs RP vs HRP
PYTHONPATH=. python examples/black_litterman_views.py     # equilibrium + views
```

Headline output from `four_allocations_compared.py`:

```
  Risk contributions (% of total risk)
  Method                    asset 1   2     3     4     5     6
  Equal-Weight                1.8%    2.5%   13.5%   21.2%   27.8%   33.2%
  Tangency (Markowitz)       15.1%   28.6%   13.8%   11.2%    8.6%   22.7%
  Risk Parity (ERC)          16.7%   16.7%   16.7%   16.7%   16.7%   16.7%
  HRP                        47.6%   30.0%   11.1%    6.4%    3.0%    2.0%
```

Equal-weight gives every asset the same **dollar** weight but the high-
vol equities dominate the actual risk.  Risk Parity gives every asset
**exactly 1/N of the risk** — a different, often-more-stable choice.

## Quick start

```bash
pip install -r requirements.txt        # numpy, scipy, matplotlib, pytest
pytest tests/                          # 36 passed in ~0.36s
PYTHONPATH=. python examples/efficient_frontier.py
```

## What's intentionally NOT here yet

  * **v0.2.0** — Constrained Markowitz with sector caps + position
    limits (already infra via `long_only_min_variance`; needs sector
    matrix interface)
  * **v0.2.0 alt** — Newton-Raphson Risk Parity (faster convergence
    than cyclical descent for large N)
  * **v0.3.0** — Mean-CVaR and minimum-CVaR portfolios (downside risk
    objectives)
  * **v0.3.0 alt** — Robust optimization with uncertainty sets around μ

## Related repos — the full buy-side stack

This repo is the FINAL piece of the CFA-aligned portfolio.  All inputs
come from the previous repos:

  - [`tinystat`](https://github.com/sauloduttra/tinystat) — OLS to
    estimate factor loadings, AR(1) for forecasting input series
  - [`corpfin-lab`](https://github.com/sauloduttra/corpfin-lab) —
    CAPM / Fama-French / Pastor-Stambaugh produce the **μ vector**
  - [`eqval-lab`](https://github.com/sauloduttra/eqval-lab) — DDM /
    multiples produce per-asset intrinsic values that inform μ
  - [`fra-lab`](https://github.com/sauloduttra/fra-lab) — FRA quality
    flags (Beneish, Altman) filter the eligible asset universe
  - [`fixedalt-lab`](https://github.com/sauloduttra/fixedalt-lab) —
    bond curves and PE multiples enter the cross-asset Σ

**The stack:**

```
tinystat → corpfin-lab → eqval-lab → port-lab
   stats     cost of      intrinsic    allocation
             capital      value        DECISION
                                       <-- you are here
```

The point of `port-lab` is that you don't need 4 different libraries
to do this.  Same first-principles philosophy, same identity-based
tests, same readability across repos.

## References

  * **Markowitz, H. (1952).** *Portfolio Selection.*  Journal of
    Finance 7(1).  The original mean-variance paper.
  * **Black, F. & Litterman, R. (1992).** *Global Portfolio
    Optimization.*  FAJ 48(5).
  * **Idzorek, T. (2005).** *A step-by-step guide to the Black-
    Litterman model.*  Ibbotson Associates working paper.
  * **Maillard, S., Roncalli, T., Teïletche, J. (2010).** *The
    Properties of Equally Weighted Risk Contribution Portfolios.*
    JPM 36(4).
  * **Spinu, F. (2013).** *An Algorithm for Computing Risk Parity
    Weights.*  SSRN.
  * **Lopez de Prado, M. (2016).** *Building Diversified Portfolios
    that Outperform Out of Sample.*  JPM 42(4).  (The HRP paper.)
  * **CFA Institute (2024).** *Level III Curriculum, Vol. 1:
    Portfolio Management and Wealth Planning.*
