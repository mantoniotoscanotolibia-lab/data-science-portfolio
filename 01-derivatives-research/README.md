# Derivatives Pricing & Volatility Research

**Question:** How closely do numerical methods approximate a European option's analytical value, and how does discrete rebalancing affect replication error?

## Method

The original Black–Scholes call function is extended to puts, deterministic boundaries, Greeks, an implied volatility inversion, a Cox–Ross–Rubinstein tree and independent Monte Carlo terminal draws under risk-neutral geometric Brownian motion.

For a non-dividend-paying stock, d1 = [ln(S/K) + (r + sigma²/2)T] / (sigma sqrt(T)), d2 = d1 - sigma sqrt(T), and C = S N(d1) - K exp(-rT) N(d2). Put-call parity provides an independent algebraic check. The binomial recursion discounts the risk-neutral expected payoff; MC standard error is the sample standard deviation divided by sqrt(n). Vega and rho are per unit change; theta is annual calendar-time decay.

The hedge experiment buys the model delta, places residual value in a cash account, and rebalances self-financing at fixed intervals. Error is terminal portfolio minus payoff, with no transaction costs. All numerical experiments use a fixed seed and benchmark inputs S=K=100, T=1, r=5%, sigma=20%.

![Convergence](results/convergence.svg)
![Hedge error](results/hedging.svg)

- [Metrics](results/metrics.json)
- [Monte Carlo](results/monte_carlo.csv) · [CRR](results/binomial.csv) · [Hedging](results/hedge.csv)
- [Implementation](../quant_research/derivatives.py) · [Tests](../tests/test_research.py)

## Reference results (executed)

Analytic call: 10.450584; CRR with 1,000 steps: 10.448584; MC with 1,000,000 draws: 10.453195 (95% approximate CI 10.424322–10.482069). Simulated hedge RMSE: 1.9665, 0.9470 and 0.4463 for 12, 52 and 252 rebalances. These are theoretical/simulation checks, not trading results.

## Limits and next steps

This is a mathematical benchmark, not observed market option prices. Constant volatility, constant rates, no dividends, no transaction costs, and European exercise are strong assumptions. The implied-volatility roundtrip is not an empirical volatility surface. Next: obtain licensed option quotes, filter arbitrage violations, compare calibration error, and test realistic hedging costs.
