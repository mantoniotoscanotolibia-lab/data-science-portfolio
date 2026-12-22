# Research revision notes

Original snapshot: [6e7c1a6](https://github.com/mantoniotoscanotolibia-lab/data-science-portfolio/tree/6e7c1a68c0c7ad3c937f419a26f9e413a87e5f67). The original tree is preserved unchanged in archive/original and Git history. Archived code and README claims are historical, not current evidence; do not execute unreviewed archived scripts.

| Original source | Revised module | Main changes |
|---|---|---|
| black_scholes_option.py | derivatives.py | Put pricing, expiry and zero-volatility boundaries, Greeks, numerical benchmarks, implied-vol roundtrip, hedging |
| mxn_usd_macro_ml_model.py | fx.py | Explicit release availability, matured labels, delayed execution, train-only scaling/baseline, expanding walk-forward, costs |
| natural_gas_price_forecasting.py, natural-gas-trading-strategy.py, gas_storage_contract_pricing.py | energy.py | Fit only preceding months, naive benchmarks, constrained LP, no retrospective trading claims |
| credit_risk_model.py, fico_credit_rating_model.py | credit.py | Prefix-sum DP retained, exact likelihood boundaries, minimum size, gap-safe mapping, monotone smoothed PD, synthetic holdout |
| Akiya/ESG scripts | applied-research | Context and limitations instead of flagship projects |

The original Monte Carlo-named files calculate a fixed-weight portfolio, rather than simulate GBM; the new simulation implements actual risk-neutral GBM. The original Markowitz-named files duplicate option pricing and are not advertised as portfolio optimization. Urban vacancy analysis was listed in the old README but no implementation was present. No old backtest performance is carried forward.

The new modules, tests, experiments, documentation and figures were developed with AI assistance, with local automated checks. They remain subject to the author's review and understanding. Numerical correctness on tested cases does not establish market effectiveness. The FX and credit demonstrations are seeded artificial datasets, gas sample provenance is unknown and derivatives use theoretical scenarios. Real-data work is a separate future research milestone.

Study sequence: derive Black–Scholes and put-call parity; implement CRR and explain Monte Carlo standard error; trace FX information/label/execution timing; write and solve inventory conservation constraints; derive Bernoulli likelihood and reconstruct the DP solution. Re-run each experiment and explain baseline, assumptions, failure modes and results before using it in interviews.

Local reference validation: Python 3.12.16 with the pinned direct dependency versions, 17/17 unittest checks passed, all four reference experiments executed. CI is configured but remote execution has not yet been verified.
