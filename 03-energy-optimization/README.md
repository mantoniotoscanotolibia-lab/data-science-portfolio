# Energy Markets & Storage Optimization

**Question:** How do seasonal forecasts compare with simple benchmarks, and what is the deterministic value of storage flexibility given a known price curve?

Combines the original natural gas forecasting, trading and contract pricing prototypes into two experiments. The sample is the exact 48 monthly price observations already embedded in the original sources, October 2020–September 2024. Market, currency, units and provenance are not independently verified. Treat as an illustrative sample.

## Forecasting

The original log-price quadratic trend and monthly effects are estimated on expanding windows of at least 24 months, then used to predict the next observed month. Last-price and seasonal-naive forecasts are benchmarks; MAE is measured over the same 24 predictions. Interpolation through known prices is not a forecasting metric. Log-price exponentiation estimates a conditional geometric mean; no bias correction is applied.

## Storage valuation

Replaces the greedy fixed event logic with a linear program over injection i, withdrawal w and end-of-period inventory I. Maximize discounted cash flows: price × (w − i), less handling costs on both actions and holding costs on inventory. Inventory satisfies I[t] = I[t−1] + i[t] − w[t] and capacity, injection and withdrawal limits. The initial and final inventory are fixed. The solver assumes costs/rates per period, no losses and no transport delay. Simultaneous injection and withdrawal are allowed; nonnegative costs make cycling non-beneficial.

The last six sample prices are treated as a **known illustrative curve**, not an actual historical forward curve or realizable trading profit. The earlier trading backtest used full-sample fits; its returns are not reported.

![Forecast and storage](results/forecast_storage.svg)

[Metrics](results/metrics.json) · [Forecasts](results/forecast.csv) · [Storage schedule](results/storage.csv) · [Data](data/original_sample.csv) · [Implementation](../quant_research/energy.py)

## Reference results (unverified sample)

24 next-month predictions: seasonal trend MAE 0.2034, last-price MAE 0.3417, seasonal-naive MAE 0.5667 (sample units). The deterministic six-period storage LP produced 195 sample monetary units under the stated assumptions. Neither result establishes actual commodity-market performance.

For an external, documented consecutive monthly series with columns Dates,Prices:
```bash
python run_research.py --gas prices.csv --output-root private-data/gas
```
Next: documented real commodity data, forecast uncertainty, observed forward curves, rolling decisions under uncertainty and realistic contract constraints. No alpha claim.
