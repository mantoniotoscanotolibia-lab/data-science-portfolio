# Systematic FX Research — USD/MXN

**Question:** Can price dynamics and previously released interest-rate information improve directional predictions relative to a training-only majority baseline?

## Method

Retains the original rolling returns, moving averages, volatility, Federal Reserve rate-change hypothesis, logistic regression and random forest. This version uses relative price features, a US–Mexico rate differential, a standardization pipeline fitted on eligible training data, and repeated expanding-window predictions.

A decision uses observations through session t; execution is proxied by the next session price (t+1), and the position closes at t+2. Training rows are eligible only if their exit precedes the decision date. Macro rows must have an explicit availability date strictly before the decision; the last two unlabeled quotes are excluded. Each long-USD prediction opens a separate one-session position; flat otherwise. Costs are two basis points per side, using multiplicative return deductions. No financing, bid/ask history, market impact or executable quote data are modeled.

## Evidence

![Synthetic pipeline example](results/equity.svg)

[Metrics](results/metrics.json) · [Predictions](results/predictions.csv) · [Implementation](../quant_research/fx.py)

The bundled run is a **synthetic pipeline demonstration**, not evidence of predictive value or a profitable strategy. The old API credentials are not needed and the previous retrospective performance is not carried forward.

## Reference results (synthetic only)

316 walk-forward predictions: majority baseline 50.32%, logistic 49.68%, forest 47.78%. Neither model exceeded the baseline. The hypothetical net return was negative (−6.23%). These observations verify pipeline behavior only.

## Real-data protocol

The original source candidates are Banco de México (SF43718) and FRED (FEDFUNDS). Use actual session quotes, release dates, and vintages known at the decision time; a series' observation date alone is insufficient. Add an observed Mexican policy rate with corresponding availability. Record provenance, timestamps, units, holidays, revisions and any transformations. Do not use revised values with historical release dates. Required CSV schemas:

- Quotes: `date,price` (MXN per USD, one observation per session).
- Macro: `available_at,us_rate,mx_rate` (one eligible combined snapshot per release date, retaining previously known values).

```bash
python run_research.py --fx-quotes quotes.csv --fx-macro vintages.csv --output-root private-data/fx
```

The runner cannot determine whether supplied data were truly point-in-time; this must be independently checked. Before drawing conclusions, lock the specification, use a genuinely untouched test period, compare price-only vs macro variants, test spread/financing sensitivity and assess regime dependence and uncertainty.
