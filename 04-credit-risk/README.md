# Credit Risk & Model Validation

**Question:** Can contiguous score segmentation generate useful probability estimates compared with a logistic model and a base-rate baseline?

## Method

The original credit model groups borrowers by score and uses prefix sums for interval sizes and default counts. For each contiguous bucket, the Bernoulli maximum-likelihood estimate is defaults / count. Its log-likelihood is k log(p) + (n−k) log(1−p), with zero contribution from zero-count terms.

The dynamic program maximizes total in-sample log-likelihood for a fixed number of buckets, respecting a minimum bucket size. Equal scores cannot be split. Complexity is O(Bm²) for B buckets and m distinct scores, with O(m²) interval memory. We preserve the original objective, correct pure-bucket likelihood, place rating boundaries at midpoints between buckets, smooth estimated probabilities with a half-count prior and enforce nonincreasing PD versus score using weighted isotonic regression. The postprocessing is not claimed to be a globally optimal constrained monotone segmentation.

## Evidence

- Exact original 28 examples: [bucket table](results/original_sample_buckets.csv), only an algorithm illustration.
- Seeded synthetic 2,400 borrower experiment: stratified 70/30 split; train-only boundaries, smoothing and logistic fit. Report Brier score, ROC-AUC and log loss on test observations.

![Synthetic PD estimates](results/pd.svg)

[Metrics](results/metrics.json) · [Training buckets](results/train_buckets.csv) · [Holdout predictions](results/test_predictions.csv) · [Implementation](../quant_research/credit.py)

## Reference results (synthetic only)

On the 720-record artificial holdout, logistic AUC was 0.9071 and Brier 0.1164; DP/isotonic AUC was 0.8933 and Brier 0.1206. The base-rate Brier was 0.2291. Logistic outperformed segmentation on this generated dataset, consistent with its logistic data-generating process.

## Limits

Synthetic labels are generated from a decreasing logistic PD, favoring a logistic baseline. No real underwriting or empirical default validation. A public real panel must have documented default definitions, observation and performance windows and vintage dates; a random split cannot establish temporal stability. Real use also requires fairness, drift, calibration and governance checks. The optional CSV runner expects fico_score,default and performs a random split, suitable only for independent observations.

```bash
python run_research.py --credit borrowers.csv --output-root private-data/credit
```
