# Results

These measurements come from the [saved run](../reports/metrics.json) on the [bundled data](dataset.md). See [Methodology](methodology.md) for selection rules and [Usage](usage.md) to reproduce them. Return to the [README](../README.md).


---



## Table of Contents

- [Class Balance](#class-balance)
- [Product Holdout](#product-holdout)
- [Language Signals](#language-signals)
- [Review Profiles](#review-profiles)
- [Important Notes](#important-notes)


---



## Class Balance

Five-star reviews account for 55.9% of the data and 82.2% of reviews recommend the product. The recommendation rate jumps from 41.4% at three stars to 96.7% at four stars. Neither prediction task receives the other label as input.

![Review counts and recommendation share by star rating](../reports/figures/ratings.png)


---



## Product Holdout

Training used 945 products. The test set contains 4,232 reviews of 232 other products. Bold rows won on training-fold macro F1. Higher accuracy and macro F1 are better. Lower MAE is better.

| Task | Model | C | Validation macro F1 | Test accuracy | Test macro F1 | MAE in stars |
|---|---|---:|---:|---:|---:|---:|
| Recommendation | Majority | — | — | 81.97% | 0.4505 | — |
| Recommendation | Logistic regression | 2 | 0.8130 | 90.88% | 0.8280 | — |
| Recommendation | **Linear SVM** | 0.5 | 0.8541 | 90.57% | 0.8492 | — |
| Rating | Majority | — | — | 55.72% | 0.1431 | 0.8013 |
| Rating | Ordinal logistic | 2 | 0.4104 | 67.77% | 0.4421 | 0.3743 |
| Rating | **Linear SVM** | 0.5 | 0.4685 | 65.88% | 0.4690 | 0.4227 |

The recommendation SVM found 621 of 763 negative reviews (81.4% recall). Logistic regression found 473. The trade-off is 257 positive reviews flagged as negative by the SVM versus 96 by logistic regression.

For stars, the ordinal model made smaller errors on average but recognized just 5 of 150 one-star reviews. The SVM recognized 41. Even the stronger minority-class model missed most one-star cases.

![Observed versus predicted counts and row percentages](../reports/figures/confusion.png)


---



## Language Signals

The recommendation SVM assigns positive weight to `love` (+2.74) and negative weight to `to love` (−2.81). Other negative signals include `disappointed` and `not flattering`. These weights describe the fitted decision function. Individual phrases cannot determine a prediction in isolation.


---



## Review Profiles

Five clusters scored 0.337 on silhouette, just ahead of four at 0.334. Four clusters were more stable across seeds (mean ARI 0.9998 versus 0.8337). Treat the five-profile solution as exploratory.

| Profile | Reviews | Mean age in years | Mean stars | Mean helpful votes | Recommending |
|---|---:|---:|---:|---:|---:|
| 0 | 8,885 | 35.3 | 4.72 | 0.40 | 99.1% |
| 1 | 3,171 | 39.6 | 2.37 | 0.47 | 24.3% |
| 2 | 5,344 | 58.3 | 4.64 | 0.82 | 96.3% |
| 3 | 4,258 | 43.0 | 4.71 | 8.14 | 98.6% |
| 4 | 1,828 | 44.3 | 2.32 | 8.47 | 21.7% |

Profiles 3 and 4 both receive about eight helpful votes on average, despite sharply different star ratings. Recommendation share describes each profile after fitting.

![PCA projection and cluster diagnostics](../reports/figures/clusters.png)


---



> ## IMPORTANT NOTES
>
> The held-out numbers describe one split. The plots and tables refer to the bundled CSV. Replacing it requires a fresh run and a new interpretation.
