# Methodology

This guide explains how the [analysis](../README.md) uses the [dataset](dataset.md) and how to interpret the [results](results.md). See [Architecture](architecture.md) for the implementation.


---



## Table of Contents

- [Product Holdout](#product-holdout)
- [Text Features](#text-features)
- [Model Selection](#model-selection)
- [Metrics](#metrics)
- [Review Profiles](#review-profiles)
- [Important Notes](#important-notes)


---



## Product Holdout

The prediction unit is a review of a product absent from training. Join title and body, lowercase and collapse whitespace. Drop empty and duplicate normalized inputs before assigning products to folds. Retain the original row indices.

Use `StratifiedGroupKFold` with shuffling, seed 42, product groups and approximate rating stratification. Reserve the first of five folds for both tasks. The other folds provide 18,405 training examples. An independent three-fold grouped split inside training selects hyperparameters. Products differ in review count, so the holdout contains 4,232 reviews rather than exactly one fifth.

Use only text as input. Neither rating, recommendation, age, feedback, identifiers nor cluster assignments enter the prediction matrix.


---



## Text Features

Each training fold learns a sparse TF-IDF vocabulary of up to 25,000 unigrams and bigrams. A term must occur in at least two training documents. For a term appearing $f>0$ times, term frequency is $1+\log f$. With $n$ training documents and document frequency $d$, the smoothed inverse document frequency is $1+\log((1+n)/(1+d))$. Multiply the two weights and normalize each nonzero row to unit Euclidean length.

Keep negations. For example, `not flattering` may carry a different signal than `flattering`. A signed linear coefficient describes a conditional association in this vocabulary.


---



## Model Selection

Compare each classifier at inverse regularization strengths `C = 0.5` and `C = 2.0`. Select by mean validation macro F1 within training, then refit on every training product. Report all candidates against the same untouched outer fold. The majority baseline always predicts the most frequent training class.

| Task | Candidates |
|---|---|
| Recommendation | Balanced linear SVM and logistic regression |
| Stars | Balanced multiclass linear SVM and ordinal logistic thresholds |

The ordinal estimator learns four binary decisions, one for each threshold $k$ from 1 through 4. Each predicts whether the rating exceeds $k$. Start at one star and add one for each consecutive positive decision, stopping at the first negative. This rule resolves inconsistent threshold votes. It does not impose a shared proportional-odds model.


---



## Metrics

Precision is the fraction of predictions for a class that are correct. Recall is the fraction of its observed examples recovered. F1 is their harmonic mean, with undefined values set to zero. Macro F1 weights classes equally. Accuracy weights each review equally. For stars, mean absolute error (MAE) averages the absolute difference between predicted and observed ratings.

A single split measures performance on these held-out products. It cannot quantify future drift, identify repeated reviewers or guarantee independence of paraphrased reviews.


---



## Review Profiles

Standardize age, stars and $\log(1+v)$ for helpful votes $v$ to zero mean and unit variance. Fit K-means in three dimensions for 2 through 6 groups with 10 initializations per seed. Compare seeds 42, 43 and 44 using the mean pairwise adjusted Rand index (ARI). A value of 1 indicates identical partitions up to label ordering.

Choose the highest mean silhouette on a fixed sample of 2,000 reviews from the seed-42 partition, breaking ties by ARI. Silhouette compares within-group distances with distances to the nearest other group. Higher values indicate clearer separation. PCA projects the selected partition for display only.


---



> ## IMPORTANT NOTES
>
> Clustering describes all reviews, including those without text. It is separate from predictive evaluation. A high stability score across seeds does not establish that profiles generalize to another retailer.
