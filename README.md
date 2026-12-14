# E-commerce Review Analytics

Can a clothing review tell us whether its author recommended the product? This project uses the title and review text to predict a recommendation and a one-to-five-star rating for products excluded from training.

- **Recommendation prediction.** A balanced linear SVM identified 621 of 763 negative reviews on the held-out products.
- **Rating prediction.** The ordinal model missed by 0.37 stars on average, but rarely identified one-star reviews.
- **Review profiles.** K-means groups reviews by reviewer age, stars and helpful votes. The analysis compares separation and stability across five candidate cluster counts.

![Held-out classification errors by observed class](reports/figures/confusion.png)

| Document | Contents |
|---|---|
| [Dataset](docs/dataset.md) | Source, fields, exclusions and reuse |
| [Methodology](docs/methodology.md) | Grouped evaluation, text models and clustering |
| [Results](docs/results.md) | Model comparisons, class errors and review profiles |
| [Usage](docs/usage.md) | Commands, notebooks and output files |
| [Architecture](docs/architecture.md) | Package responsibilities and data flow |
| [Testing](docs/testing.md) | Offline tests, coverage and CI |


---



## Table of Contents

- [Installation](#installation)
- [Usage](#usage)
- [Important Notes](#important-notes)


---



## Installation

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and Git. From the parent directory for the checkout, run the following in Bash.

```bash
git clone --branch dev https://github.com/dimitris-anastasiou/ecommerce-sales-prediction.git
cd ecommerce-sales-prediction
uv sync --locked --python 3.12
```

The repository includes the data and a [saved report](reports/metrics.json). The analysis needs no external model or corpus downloads.


---



## Usage

From the repository root after installation, regenerate the metrics and figures.

```bash
uv run --locked review-analysis
```

Compare the [results](docs/results.md) or explore the [notebooks](docs/usage.md#notebooks). See [Testing](docs/testing.md) for a quick check on synthetic inputs.


---



> ## IMPORTANT NOTES
>
> The historical repository URL refers to sales prediction. The data contains reviews without transaction dates, revenue or customer IDs. It cannot support sales forecasting or tracking individual customers.
