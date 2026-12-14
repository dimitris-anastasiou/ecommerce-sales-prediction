# Usage

Complete [installation](../README.md#installation) first. Run the commands below in Bash from the repository root. See [Architecture](architecture.md), [Testing](testing.md) and [Results](results.md).


---



## Table of Contents

- [Run the Analysis](#run-the-analysis)
- [Notebooks](#notebooks)
- [Important Notes](#important-notes)


---



## Run the Analysis

Use Python 3.12 through uv. The default command refits all classifiers and clustering candidates on CPU and replaces the reports.

```bash
uv run --locked review-analysis
```

Use an alternative destination to preserve the bundled report. Custom inputs must follow the [dataset schema](dataset.md#fields) and contain enough distinct products, text, labels and profiles for grouped fitting and clustering.

```bash
uv run --locked review-analysis --data "data/raw/Womens Clothing E-Commerce Reviews.csv" --output /tmp/review-results
```

| Option | Default | Meaning |
|---|---|---|
| `--data` | `data/raw/Womens Clothing E-Commerce Reviews.csv` | UTF-8 review data |
| `--output` | `reports` | Directory for `metrics.json` and `figures/` |

A successful run writes model settings, per-class precision, recall, F1, support, confusion counts, term weights and cluster profiles to JSON. The three PNGs show ratings, classification errors and the cluster projection.


---



## Notebooks

Open each notebook in an editor using the project’s `.venv` kernel, or execute all four from the repository root after installation. They read the checked-in data and `reports` paths.

```bash
uv run --locked python notebooks/check.py
```

| Notebook | Question |
|---|---|
| [Exploration](../notebooks/01_exploratory_analysis.ipynb) | How complete and balanced are the reviews? |
| [Text](../notebooks/02_text_analysis.ipynb) | Which phrases carry strong weights? |
| [Segmentation](../notebooks/03_segmentation.ipynb) | How stable are the profiles? |
| [Evaluation](../notebooks/04_model_evaluation.ipynb) | Which labels are hardest to recover? |

The runner starts a separate local kernel per file and prints a success line when all its cells finish. It leaves notebook outputs in memory.


---



> ## IMPORTANT NOTES
>
> Notebook execution validates the saved reports and analysis cells. Run the CLI separately to rebuild measurements from scratch.
