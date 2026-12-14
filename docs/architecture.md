# Architecture

Follow the [review analytics](../README.md) data flow from validation to reporting. See [Usage](usage.md), [Methodology](methodology.md) and [Testing](testing.md).


---



## Table of Contents

- [Python Package](#python-package)
- [Data Flow](#data-flow)
- [Important Notes](#important-notes)


---



## Python Package

| Module | Responsibility |
|---|---|
| [analysis](../src/ecommerce/analysis.py) | Parse arguments, bound numerical threads and orchestrate the run |
| [data](../src/ecommerce/data.py) | Validate rows, construct text and generate grouped folds |
| [training](../src/ecommerce/training.py) | Define classifiers, ordinal thresholds and fold-local pipelines |
| [evaluation](../src/ecommerce/evaluation.py) | Select models and calculate test metrics, confusion matrices and text weights |
| [clustering](../src/ecommerce/clustering.py) | Standardize descriptors, compare partitions and project coordinates |
| [visualization](../src/ecommerce/visualization.py) | Render figures without a graphical display |


---



## Data Flow

The entry point loads the [original CSV](dataset.md) once. The text path selects distinct, nonempty reviews and preserves the source index. Fold indices are positions within each current subset and are applied with `iloc`. The pipeline accepts a single text series, so a metadata column cannot enter the feature matrix by accident.

The descriptive path uses all rows. It returns cluster labels in input order and never supplies a feature to a classifier. The reporting step combines both paths in [metrics.json](../reports/metrics.json). The notebooks explore source rows and summarize saved measurements without repeating the parameter search.


---



> ## IMPORTANT NOTES
>
> The CLI produces evaluation reports. It does not persist model weights, serve predictions or forecast purchases.
