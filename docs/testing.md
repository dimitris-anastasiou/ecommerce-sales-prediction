# Testing

Verify the [package](../README.md) and its [architecture](architecture.md) using synthetic reviews. See [Usage](usage.md) for the full-data run.


---



## Table of Contents

- [Setup](#setup)
- [Automated Tests](#automated-tests)
- [Test Selection](#test-selection)
- [Coverage](#coverage)
- [Important Notes](#important-notes)


---



## Setup

From the checkout root in Bash with uv installed, install the locked dependencies including pytest, pytest-cov, Ruff, mypy and the notebook kernel.

```bash
uv sync --locked --python 3.12
```


---



## Automated Tests

| File | Checks |
|---|---|
| [test_data.py](../tests/unit/test_data.py) | Schema failures, index alignment, duplicate text and product boundaries |
| [test_models.py](../tests/unit/test_models.py) | Thresholds, vocabulary isolation, sparse features, scaling and metrics |
| [test_analysis.py](../tests/integration/test_analysis.py) | CLI arguments, fitting, selection, cluster counts, JSON and PNG decoding |

From the repository root after setup, run the suite and static checks. The [fixture](../tests/conftest.py) writes synthetic reviews to a temporary directory.

```bash
uv run --locked pytest
uv run --locked ruff check .
uv run --locked mypy src
```


---



## Test Selection

From the same directory after setup, select a level or a single test, or collect without execution.

```bash
uv run --locked pytest tests/unit
uv run --locked pytest tests/integration
uv run --locked pytest tests/unit/test_data.py::test_group_boundaries
uv run --locked pytest --collect-only -q
```

An empty selection exits with status `5`. Pytest reports skipped cases separately.


---



## Coverage

From the same directory after setup, generate fresh terminal and HTML reports with the [configured](../pyproject.toml) branch counters.

```bash
uv run --locked pytest --cov=ecommerce --cov-report=term-missing --cov-report=html
```

On a graphical workstation, open the generated report from the repository root.

```bash
uv run --locked python -m webbrowser -t "file://$PWD/htmlcov/index.html"
```

The production filter measures `src/ecommerce/`. It excludes tests, fixtures, notebook checks and generated reports. The [CI workflow](../.github/workflows/checks.yml) enforces the [Makefile](../Makefile) coverage threshold and executes the notebooks using local kernels.


---



> ## IMPORTANT NOTES
>
> A successful synthetic run verifies software behavior. Assess model quality separately using the [held-out results](results.md).
