"""Run the complete review analysis and save reproducible reports."""

import argparse
import json
from pathlib import Path

from threadpoolctl import threadpool_limits

from . import visualization
from .clustering import segment
from .data import DATA, load_reviews
from .evaluation import evaluate


def run(data: Path, output: Path) -> None:
    """
    Fit both supervised tasks and the independent exploratory clustering.

    Args:
        data: Source review CSV.
        output: Directory for JSON measurements and PNG figures.
    """
    # Bound numerical threads for repeatable reductions and modest CPU usage.
    frame = load_reviews(data)
    with threadpool_limits(limits=1):
        results = evaluate(frame)
        summary, coordinates, labels = segment(frame)
    results['clusters'] = summary

    # Write every figure from the same run as the numerical report.
    figures = output / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    visualization.overview(frame, figures / 'ratings.png')
    visualization.confusion(results, figures / 'confusion.png')
    visualization.clusters(summary, coordinates, labels, figures / 'clusters.png')
    (output / 'metrics.json').write_text(json.dumps(results, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def main() -> None:
    """
    Parse paths and run the analysis from the current working directory.
    """
    # Keep source data separate from generated outputs.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DATA)
    parser.add_argument('--output', type=Path, default=Path('reports'))
    args = parser.parse_args()
    run(args.data, args.output)
    print(f'Results written to {args.output}')
