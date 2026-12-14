"""Run the complete offline analysis through the CLI entry function."""

import json
import sys

import matplotlib.image as image

from ecommerce.analysis import main
from ecommerce.data import RATING, RECOMMENDED


def test_analysis(reviews_csv, tmp_path, monkeypatch):
    """
    Verify fitted models, clustering diagnostics and rendered figures.

    Args:
        reviews_csv: Synthetic input with repeated products.
        tmp_path: Empty destination for reports.
        monkeypatch: Isolated CLI arguments.
    """
    # Exercise the same argument handling used by the installed console command.
    output = tmp_path / 'reports'
    monkeypatch.setattr(sys, 'argv', ['review-analysis', '--data', str(reviews_csv), '--output', str(output)])
    main()
    results = json.loads((output / 'metrics.json').read_text())

    # Check that every prediction belongs to the reserved test partition.
    assert results['train_rows'] + results['test_rows'] == results['rows'] == 100
    for target in [RECOMMENDED, RATING]:
        task = results[target]
        winner = task['models'][task['selected']]
        assert winner['cv_macro_f1'] == max(item.get('cv_macro_f1', -1) for item in task['models'].values())
        assert winner['macro_f1'] > task['models']['Majority']['macro_f1']
        assert sum(map(sum, winner['confusion'])) == results['test_rows']

    # Account for every review and decode each generated image.
    summary = results['clusters']
    assert sum(row['reviews'] for row in summary['profiles']) == 100
    assert len(summary['profiles']) == summary['selected']
    assert len(summary['scores']) == 5
    for name in ['ratings', 'confusion', 'clusters']:
        assert image.imread(output / 'figures' / f'{name}.png').std() > 0.05
