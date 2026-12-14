"""Render descriptive, classification and clustering figures without a display."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from .data import RATING, RECOMMENDED, SEED

INK = '#152e46'
TEAL = '#087f79'
CORAL = '#cb5239'
PALETTE = [TEAL, CORAL, '#6454a5', '#c38814', '#2075af', '#953665']


def overview(frame: pd.DataFrame, path: Path) -> None:
    """
    Compare star counts and recommendation rates across all reviews.

    Args:
        frame: Validated review table.
        path: Destination PNG.
    """
    # Use separate axes so the rare ratings remain visible.
    grouped = frame.groupby(RATING)[RECOMMENDED]
    figure = Figure(figsize=(10, 3.8), layout='constrained')
    counts, rates = figure.subplots(1, 2)
    for axis, values, title, color in [
        (counts, grouped.size(), 'Reviews by star rating', INK),
        (rates, grouped.mean(), 'Share recommending by rating', TEAL),
    ]:
        bars = axis.bar(values.index, values, color=color, width=0.68)
        axis.set_title(title, loc='left', color=INK, weight='bold', pad=14)
        axis.set_xlabel('Stars')
        axis.set_xticks(values.index)
        axis.spines[['top', 'right', 'left']].set_visible(False)
        axis.margins(y=0.16)
        axis.bar_label(bars, fmt='{:,.0f}' if axis is counts else '{:.1%}', padding=3)
    rates.yaxis.set_major_formatter(PercentFormatter(1))
    figure.savefig(path, dpi=150)


def confusion(results: dict, path: Path) -> None:
    """
    Plot row-normalized errors with raw counts for the selected classifiers.

    Args:
        results: Held-out task metrics.
        path: Destination PNG.
    """
    # Normalize within each true class so frequent labels do not dominate the colors.
    figure = Figure(figsize=(10, 4.6), layout='constrained')
    for axis, target, names in zip(figure.subplots(1, 2), [RECOMMENDED, RATING], [['No', 'Yes'], list('12345')]):
        task = results[target]
        matrix = np.asarray(task['models'][task['selected']]['confusion'])
        shares = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
        axis.imshow(shares, cmap='Blues', vmin=0, vmax=1)
        axis.set_xticks(range(len(names)), names)
        axis.set_yticks(range(len(names)), names)
        axis.set_xlabel('Predicted')
        axis.set_ylabel('Observed')
        title = 'Recommendation' if target == RECOMMENDED else 'Stars'
        axis.set_title(f'{title}  /  {task["selected"]}', color=INK, weight='bold', pad=12)

        # Pair counts with percentages so small classes can be interpreted in context.
        for (row, column), share in np.ndenumerate(shares):
            axis.text(column, row, f'{matrix[row, column]:,}\n{share:.1%}', ha='center', va='center',
                      color='white' if share > 0.5 else INK, fontsize=9)
    figure.savefig(path, dpi=150)


def clusters(summary: dict, points: np.ndarray, labels: np.ndarray, path: Path) -> None:
    """
    Show projected review profiles beside the cluster selection diagnostics.

    Args:
        summary: Candidate scores and explained variance.
        points: Principal coordinates for every review.
        labels: Cluster assignment in input order.
        path: Destination PNG.
    """
    # Shuffle drawing order to avoid hiding a small profile beneath a large one.
    figure = Figure(figsize=(10, 4), layout='constrained')
    scatter, table = figure.subplots(1, 2)
    order = np.random.default_rng(SEED).permutation(len(labels))
    scatter.scatter(*points[order].T, c=np.array(PALETTE)[labels[order]], alpha=0.45, s=8, linewidths=0)
    for cluster in range(summary['selected']):
        scatter.scatter([], [], color=PALETTE[cluster], label=str(cluster))
    scatter.legend(loc='lower left', ncol=3, title='Profile', fontsize=8, columnspacing=0.5, handletextpad=0.1)
    x, y = summary['explained_variance']
    scatter.set(xlabel=f'PC 1 ({x:.1%})', ylabel=f'PC 2 ({y:.1%})')
    scatter.set_title('Review profiles in two dimensions', color=INK, weight='bold', pad=14)

    # Place separation and stability side by side without implying a shared scale.
    table.axis('off')
    table.set_title('Choosing the number of profiles', color=INK, weight='bold', pad=14)
    rows = [[r['k'], f'{r["silhouette"]:.3f}', f'{r["stability"]:.3f}'] for r in summary['scores']]
    grid = table.table(cellText=rows, colLabels=['Count', 'Silhouette', 'Mean ARI'], cellLoc='center',
                       bbox=[0.05, 0.08, 0.90, 0.86])
    for (row, _), cell in grid.get_celld().items():
        cell.set_edgecolor('white')
        cell.set_facecolor(INK if row == 0 else TEAL if rows[row - 1][0] == summary['selected'] else '#edf3f6')
        cell.get_text().set_color('white' if row == 0 or rows[row - 1][0] == summary['selected'] else INK)
    figure.savefig(path, dpi=150)
