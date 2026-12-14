"""Check data quality, cohort construction and protection against leakage."""

import pandas as pd
import pytest

from ecommerce.data import PRODUCT, TEXT, group_folds, load_reviews, text_cohort


@pytest.mark.parametrize('column, value', [('Rating', 6), ('Recommended IND', 2), ('Age', 1.5), ('Clothing ID', -1)])
def test_invalid_record(reviews_csv, column, value):
    """
    Reject malformed labels, identifiers and numeric descriptors.

    Args:
        reviews_csv: Valid fixture to modify.
        column: Field under test.
        value: Invalid entry.
    """
    # Replace one complete column to avoid implicit type coercion.
    frame = pd.read_csv(reviews_csv)
    frame[column] = value
    frame.to_csv(reviews_csv, index=False)
    with pytest.raises(ValueError, match=column):
        load_reviews(reviews_csv)


def test_missing_columns(tmp_path):
    """
    Identify missing fields before attempting text preprocessing.

    Args:
        tmp_path: Temporary input directory.
    """
    # Supply a CSV with only the target.
    path = tmp_path / 'incomplete.csv'
    path.write_text('Rating\n4\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Review Text'):
        load_reviews(path)


def test_cohort_alignment(reviews_csv):
    """
    Remove blank and repeated text without shifting rows or changing the source.

    Args:
        reviews_csv: Fixture with a known row order.
    """
    # Make a title-only review, a blank review and a case-insensitive duplicate.
    frame = pd.read_csv(reviews_csv)
    frame['Title'] = ''
    frame.loc[0, 'Title'] = '  Good   fit '
    frame.loc[[0, 1], 'Review Text'] = ''
    frame.loc[5, 'Review Text'] = 'GOOD FIT'
    frame.to_csv(reviews_csv, index=False)
    raw = load_reviews(reviews_csv)
    cohort = text_cohort(raw)

    # Verify the original labels still correspond to the surviving text.
    assert len(raw) == 100
    assert len(cohort) == 98
    assert cohort.loc[0, TEXT] == 'good fit'
    assert 1 not in cohort.index and 5 not in cohort.index
    assert cohort.loc[6, TEXT] == 'item1 quality2 disappointing'
    assert cohort.loc[6, 'Rating'] == 2


def test_group_boundaries(reviews_csv):
    """
    Prevent products or normalized reviews from crossing validation boundaries.

    Args:
        reviews_csv: Multi-product fixture.
    """
    # Inspect the outer holdout and inner folds independently.
    frame = text_cohort(load_reviews(reviews_csv))
    train, test = group_folds(frame, 5)[0]
    assert set(frame.iloc[train][PRODUCT]).isdisjoint(frame.iloc[test][PRODUCT])
    fitting = frame.iloc[train]
    for left, right in group_folds(fitting, 3):
        for column in [PRODUCT, TEXT]:
            assert set(fitting.iloc[left][column]).isdisjoint(fitting.iloc[right][column])

    # Reject too few products instead of silently moving to a row split.
    with pytest.raises(ValueError, match='products'):
        group_folds(frame, 21)
