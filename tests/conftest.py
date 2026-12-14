"""Generate a small balanced dataset for offline model and reporting checks."""

import pandas as pd
import pytest

from ecommerce.data import FEEDBACK, PRODUCT, RATING, RECOMMENDED


@pytest.fixture
def reviews_csv(tmp_path):
    """
    Create distinct reviews for each rating of every synthetic product.

    Args:
        tmp_path: Temporary test directory.

    Returns:
        Path to a valid review CSV.
    """
    # Give every product all five classes to exercise grouped cross-validation.
    rows = []
    for product in range(20):
        for stars in range(1, 6):
            rows.append({
                PRODUCT: product, RATING: stars, RECOMMENDED: int(stars >= 4),
                'Age': 23 + product, FEEDBACK: product % 4, 'Title': None,
                'Review Text': f'Item{product} quality{stars} ' + ('nice' if stars >= 4 else 'disappointing'),
            })
    path = tmp_path / 'reviews.csv'
    pd.DataFrame(rows).to_csv(path, index=False)
    return path
