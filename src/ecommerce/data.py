"""Read review records and define a single product-disjoint evaluation cohort."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

DATA = Path('data/raw/Womens Clothing E-Commerce Reviews.csv')
SEED = 42
PRODUCT = 'Clothing ID'
RECOMMENDED = 'Recommended IND'
RATING = 'Rating'
FEEDBACK = 'Positive Feedback Count'
TEXT = 'text'
LIMITS = {PRODUCT: (0, None), RECOMMENDED: (0, 1), RATING: (1, 5), 'Age': (1, None), FEEDBACK: (0, None)}


def load_reviews(path: Path = DATA) -> pd.DataFrame:
    """
    Validate review records and combine optional title and body text.

    Args:
        path: CSV containing the original clothing review columns.

    Returns:
        All rows in source order with a normalized text column.
    """
    # Discard only the exported CSV index, retaining the clothing identifier as a group key.
    frame = pd.read_csv(path).drop(columns='Unnamed: 0', errors='ignore')
    missing = (set(LIMITS) | {'Title', 'Review Text'}) - set(frame)
    if missing or frame.empty:
        raise ValueError(f'Expected nonempty reviews with required columns. Missing: {sorted(missing)}')

    # Reject invalid counts and labels before splitting the dataset.
    for name, (low, high) in LIMITS.items():
        values = pd.to_numeric(frame[name], errors='coerce')
        if (values % 1 != 0).any() or (values < low).any() or (high is not None and (values > high).any()):
            raise ValueError(f'Invalid values in {name}')
        frame[name] = values.astype(int)

    # Normalize whitespace and case without learning a vocabulary from other rows.
    title = frame['Title'].fillna('').astype(str)
    body = frame['Review Text'].fillna('').astype(str)
    frame[TEXT] = (title + ' ' + body).str.lower().str.replace(r'\s+', ' ', regex=True).str.strip()
    return frame


def text_cohort(frame: pd.DataFrame) -> pd.DataFrame:
    """
    Select one example per nonempty normalized text.

    Args:
        frame: Validated review rows.

    Returns:
        The first occurrence of each distinct text with original indices.
    """
    # Prevent identical inputs appearing on both sides of a product split.
    return frame.loc[frame[TEXT].ne('')].drop_duplicates(TEXT)


def group_folds(frame: pd.DataFrame, count: int) -> list:
    """
    Generate deterministic positional indices for product-disjoint folds.

    Args:
        frame: Labeled examples in evaluation order.
        count: Number of folds.

    Returns:
        Training and validation positions approximately stratified by rating.
    """
    # Group all reviews of an item together, including those with different ratings.
    if frame[PRODUCT].nunique() < count:
        raise ValueError('Too few distinct products for grouped validation')
    splitter = StratifiedGroupKFold(n_splits=count, shuffle=True, random_state=SEED)
    return list(splitter.split(frame, frame[RATING], groups=frame[PRODUCT]))
