"""Exercise estimator contracts, feature scaling and evaluation metrics."""

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from ecommerce.clustering import review_features
from ecommerce.data import PRODUCT, RECOMMENDED, TEXT, load_reviews
from ecommerce.evaluation import metrics
from ecommerce.training import OrdinalRating, candidates, tune


def test_ordinal_thresholds():
    """
    Check the unfitted guard and constant thresholds for a single star class.
    """
    # A three-star training set must pass exactly two thresholds.
    estimator = OrdinalRating()
    features = np.ones((4, 2))
    with pytest.raises(NotFittedError):
        estimator.predict(features)
    estimator.fit(features, [3] * 4)
    np.testing.assert_array_equal(estimator.predict(features), [3] * 4)


def test_no_held_out_terms(reviews_csv):
    """
    Keep held-out products and target columns out of the sparse vocabulary.

    Args:
        reviews_csv: Input with one unique word per item.
    """
    # Hold back a product with a known token and inspect the fitted vectorizer.
    frame = load_reviews(reviews_csv)
    training = frame[frame[PRODUCT] != 19]
    model = candidates(RECOMMENDED)['Linear SVM']
    search = tune(training, RECOMMENDED, model)
    encoder = search.best_estimator_['text']
    assert 'item19' not in encoder.vocabulary_
    assert 'item18' in encoder.vocabulary_
    assert encoder.transform(training[TEXT]).format == 'csr'


def test_features(reviews_csv):
    """
    Check the three standardized clustering features.

    Args:
        reviews_csv: Complete review fixture.
    """
    # Confirm numerical scale and independence from product codes.
    frame = load_reviews(reviews_csv)
    features = review_features(frame)
    np.testing.assert_allclose(features.mean(axis=0), np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(features.std(axis=0), np.ones(3))
    frame[PRODUCT] = 0
    np.testing.assert_array_equal(features, review_features(frame))


def test_metrics():
    """
    Keep missing predictions in macro F1 and preserve star distances.
    """
    # A majority classifier misses the only negative review.
    scores = metrics([0, 1, 1], [1, 1, 1], [0, 1])
    assert scores['macro_f1'] == pytest.approx(0.4)
    assert scores['confusion'] == [[0, 1], [0, 2]]
    assert metrics([1, 5], [5, 5], [1, 2, 3, 4, 5])['mae'] == 2
