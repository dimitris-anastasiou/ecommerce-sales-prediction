"""Fit sparse text models with grouped cross-validation on training products."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.utils.validation import check_is_fitted

from .data import RATING, SEED, TEXT, group_folds


class OrdinalRating(ClassifierMixin, BaseEstimator):
    """Predict stars by counting consecutive thresholds passed from one to four."""

    def __init__(self, C: float = 1.0):
        """
        Configure the shared logistic regularization strength.

        Args:
            C: Inverse regularization strength for each binary classifier.
        """
        # Keep constructor parameters unchanged for scikit-learn cloning.
        self.C = C


    def fit(self, X, y):
        """
        Learn four binary questions of the form 'is the rating above k?'.

        Args:
            X: Sparse feature matrix.
            y: Ratings from one to five.

        Returns:
            The fitted estimator.
        """
        # Use constant predictors for thresholds with only one observed outcome.
        self.classes_ = np.arange(1, 6)
        self.models_ = []
        for threshold in self.classes_[:-1]:
            above = np.asarray(y) > threshold
            classifier = LogisticRegression(C=self.C, solver='liblinear', random_state=SEED)
            if above.min() == above.max():
                classifier = DummyClassifier(strategy='most_frequent')
            self.models_.append(classifier.fit(X, above))
        return self


    def predict(self, X) -> np.ndarray:
        """
        Count the initial run of positive threshold predictions.

        Args:
            X: Sparse feature matrix using the fitted vocabulary.

        Returns:
            Integer star predictions between one and five.
        """
        # Stop at the first failed threshold even if a higher model votes yes.
        check_is_fitted(self, 'models_')
        decisions = np.column_stack([model.predict(X) for model in self.models_])
        return 1 + np.cumprod(decisions, axis=1).sum(axis=1)


def candidates(target: str) -> dict:
    """
    Choose complementary linear models for each task.

    Args:
        target: Rating or recommendation column name.

    Returns:
        Unfitted estimators keyed by model name.
    """
    # Balance the SVM loss to represent minority classes in both tasks.
    models = {'Linear SVM': LinearSVC(class_weight='balanced', random_state=SEED, max_iter=5000)}
    if target == RATING:
        models['Ordinal logistic'] = OrdinalRating()
    else:
        models['Logistic regression'] = LogisticRegression(solver='liblinear', random_state=SEED)
    return models


def tune(train: pd.DataFrame, target: str, estimator) -> GridSearchCV:
    """
    Select regularization by three-fold macro F1 with a fold-local vocabulary.

    Args:
        train: Training reviews only.
        target: Label column.
        estimator: Classifier exposing C.

    Returns:
        Search results with the winning pipeline refitted on all training rows.
    """
    # Keep both unigrams and bigrams sparse throughout fitting and prediction.
    pipeline = Pipeline([
        ('text', TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=25000, sublinear_tf=True)),
        ('model', estimator),
    ])

    # Reuse the same product partitions across classifiers and parameter values.
    search = GridSearchCV(
        pipeline, {'model__C': [0.5, 2.0]}, cv=group_folds(train, 3), scoring='f1_macro', error_score='raise'
    )
    return search.fit(train[TEXT], train[target])
