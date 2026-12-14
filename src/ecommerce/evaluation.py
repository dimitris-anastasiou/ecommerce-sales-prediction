"""Report held-out predictions, class-level errors and signed text features."""

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, mean_absolute_error

from .data import PRODUCT, RATING, RECOMMENDED, TEXT, group_folds, text_cohort
from .training import candidates, tune


def metrics(actual, predicted, labels: list[int]) -> dict:
    """
    Summarize errors with the same class order for every model.

    Args:
        actual: Held-out labels.
        predicted: Predictions aligned with the labels.
        labels: Ordered class identifiers.

    Returns:
        Aggregate and per-class metrics with actual classes on matrix rows.
    """
    # Count unpredicted classes as zero precision instead of suppressing them.
    report = classification_report(actual, predicted, labels=labels, output_dict=True, zero_division=0)
    result = {
        'accuracy': float(accuracy_score(actual, predicted)),
        'macro_f1': report['macro avg']['f1-score'],
        'classes': {str(label): report[str(label)] for label in labels},
        'confusion': confusion_matrix(actual, predicted, labels=labels).tolist(),
    }
    if len(labels) == 5:
        result['mae'] = float(mean_absolute_error(actual, predicted))
    return result


def top_terms(pipeline) -> dict:
    """
    Extract the strongest signed recommendation features.

    Args:
        pipeline: Fitted binary text classifier.

    Returns:
        Terms and weights ordered by strength for each class.
    """
    # Map the coefficient positions back to the fitted training vocabulary.
    words = pipeline['text'].get_feature_names_out()
    weights = pipeline['model'].coef_[0]
    order = np.argsort(weights)
    return {
        label: {str(words[i]): float(weights[i]) for i in indices}
        for label, indices in [('negative', order[:10]), ('positive', order[::-1][:10])]
    }


def evaluate(frame: pd.DataFrame) -> dict:
    """
    Compare text classifiers against training-majority predictions on unseen products.

    Args:
        frame: All validated reviews.

    Returns:
        Split statistics, training-only model choices and held-out measurements.
    """
    # Reserve the first outer fold for both tasks.
    cohort = text_cohort(frame)
    fitting, held_out = group_folds(cohort, 5)[0]
    train, test = cohort.iloc[fitting], cohort.iloc[held_out]
    results = {
        'rows': len(frame), 'empty_text': int(frame[TEXT].eq('').sum()), 'unique_text': len(cohort),
        'train_rows': len(train), 'test_rows': len(test),
        'train_products': train[PRODUCT].nunique(), 'test_products': test[PRODUCT].nunique(),
    }

    # Select the winner using only cross-validation scores before evaluating any test predictions.
    for target, labels in [(RECOMMENDED, [0, 1]), (RATING, [1, 2, 3, 4, 5])]:
        searches = {name: tune(train, target, model) for name, model in candidates(target).items()}
        winner = max(searches, key=lambda name: searches[name].best_score_)
        baseline = DummyClassifier(strategy='most_frequent').fit(train[[TEXT]], train[target])
        scores = {'Majority': metrics(test[target], baseline.predict(test[[TEXT]]), labels)}
        for name, search in searches.items():
            scores[name] = metrics(test[target], search.predict(test[TEXT]), labels)
            scores[name]['cv_macro_f1'] = float(search.best_score_)
            scores[name]['C'] = search.best_params_['model__C']
        results[target] = {'selected': winner, 'models': scores}
        if target == RECOMMENDED:
            results['terms'] = top_terms(searches[winner].best_estimator_)
    return results
