import warnings

import numpy as np
import pytest

from confidenceinterval import roc_auc_score
from confidenceinterval.delong import delong_roc_variance


@pytest.mark.parametrize('labels', [[0, 0, 1], [0, 1, 1]])
def test_auc_rejects_unestimable_delong_variance(labels):
    scores = np.linspace(0.1, 0.9, len(labels))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match='at least two positive and two negative'):
            roc_auc_score(labels, scores)
    assert not caught


@pytest.mark.parametrize('labels', [[0, 0, 1], [0, 1, 1]])
def test_weighted_variance_rejects_one_observation_in_either_class(labels):
    labels = np.array(labels)
    scores = np.linspace(0.1, 0.9, len(labels))
    weights = np.arange(1, len(labels) + 1, dtype=float)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(ValueError, match='at least two positive and two negative'):
            delong_roc_variance(labels, scores, sample_weight=weights)
    assert not caught


@pytest.mark.parametrize('weighted', [False, True])
def test_two_observations_per_class_keep_the_estimable_variance(weighted):
    labels = np.array([0, 1, 0, 1])
    scores = np.array([0.1, 0.2, 0.6, 0.8])
    weights = np.ones(4) if weighted else None
    auc, variance = delong_roc_variance(labels, scores, sample_weight=weights)
    # Pairwise positive-vs-negative wins are [[1, 0], [1, 1]].
    # Both row and column means have sample variance 1/8; each class has size 2.
    assert auc == 0.75
    assert variance == 0.125


def test_estimable_zero_variance_is_still_accepted():
    labels = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.2, 0.8, 0.9])
    assert roc_auc_score(labels, scores) == (1.0, (1.0, 1.0))
