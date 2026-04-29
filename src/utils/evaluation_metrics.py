# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Evaluation metrics and utilities for WSTL (Weighted Signal Temporal Logic) formulas
and robustness values.

This module provides functions for evaluating the performance of WSTL formulas
against preference data, including agreement calculations and finding the best sample
with respect to agreement values.

It supports both logarithmic and traditional robustness evaluation methods.

Functions:
    get_accuracy: Calculate agreement between robustness values and preference data.
    find_best_sample: Find optimal weights through sampling and agreement evaluation.

Example:
    >>> agreement = em.get_accuracy(robustness, preference_data)
    >>> best_weights = em.find_best_sample(formula, signals, preferences)

Author: Ruya Karagulle
Date: August 2025
"""
import numpy as np

from utils.errors import Validator as wgValidator
from utils.logging_config import get_logger

logger = get_logger(__name__)


def get_accuracy(
    robustness: np.ndarray,
    preference_data: list[tuple[int, int, int]],
    threshold: float = 0.01,
    eval_type: str = "log",
) -> np.ndarray:
    """
    Calculate the agreement between the robustness values and the preference data.

    Computes the percentage agreement between robustness values and preference
    comparisons. Supports both logarithmic and traditional evaluation methods.

    The traditional agreement is based on: robustness[i1] - robustness[i2] >= threshold,
    The log agreement is based on: log(robustness[i1]) - log(robustness[i2]) >= threshold

    Both comparisons use a tolerance of 1e-6 (Gurobi's feasibility tolerance).

    Args:
        robustness: Robustness values for each signal with shape (n_signals, n_samples).
        preference_data: List of tuples (index1, index2, label) for pairwise comparisons.
        Label 0 means index1 is preferred, label 1 means index2 is preferred.
        threshold: Threshold value for preference satisfaction. Defaults to 0.01.
        eval_type: Type of evaluation, either 'log' or 'traditional'. Defaults to 'log'.

    Returns:
        The agreement percentage between the robustness values and the preference data,
        shape (n_samples,).

    Raises:
        AssertionError: If robustness is not a 2D array,
            and if robustness shape did not match with the preference data shape.
        ValueError: If evaluation_type is not 'log' or 'traditional'.

    Example:
        >>> robustness = np.array([[1.0, 2.0], [0.5, 1.5]])
        >>> preferences = [(0, 1, 0)]  # Signal 0 preferred over signal 1
        >>> agreement = get_accuracy(robustness, preferences)
        >>> print(agreement)
        [1. 1.]
    """
    assert robustness.ndim == 2, "Robustness should be a 2D array."
    wgValidator._validate_preference_data(preference_data)

    agreement = np.zeros(robustness.shape[1])
    for index1, index2, label in preference_data:
        if eval_type == "log":
            r1 = np.sign(robustness[index1]) * np.log(np.abs(robustness[index1]) + 1e-6)
            r2 = np.sign(robustness[index2]) * np.log(np.abs(robustness[index2]) + 1e-6)
            if label == 0:
                agr = r1 - r2 >= threshold - 1e-6
            elif label == 1:
                agr = r2 - r1 >= threshold - 1e-6
        elif eval_type == "traditional":
            if label == 0:
                agr = (robustness[index1] - robustness[index2]) >= threshold - 1e-6
            elif label == 1:
                agr = (robustness[index2] - robustness[index1]) >= threshold - 1e-6
        else:
            raise ValueError(f"Unknown evaluation type: {eval_type}")
        agreement += agr.astype(int)

    return agreement / len(preference_data)


def find_best_sample(
    formula,
    signals: tuple,
    preference_data: list,
    no_samples: int = 10000,
    w_range: list = [np.exp(-2), np.exp(2)],
) -> dict:
    """
    Find the best weights in terms of agreement based on the formula phi, signals,
    and preference data.

    Generates random weight samples within the specified range, evaluates each
    sample's agreement with preference data, and returns the weights that achieve
    the highest agreement score.

    Args:
        formula: The WSTL formula to evaluate.
        signals: The set of signals to evaluate, either as tuple or Signal.
        preference_data: List of preference comparisons for evaluation.
        no_samples: Number of samples to generate. Defaults to 10000.
        w_range: Range of weights to sample. Defaults to [np.exp(-2), np.exp(2)].

    Returns:
        Dictionary containing the best weights found, with keys corresponding to
        weight names in the formula and values as numpy arrays

    Raises:
        AttributeError: If phi doesn't have required methods (set_weights, robustness).
        ValueError: If signals or preference_data are empty or malformed.

    Example:
        >>> import numpy as np
        >>> import wstlgp as wgp
        >>> from wstlgp import Signal
        >>> x = Signal('x', np.random.rand(2, 15))
        >>> signals = (x, x)
        >>> formula = wgp.And(wgp.GreaterThan(x, 0), wgp.LessThan(x, 1))
        >>> preferences = [(0, 1, 0)]  # Signal 0 preferred over signal 1
        >>> weights = find_best_sample(formula, signals, preferences, no_samples=1000)
    """
    wgValidator._validate_preference_data(preference_data)

    # sample no_samples weights in weight range
    formula.set_weights(signals, w_range=w_range, no_samples=no_samples, random=True)

    # compute robustness
    robustness = formula.robustness(signals)

    # compute the accuracy of each sample
    accuracy = get_accuracy(robustness, preference_data)

    # get the argmax, this is your best sample
    id_best = np.argmax(accuracy)

    logger.info(f"Best sample index: {id_best} with accuracy {accuracy[id_best]}")
    logger.info(f"Robustness values for the best sample: {robustness[:, id_best]}")

    weights = {}
    for key in formula.weights.keys():
        weights[key] = formula.weights[key][:, id_best]

    return weights
