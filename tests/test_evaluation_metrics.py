# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
import sys

import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))
import pywstl.wstlpy as wpy  # NOQA
from pywstl.signals import Signal  # NOQA

from utils.evaluation_metrics import find_best_sample, get_accuracy  # NOQA


class TestGetAgreement:
    def setup_method(self):
        # robustness values all equal
        self.robustness1 = 2 * np.ones((8, 1))

        # robustness values 1 different
        self.robustness2 = (6 - np.arange(6)).reshape((-1, 1))

        # robustness values with epsilon difference
        self.robustness3 = np.array([6, 5.995, 3, 2, 1, 0.01]).reshape((-1, 1))

        # random robustness of multi-samples
        self.robustness4 = np.random.rand(10, 6)

        # the first one is preferred
        self.preference_data1 = [(2 * i, 2 * i + 1, 0) for i in range(5)]

        # random preference
        self.preference_data2 = [(2 * i, 2 * i + 1, np.random.randint(0, 2)) for i in range(5)]

    def test_get_log_agreement(self):
        agreement = get_accuracy(self.robustness2, self.preference_data1[:3], eval_type="log")
        assert agreement.shape == (1,)
        assert agreement[0] == 1.0

    def test_get_log_agreement_shape_multi(self):
        agreement = get_accuracy(self.robustness4, self.preference_data2, eval_type="log")
        assert agreement.shape == (6,)

    def test_get_log_agreement_zeroes(self):
        agreement = get_accuracy(self.robustness1, self.preference_data1[:4], eval_type="log")
        assert agreement.shape == (1,)
        assert agreement[0] == 0.0

    def test_log_agreement_epsilon_difference(self):
        agreement = get_accuracy(self.robustness3, self.preference_data1[:3], eval_type="log")
        assert agreement.shape == (1,)
        assert agreement[0] == 2 / 3

    def test_get_traditional_agreement(self):
        agreement = get_accuracy(
            self.robustness2, self.preference_data1[:3], eval_type="traditional"
        )
        assert agreement.shape == (1,)
        assert agreement[0] == 1.0

    def test_get_traditional_agreement_shape_multi(self):
        agreement = get_accuracy(self.robustness4, self.preference_data2, eval_type="traditional")
        assert agreement.shape == (6,)

    def test_get_traditional_agreement_zeroes(self):
        agreement = get_accuracy(
            self.robustness1, self.preference_data1[:4], eval_type="traditional"
        )
        assert agreement.shape == (1,)
        assert agreement[0] == 0.0

    def test_traditional_agreement_epsilon_difference(self):
        agreement = get_accuracy(
            self.robustness3, self.preference_data1[:3], eval_type="traditional"
        )
        assert agreement.shape == (1,)
        assert agreement[0] == 2 / 3

    def test_raise_errors(self):
        with pytest.raises(ValueError):
            get_accuracy(self.robustness1, self.preference_data1[:4], eval_type="invalid")

        with pytest.raises(AssertionError):
            get_accuracy(self.robustness1[:, 0], self.preference_data1[:3])


class TestFindBestSample:
    def setup_method(self):
        x = Signal("x", np.random.rand(4, 1, 1, 1))
        self.formula = wpy.And(x >= 0, x <= 1)
        self.signals = (x, x)
        self.preference_data = [(0, 1, 0), (2, 3, 1)]

    def test_find_best_sample_norandom(self):
        weights = find_best_sample(
            self.formula, self.signals, self.preference_data, w_range=[1, 1]
        )
        np.testing.assert_array_equal(weights["(x>=0)and(x<=1)"], np.array([1.0, 1.0]))

    def test_find_best_sample_random(self):
        weights = find_best_sample(
            self.formula, self.signals, self.preference_data, no_samples=1000
        )
        assert len(weights.keys()) == 1
        assert weights["(x>=0)and(x<=1)"].shape == (2,)
