#!/usr/bin/env python3
# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
import sys

# Add path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
import pytest
import pywstl.wstlpy as wp
from pywstl.signals import Signal  # NOQA

from utils import helpers  # NOQA


class TestSignalShape:
    def test_get_signal_shape(self):
        # Test with numpy array
        arr = Signal("x", np.random.rand(5, 10, 1, 1))
        signal_no, time_no = helpers.get_signal_shape(arr)
        assert signal_no == 5
        assert time_no == 10

        # Test with Signal object
        sig = ((arr, arr), (arr, arr))
        signal_no, time_no = helpers.get_signal_shape(sig)
        assert signal_no == 5
        assert time_no == 10

        # Test with invalid input type
        with pytest.raises(TypeError):
            helpers.get_signal_shape("invalid_input")


class TestNestedOperationsCount:
    def setup_method(self):
        x = Signal("x", np.random.rand(5, 10, 1, 1))

        # x>=0
        self.formula1 = x >= 0

        # G(x>=0)
        self.formula2 = wp.Always(self.formula1)

        # FG(x>=0)
        self.formula3 = wp.Eventually(self.formula2)

        # (G(x>=0))and(FG(x>=0))
        self.formula4 = wp.And(self.formula2, self.formula3)

        # F((G(x>=0))and(x>=0))
        self.formula5 = wp.Eventually(wp.And(self.formula2, self.formula1))

        # F((G((x>=0)and(x>=0)))or(F(x>=0)))
        self.formula6 = wp.Eventually(
            wp.Or(wp.Always(wp.And(self.formula1, self.formula1)), wp.Eventually(self.formula1))
        )

        # (F((G((x>=0)and(x>=0)))or(F(x>=0))))or(x>=0)
        self.formula7 = wp.Or(self.formula6, self.formula1)

    def test_get_nested_operations_count(self):
        assert helpers.get_nested_operations_count(self.formula1) == 0
        assert helpers.get_nested_operations_count(self.formula2) == 1
        assert helpers.get_nested_operations_count(self.formula3) == 2
        assert helpers.get_nested_operations_count(self.formula4) == 3
        assert helpers.get_nested_operations_count(self.formula5) == 3
        assert helpers.get_nested_operations_count(self.formula6) == 4
        assert helpers.get_nested_operations_count(self.formula7) == 5


class TestPredicateRobustness:
    def setup_method(self):
        self.signals = Signal("x", np.random.rand(5, 10, 1, 1))

        # x>=0
        self.formula1 = self.signals >= 0

        # G(x>=0)
        self.formula2 = wp.Always(self.formula1)

        # FG(x>=0)
        self.formula3 = wp.Eventually(self.formula2)

        # (G(x>=0))and(FG(x>=0))
        self.formula4 = wp.And(self.formula2, self.formula3)

    def test_get_predicate_robustness(self):
        robs1 = helpers.get_predicate_robustness(self.formula1, self.signals)
        assert robs1.shape == (5, 10)
        np.testing.assert_array_equal(robs1, self.signals.value.reshape(5, 10))

        robs2 = helpers.get_predicate_robustness(self.formula2, self.signals)
        assert robs2.shape == (5, 10)
        np.testing.assert_array_equal(robs2, self.signals.value.reshape(5, 10))

        robs3 = helpers.get_predicate_robustness(self.formula3, self.signals)
        assert robs3.shape == (5, 10)
        np.testing.assert_array_equal(robs3, self.signals.value.reshape(5, 10))

        robs4 = helpers.get_predicate_robustness(self.formula4, (self.signals, self.signals))
        assert robs4.shape == (10, 10)
        np.testing.assert_array_equal(
            robs4,
            np.concatenate(
                (self.signals.value.reshape(5, 10), self.signals.value.reshape(5, 10)), axis=0
            ),
        )


class TestGetMaxBound:
    def setup_method(self):
        self.signals = Signal("x", np.random.rand(5, 10, 1, 1))

        # x>=0
        self.formula1 = self.signals >= 0

        # G(x>=0)
        self.formula2 = wp.Always(self.formula1)

        # FG(x>=0)
        self.formula3 = wp.Eventually(self.formula2)

        # (G(x>=0))and(FG(x>=0))
        self.formula4 = wp.And(self.formula2, self.formula3)

    def test_get_max_bound(self):
        w_bound = 2
        bound1 = helpers.get_max_bound(self.formula1, self.signals, w_bound)
        expected1 = w_bound * 0 + np.abs(np.max(np.log(np.abs(self.signals.value))))
        assert np.isclose(bound1, expected1)

        bound2 = helpers.get_max_bound(self.formula2, self.signals, w_bound)
        expected2 = w_bound * 1 + np.abs(np.max(np.log(np.abs(self.signals.value))))
        assert np.isclose(bound2, expected2)

        bound3 = helpers.get_max_bound(self.formula3, self.signals, w_bound)
        expected3 = w_bound * 2 + np.abs(np.max(np.log(np.abs(self.signals.value))))
        assert np.isclose(bound3, expected3)

        bound4 = helpers.get_max_bound(self.formula4, (self.signals, self.signals), w_bound)
        expected4 = w_bound * 3 + np.abs(np.max(np.log(np.abs(self.signals.value))))
        assert np.isclose(bound4, expected4)
