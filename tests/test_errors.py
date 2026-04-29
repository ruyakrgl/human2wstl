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
from pywstl.signals import Signal

import utils.errors  # NOQA
from utils.errors import Validator


def _valid_signal():
    return Signal("x", np.ones((3, 5, 1, 1)))


def _valid_formula():
    return _valid_signal() >= 0.5


# ---------------------------------------------------------------------------
# _validate_signal_input
# ---------------------------------------------------------------------------


class TestValidateSignalInput:
    def test_valid_single_signal(self):
        Validator._validate_signal_input(_valid_signal())

    def test_valid_nested_tuple(self):
        s = _valid_signal()
        Validator._validate_signal_input((s, s))
        Validator._validate_signal_input(((s, s), s))

    def test_invalid_string(self):
        with pytest.raises(TypeError, match="Signal must be a tuple or Signal instance"):
            Validator._validate_signal_input("not_a_signal")

    def test_invalid_tuple(self):
        with pytest.raises(TypeError, match="Signal must be a tuple or Signal instance"):
            Validator._validate_signal_input(())

    def test_invalid_int(self):
        with pytest.raises(TypeError, match="Signal must be a tuple or Signal instance"):
            Validator._validate_signal_input(1905)

    def test_invalid_numpy_array(self):
        with pytest.raises(TypeError, match="Signal must be a tuple or Signal instance"):
            Validator._validate_signal_input(np.ones((3, 5)))


# ---------------------------------------------------------------------------
# _validate_gurobi_model
# ---------------------------------------------------------------------------


class TestValidateGurobiModel:
    def test_valid_model(self):
        import gurobipy as gp

        model = gp.Model()
        model.Params.OutputFlag = 0
        Validator._validate_gurobi_model(model)

    def test_invalid_string(self):
        with pytest.raises(TypeError, match="Gurobi Model"):
            Validator._validate_gurobi_model("not_a_model")

    def test_invalid_none(self):
        with pytest.raises(TypeError, match="Gurobi Model"):
            Validator._validate_gurobi_model(None)


# ---------------------------------------------------------------------------
# _validate_time_parameter
# ---------------------------------------------------------------------------


class TestValidateTimeParameter:
    def test_valid_zero(self):
        Validator._validate_time_parameter(0)

    def test_valid_positive(self):
        Validator._validate_time_parameter(5)

    def test_valid_with_signal_length(self):
        Validator._validate_time_parameter(3, signal_length=10)

    def test_not_int(self):
        with pytest.raises(TypeError, match="should be an integer"):
            Validator._validate_time_parameter(1.5)

    def test_negative(self):
        with pytest.raises(ValueError, match="non-negative"):
            Validator._validate_time_parameter(-1)

    def test_equals_signal_length(self):
        with pytest.raises(ValueError, match="exceeds the maximum"):
            Validator._validate_time_parameter(10, signal_length=10)

    def test_exceeds_signal_length(self):
        with pytest.raises(ValueError, match="exceeds the maximum"):
            Validator._validate_time_parameter(11, signal_length=10)


# ---------------------------------------------------------------------------
# _validate_preference_data
# ---------------------------------------------------------------------------


class TestValidatePreferenceData:
    def test_valid_tuples(self):
        Validator._validate_preference_data([(0, 1, 0), (1, 2, 1)])

    def test_valid_lists(self):
        Validator._validate_preference_data([[0, 1, 0], [1, 2, 1]])

    def test_valid_label_0_and_1(self):
        Validator._validate_preference_data([(0, 1, 0), (0, 2, 1)])

    def test_not_list(self):
        with pytest.raises(TypeError, match="should be a list"):
            Validator._validate_preference_data((0, 1, 0))

    def test_empty(self):
        with pytest.raises(ValueError, match="should not be empty"):
            Validator._validate_preference_data([])

    def test_wrong_tuple_length(self):
        with pytest.raises(ValueError, match="tuples or lists"):
            Validator._validate_preference_data([(0, 1)])

    def test_non_int_first_index(self):
        with pytest.raises(ValueError, match="should be int"):
            Validator._validate_preference_data([(0.0, 1, 0)])

    def test_non_int_second_index(self):
        with pytest.raises(ValueError, match="should be int"):
            Validator._validate_preference_data([(0, 1.0, 0)])

    def test_non_int_label(self):
        with pytest.raises(ValueError, match="should be int"):
            Validator._validate_preference_data([(0, 1, 0.5)])

    def test_label_out_of_range_high(self):
        with pytest.raises(ValueError, match="should be 0 or 1"):
            Validator._validate_preference_data([(0, 1, 2)])

    def test_label_negative(self):
        with pytest.raises(ValueError, match="should be 0 or 1"):
            Validator._validate_preference_data([(0, 1, -1)])
