# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Input validation and error handling functions for WSTL-related operations.

Author: Ruya Karagulle
Date: September 2025
"""

import gurobipy as gp
import pywstl

import wstlgp


class Validator:
    @staticmethod
    def _validate_formula(formula) -> None:
        """
        Validate that the input is a WSTL formula.

        Args:
            formula: Input formula to validate

        Raises:
            TypeError: If formula is not a WSTLFormula instance
        """
        if not isinstance(formula, (wstlgp.WSTLFormula, pywstl.wstlpy.WSTLAbstractSyntaxTreeNode)):
            raise TypeError(f"Formula must be a WSTLFormula instance, got {type(formula)}.")

    @staticmethod
    def _validate_signal_input(signals) -> None:
        """
        Helper function to validate signal input format.

        Args:
            signals: Input signals to validate

        Raises:
            TypeError: If signals format is invalid
        """

        def is_valid_signal(obj):
            obj_type = type(obj)
            if obj_type.__name__ == "Signal" and "signals" in obj_type.__module__:
                return True

        def is_valid_signal_tuple(obj):
            if is_valid_signal(obj):
                return True
            if isinstance(obj, tuple):
                if len(obj) == 0:
                    return False
                return all(is_valid_signal_tuple(item) for item in obj)
            return False

        if not (is_valid_signal_tuple(signals) or is_valid_signal(signals)):
            raise TypeError(f"Signal must be a tuple or Signal instance, got {type(signals)}.")

    @staticmethod
    def _validate_gurobi_model(model: gp.Model) -> None:
        """
        Helper function to validate Gurobi model input.

        Args:
            model: Gurobi model to validate

        Raises:
            TypeError: If model is not a Gurobi Model
        """
        if not isinstance(model, gp.Model):
            raise TypeError(f"Model must be a Gurobi Model, got {type(model)}.")

    @staticmethod
    def _validate_time_parameter(time: int, signal_length: int = None) -> None:
        """
        Helper function to validate time parameter.

        Args:
            time: Time instance to validate
            signal_length: Maximum allowed time length

        Raises:
            TypeError: If time is not an integer
            ValueError: If time is negative or exceeds signal length
        """
        if not isinstance(time, int):
            raise TypeError(f"Time should be an integer, got {type(time)}.")
        if time < 0:
            raise ValueError(f"Time should be non-negative, got {time}.")
        if signal_length is not None and time >= signal_length:
            raise ValueError(
                f"Time {time} exceeds the maximum allowed time length {signal_length}."
            )

    @staticmethod
    def _validate_preference_data(preference_data: list) -> None:
        """
        Validate the preference_data input.

        Args:
            preference_data: The preference data to validate. Should be a list containing
            tuples of (index1, index2, label).

        Raises:
            TypeError: If preference_data is not a list
            ValueError: If preference_data is empty or contains invalid tuples
        """
        if not isinstance(preference_data, list):
            raise TypeError(f"'preference_data' should be a list, got {type(preference_data)}.")
        if len(preference_data) == 0:
            raise ValueError("'preference_data' should not be empty.")
        if not all(isinstance(item, (tuple, list)) and len(item) == 3 for item in preference_data):
            raise ValueError(
                f"'preference_data' should be a list of tuples or lists (index1, index2, label), got {preference_data}."
            )
        for i, item in enumerate(preference_data):
            if (
                not isinstance(item[0], int)
                or not isinstance(item[1], int)
                or not isinstance(item[2], int)
            ):
                raise ValueError(
                    f"Each item in 'preference_data' should be int, got {item} in {i}th index."
                )
            if item[2] not in [0, 1]:
                raise ValueError(
                    f"Each label in 'preference_data' should be 0 or 1, got {item[2]} in {i}th index."
                )
