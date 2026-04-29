#!/usr/bin/env python3
# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Test suite for logarithmic constraint adding functionality in WSTL formulas.

This module tests the logarithmic constraint adding methods for WSTL formulas
with Gurobi optimization models using the 'log' solve type.
"""

import os
import sys
import time

import gurobipy as gp
import numpy as np

# Add path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from pywstl.signals import Signal  # NOQA

import utils.formula_utils as futils  # NOQA
import wstlgp as wgp  # NOQA


class TestConstraintCoverage:
    """Test that constraints are correctly added for all signals and time instances."""

    def setup_method(self):
        """Set up test fixtures with multiple signals and time points."""
        # Create multi-signal, multi-time data
        self.time_steps = 6
        self.num_signals = 3

        # Signal data: shape (num_signals, time_steps, 1, 1)
        signal_data = np.random.uniform(0.6, 0.9, (self.num_signals, self.time_steps, 1, 1))
        self.multi_signal = Signal("mx", signal_data)

        # Single signal for comparison
        single_data = signal_data[0:1, :, :, :]  # First signal only
        self.single_signal = Signal("sx", single_data)

    def test_gt_constraints_all_signals(self):
        """Test GreaterThan constraints are added for all signals."""
        predicate = wgp.GreaterThan(self.multi_signal, 0.5)

        expected_values = np.log(np.abs(self.multi_signal.value - 0.5))

        for tt in range(self.time_steps - 1):  # Test different time instances
            model = gp.Model(f"pred_all_signals_t{tt}")
            model.setParam("OutputFlag", 0)

            initial_constrs = model.NumConstrs

            # Add constraints for all signals
            updated_model, rob_vars = predicate.add_constraints(
                model, self.multi_signal, time_ins=tt
            )

            var_list = [
                f"r_{predicate.key_hash}[{signal_id},{tt}]"
                for signal_id in range(self.num_signals)
            ]
            assert all(
                v in [v.VarName for v in updated_model.getVars()] for v in var_list
            ), f"Not all variables found for time {tt}: {var_list}"

            # Should add constraints for each signal
            constraints_added = updated_model.NumConstrs - initial_constrs
            assert constraints_added > 0, f"No constraints added at time {tt}"

            # Iterate through constraints to see their structure
            for i, constr in enumerate(updated_model.getConstrs()):
                # Get the constraint expression
                row = updated_model.getRow(constr)
                expected_var = f"r_{predicate.key_hash}[{i},{tt}]"
                assert expected_var in str(row), f"Expected {expected_var} in {str(row)}"
                assert constr.RHS == expected_values[i, tt].item()

            # Constraint count should scale with number of signals
            assert (
                constraints_added >= self.num_signals
            ), f"Insufficient constraints for {self.num_signals} signals at time {tt}"

    def test_lt_constraints_all_signals(self):
        """Test LessThan constraints are added for all signals."""
        predicate = wgp.LessThan(self.multi_signal, 0.5)

        expected_values = np.log(np.abs(0.5 - self.multi_signal.value))

        for tt in range(self.time_steps - 1):  # Test different time instances
            model = gp.Model(f"pred_all_signals_t{tt}")
            model.setParam("OutputFlag", 0)

            initial_constrs = model.NumConstrs

            # Add constraints for all signals
            updated_model, rob_vars = predicate.add_constraints(
                model, self.multi_signal, time_ins=tt
            )

            var_list = [
                f"r_{predicate.key_hash}[{signal_id},{tt}]"
                for signal_id in range(self.num_signals)
            ]
            assert all(
                v in [v.VarName for v in updated_model.getVars()] for v in var_list
            ), f"Not all variables found for time {tt}: {var_list}"

            # Should add constraints for each signal
            constraints_added = updated_model.NumConstrs - initial_constrs
            assert constraints_added > 0, f"No constraints added at time {tt}"

            # Iterate through constraints to see their structure
            for i, constr in enumerate(updated_model.getConstrs()):
                # Get the constraint expression
                row = updated_model.getRow(constr)
                expected_var = f"r_{predicate.key_hash}[{i},{tt}]"
                assert expected_var in str(row), f"Expected {expected_var} in {str(row)}"
                assert constr.RHS == expected_values[i, tt].item()

            # Constraint count should scale with number of signals
            assert (
                constraints_added >= self.num_signals
            ), f"Insufficient constraints for {self.num_signals} signals at time {tt}"

    def test_eq_constraints_all_signals(self):
        """Test Equal constraints are added for all signals."""
        predicate = wgp.Equal(self.multi_signal, 0.5)

        expected_values = np.log(np.abs(self.multi_signal.value - 0.5))

        for tt in range(self.time_steps - 1):  # Test different time instances
            model = gp.Model(f"pred_all_signals_t{tt}")
            model.setParam("OutputFlag", 0)

            initial_constrs = model.NumConstrs

            # Add constraints for all signals
            updated_model, rob_vars = predicate.add_constraints(
                model, self.multi_signal, time_ins=tt
            )

            var_list = [
                f"r_{predicate.key_hash}[{signal_id},{tt}]"
                for signal_id in range(self.num_signals)
            ]
            assert all(
                v in [v.VarName for v in updated_model.getVars()] for v in var_list
            ), f"Not all variables found for time {tt}: {var_list}"

            # Should add constraints for each signal
            constraints_added = updated_model.NumConstrs - initial_constrs
            assert constraints_added > 0, f"No constraints added at time {tt}"

            # Iterate through constraints to see their structure
            for i, constr in enumerate(updated_model.getConstrs()):
                # Get the constraint expression
                row = updated_model.getRow(constr)
                expected_var = f"r_{predicate.key_hash}[{i},{tt}]"
                assert expected_var in str(row), f"Expected {expected_var} in {str(row)}"
                assert constr.RHS == expected_values[i, tt].item()

            # Constraint count should scale with number of signals
            assert (
                constraints_added >= self.num_signals
            ), f"Insufficient constraints for {self.num_signals} signals at time {tt}"

    def test_always_constraints_all_time_instances(self):
        """Test Always operator adds constraints for all time instances in interval."""
        interval = [0, 3]
        pred = wgp.GreaterThan(self.single_signal, 0.3)
        always_formula = wgp.Always(pred, interval)

        model = gp.Model("always_all_times")
        model.setParam("OutputFlag", 0)
        initial_constrs = model.NumConstrs

        # Add constraints
        updated_model, rob_vars = always_formula.add_constraints(
            model, self.single_signal, time_ins=0
        )

        constraints_added = updated_model.NumConstrs - initial_constrs

        # Should add constraints covering the entire interval
        interval_length = interval[1] - interval[0] + 1
        assert constraints_added > 0, "No constraints added for Always operator"

        # Should have constraints that consider the interval span
        expected_min_constraints = interval_length  # At least one per time step
        assert (
            constraints_added >= expected_min_constraints
        ), f"Expected at least {expected_min_constraints} constraints, got {constraints_added}"

        var_list = [f"r_{always_formula.key_hash}[0,0]"]
        var_list += [f"sf_{always_formula.key_hash}[0,0,{t}]" for t in range(4)]
        var_list += [f"r_{pred.key_hash}[0,{t}]" for t in range(4)]
        assert all(
            v in [v.VarName for v in updated_model.getVars()] for v in var_list
        ), f"Not all variables found : {var_list}"

        # Should add constraints for each signal
        constraints_added = updated_model.NumConstrs - initial_constrs
        assert constraints_added > 0, "Not all constraints added "

        expected_values = np.log(np.abs(self.single_signal.value - 0.3))
        # Iterate through constraints to see their structure
        for i, constr in enumerate(updated_model.getConstrs()):
            # Get the constraint expression
            row = updated_model.getRow(constr)
            if str(row).startswith(f"r_{pred.key_hash}"):
                t = int(str(row).split(",")[1].rstrip("]"))
                assert str(row) == f"r_{pred.key_hash}[0,{t}]"
                assert constr.RHS == expected_values[0, i].item()

        for constr in updated_model.getGenConstrs():
            assert constr.GenConstrType == gp.GRB.GENCONSTR_MIN

    def test_eventually_constraints_all_time_instances(self):
        """Test Eventually operator adds constraints for all time instances in interval."""
        interval = [0, 3]
        pred = wgp.GreaterThan(self.single_signal, 0.3)
        eventually_formula = wgp.Eventually(pred, interval)

        model = gp.Model("eventually_all_times")
        model.setParam("OutputFlag", 0)
        initial_constrs = model.NumConstrs

        # Add constraints
        updated_model, rob_vars = eventually_formula.add_constraints(
            model, self.single_signal, time_ins=0
        )

        constraints_added = updated_model.NumConstrs - initial_constrs

        # Should add constraints covering the entire interval
        interval_length = interval[1] - interval[0] + 1
        assert constraints_added > 0, "No constraints added for Always operator"

        # Should have constraints that consider the interval span
        expected_min_constraints = interval_length  # At least one per time step
        assert (
            constraints_added >= expected_min_constraints
        ), f"Expected at least {expected_min_constraints} constraints, got {constraints_added}"

        var_list = [f"r_{eventually_formula.key_hash}[0,0]"]
        var_list += [f"sf_{eventually_formula.key_hash}[0,0,{t}]" for t in range(4)]
        var_list += [f"r_{pred.key_hash}[0,{t}]" for t in range(4)]
        assert all(
            v in [v.VarName for v in updated_model.getVars()] for v in var_list
        ), f"Not all variables found : {var_list}"

        # Should add constraints for each signal
        constraints_added = updated_model.NumConstrs - initial_constrs
        assert constraints_added > 0, "Not all constraints added "

        expected_values = np.log(np.abs(self.single_signal.value - 0.3))
        # Iterate through constraints to see their structure
        for i, constr in enumerate(updated_model.getConstrs()):
            # Get the constraint expression
            row = updated_model.getRow(constr)
            if str(row).startswith(f"r_{pred.key_hash}"):
                t = int(str(row).split(",")[1].rstrip("]"))
                assert str(row) == f"r_{pred.key_hash}[0,{t}]"
                assert constr.RHS == expected_values[0, i].item()

        for constr in updated_model.getGenConstrs():
            assert constr.GenConstrType == gp.GRB.GENCONSTR_MAX

    def test_and_constraints(self):
        pred1 = wgp.GreaterThan(self.single_signal, 0.3)
        pred2 = wgp.LessThan(self.single_signal, 1.1)
        and_formula = wgp.And(pred1, pred2)
        and_input = (self.single_signal, self.single_signal)
        model = gp.Model("and_all_times")
        model.setParam("OutputFlag", 0)
        initial_constrs = model.NumConstrs

        # Add constraints
        updated_model, rob_vars = and_formula.add_constraints(model, and_input, time_ins=0)

        constraints_added = updated_model.NumConstrs - initial_constrs

        # Should add constraints covering the entire interval
        assert constraints_added > 0, "No constraints added for And operator"

        var_list = [f"r_{and_formula.key_hash}[0,0]"]
        var_list += [f"sf1_{and_formula.key_hash}[0,0]"]
        var_list += [f"r_{pred1.key_hash}[0,0]"]
        assert all(
            v in [v.VarName for v in updated_model.getVars()] for v in var_list
        ), f"Not all variables found : {var_list}"

        # Should add constraints for each signal
        constraints_added = updated_model.NumConstrs - initial_constrs
        assert constraints_added > 0, "Not all constraints added "

        expected_values = np.log(np.abs(self.single_signal.value - 0.3))
        # Iterate through constraints to see their structure
        for i, constr in enumerate(updated_model.getConstrs()):
            # Get the constraint expression
            row = updated_model.getRow(constr)
            if str(row).startswith(f"r_{pred1.key_hash}"):
                t = int(str(row).split(",")[1].rstrip("]"))
                assert str(row) == f"r_{pred1.key_hash}[0,{t}]"
                assert constr.RHS == expected_values[0, i].item()

        for constr in updated_model.getGenConstrs():
            assert constr.GenConstrType == gp.GRB.GENCONSTR_MIN

    def test_or_constraints(self):
        pred1 = wgp.GreaterThan(self.single_signal, 0.3)
        pred2 = wgp.LessThan(self.single_signal, 1.1)
        or_formula = wgp.Or(pred1, pred2)
        or_input = (self.single_signal, self.single_signal)
        model = gp.Model("or_all_times")
        model.setParam("OutputFlag", 0)
        initial_constrs = model.NumConstrs

        # Add constraints
        updated_model, rob_vars = or_formula.add_constraints(model, or_input, time_ins=0)

        constraints_added = updated_model.NumConstrs - initial_constrs

        # Should add constraints covering the entire interval
        assert constraints_added > 0, "No constraints added for Or operator"

        var_list = [f"r_{or_formula.key_hash}[0,0]"]
        var_list += [f"sf1_{or_formula.key_hash}[0,0]"]
        var_list += [f"r_{pred1.key_hash}[0,0]"]
        assert all(
            v in [v.VarName for v in updated_model.getVars()] for v in var_list
        ), f"Not all variables found : {var_list}"

        # Should add constraints for each signal
        constraints_added = updated_model.NumConstrs - initial_constrs
        assert constraints_added > 0, "Not all constraints added "

        expected_values = np.log(np.abs(self.single_signal.value - 0.3))
        # Iterate through constraints to see their structure
        for i, constr in enumerate(updated_model.getConstrs()):
            # Get the constraint expression
            row = updated_model.getRow(constr)
            if str(row).startswith(f"r_{pred1.key_hash}"):
                t = int(str(row).split(",")[1].rstrip("]"))
                assert str(row) == f"r_{pred1.key_hash}[0,{t}]"
                assert constr.RHS == expected_values[0, i].item()

        for constr in updated_model.getGenConstrs():
            assert constr.GenConstrType == gp.GRB.GENCONSTR_MAX

    def test_complex_formula(self):
        T = 5
        N = 1
        time.time()
        mock_pos = np.random.rand(N * T).reshape(N, T, 1, 1)
        mock_speed = np.random.rand(N * T).reshape(N, T, 1, 1)

        mock_pos_signal = Signal("pos", mock_pos)
        mock_speed_signal = Signal("speed", mock_speed)
        inputs = ((mock_pos_signal, mock_pos_signal), mock_speed_signal)
        max_input = ((mock_pos, mock_pos), mock_speed)

        formula = futils.create_formula("stop_sign", max_input)

        # Test the formula
        model = gp.Model("complex_formula_test")
        model.setParam("OutputFlag", 0)
        updated_model, _ = formula.add_constraints(model, inputs, time_ins=0)
        updated_model.write("complex_formula.lp")

        expected_wvars = 3 * T + 4
        expected_predicate_vars = N * 3 * T
        expected_and_vars = N * 2 * (3 * T)
        expected_alw_vars = N * 2 * ((T + 1) * (T + 2) / 2 - 1)
        expected_final_vars = N * (T + 1)

        expected_vars = (
            expected_wvars
            + expected_predicate_vars
            + expected_and_vars
            + expected_alw_vars
            + expected_final_vars
        )

        assert (
            updated_model.NumVars == expected_vars
        ), f"Expected {expected_vars} vars, got {updated_model.NumVars}"

        expected_pconstrs = N * 3 * T
        expected_and_constrs = N * 2 * (2 * T)
        expected_gconstrs = N * 2 * ((T + 1) * (T) / 2)
        expected_final_constrs = N * T

        expected_constrs = (
            expected_pconstrs + expected_and_constrs + expected_gconstrs + expected_final_constrs
        )

        first_and_genconstr = N * T
        g_genconstr = T * N
        fg_gen_constr = T * N
        fg_and_v_genconstr = T * N
        final_genconstr = N
        expected_genconstrs = (
            first_and_genconstr
            + g_genconstr
            + fg_gen_constr
            + fg_and_v_genconstr
            + final_genconstr
        )

        assert (
            updated_model.NumConstrs == expected_constrs
        ), f"Expected {expected_constrs} constrs, got {updated_model.NumConstrs}"

        assert (
            updated_model.NumGenConstrs == expected_genconstrs
        ), f"Expected {expected_genconstrs} gen constrs, got {updated_model.NumGenConstrs}"


# # class TestConstraintSystematicGeneration:
# #     """Test systematic constraint generation patterns."""

# #     def setup_method(self):
# #         """Set up for systematic testing."""
# #         # Create predictable signal data
# #         self.time_length = 5
# #         signal_data = np.array([[[0.1]], [[0.3]], [[0.5]], [[0.7]], [[0.9]]]).reshape(1, -1, 1, 1)
# #         self.signal = Signal("test_x", signal_data)

# #     def test_constraint_count_scaling_with_interval_length(self):
# #         """Test that constraint count scales appropriately with interval length."""
# #         base_predicate = wgp.GreaterThan(self.signal, 0.4)
# #         constraint_counts = []

# #         # Test different interval lengths
# #         interval_lengths = [1, 2, 3]

# #         for length in interval_lengths:
# #             interval = [0, length - 1]
# #             always_formula = wgp.Always(base_predicate, interval)

# #             model = gp.Model(f"scaling_test_{length}")
# #             model.setParam('OutputFlag', 0)
# #             initial_constrs = model.NumConstrs

# #             updated_model, _ = always_formula.add_constraints(
# #                 model, self.signal, time_ins=0, solve_type='log'
# #             )

# #             constraints_added = updated_model.NumConstrs - initial_constrs
#             constraint_counts.append(constraints_added)

#         # Constraint count should generally increase with interval length
#         assert constraint_counts[0] > 0, "No constraints for shortest interval"
#         assert constraint_counts[-1] >= constraint_counts[0], \
#             "Constraint count should not decrease with longer intervals"

#     def test_temporal_operator_time_boundary_handling(self):
#         """Test temporal operators handle time boundaries correctly."""
#         predicate = wgp.LessThan(self.signal, 0.6)

#         # Test Always with interval that extends to signal boundary
#         max_time = self.time_length - 1
#         always_formula = wgp.Always(predicate, [0, max_time])

#         # Test at different starting times
#         for start_time in range(min(3, max_time)):
#             model = gp.Model(f"boundary_test_t{start_time}")
#             model.setParam('OutputFlag', 0)
#             initial_constrs = model.NumConstrs

#             updated_model, _ = always_formula.add_constraints(
#                 model, self.signal, time_ins=start_time, solve_type='log'
#             )

#             constraints_added = updated_model.NumConstrs - initial_constrs

#             # Should add constraints even near boundaries
#             assert constraints_added > 0, \
#                 f"No constraints added when starting at time {start_time}"

#     def test_nested_operator_constraint_composition(self):
#         """Test that nested operators generate constraints correctly."""
#         # Create nested formula: Always(Eventually(x > 0.3, [0,1]), [0,2])
#         inner_pred = wgp.GreaterThan(self.signal, 0.3)
#         eventually_part = wgp.Eventually(inner_pred, [0, 1])
#         nested_formula = wgp.Always(eventually_part, [0, 2])

#         model = gp.Model("nested_constraints")
#         model.setParam('OutputFlag', 0)
#         initial_constrs = model.NumConstrs

#         updated_model, _ = nested_formula.add_constraints(
#             model, self.signal, time_ins=0, solve_type='log'
#         )

#         constraints_added = updated_model.NumConstrs - initial_constrs

#         # Nested formulas should generate more constraints than simple ones
#         assert constraints_added > 0, "No constraints for nested formula"

#         # Should have constraints for both levels of nesting
#         # (This is a compositional check - exact count depends on implementation)
#         assert constraints_added >= 3, \
#             f"Expected substantial constraints for nested formula, got {constraints_added}"


# class TestConstraintValidationAcrossOperators:
#     """Test constraint validation across different operators."""

#     def setup_method(self):
#         """Set up test fixtures for operator comparison."""
#         signal_data = np.array([[[0.2]], [[0.6]], [[0.4]], [[0.8]]]).reshape(1, -1, 1, 1)
#         self.signal = Signal("validation_x", signal_data)
#         self.predicate = wgp.GreaterThan(self.signal, 0.5)

#     def test_all_temporal_operators_add_constraints(self):
#         """Test that all temporal operators successfully add constraints."""
#         operators = [
#             ("Always", wgp.Always(self.predicate, [0, 2])),
#             ("Eventually", wgp.Eventually(self.predicate, [0, 2])),
#         ]

#         for op_name, formula in operators:
#             model = gp.Model(f"test_{op_name.lower()}")
#             model.setParam('OutputFlag', 0)
#             initial_constrs = model.NumConstrs

#             updated_model, rob_vars = formula.add_constraints(
#                 model, self.signal, time_ins=0, solve_type='log'
#             )

#             constraints_added = updated_model.NumConstrs - initial_constrs

#             assert constraints_added > 0, f"{op_name} operator added no constraints"
#             assert rob_vars is not None, f"{op_name} returned no robustness variables"

#     def test_all_logical_operators_add_constraints(self):
#         """Test that all logical operators successfully add constraints."""
#         pred2 = wgp.LessThan(self.signal, 0.7)

#         operators = [
#             ("And", wgp.And(self.predicate, pred2)),
#             ("Or", wgp.Or(self.predicate, pred2)),
#         ]

#         for op_name, formula in operators:
#             model = gp.Model(f"test_{op_name.lower()}")
#             model.setParam('OutputFlag', 0)
#             initial_constrs = model.NumConstrs

#             # Binary operators need tuple of signals
#             signals_tuple = (self.signal, self.signal)

#             updated_model, rob_vars = formula.add_constraints(
#                 model, signals_tuple, time_ins=0, solve_type='log'
#             )

#             constraints_added = updated_model.NumConstrs - initial_constrs

#             assert constraints_added > 0, f"{op_name} operator added no constraints"
#             assert rob_vars is not None, f"{op_name} returned no robustness variables"

#     def test_constraint_consistency_across_time_instances(self):
#         """Test that constraints are consistently added across different time instances."""
#         always_formula = wgp.Always(self.predicate, [0, 1])

#         constraint_counts = []
#         max_time = min(3, self.signal.shape[1] - 1)

#         for time in range(max_time):
#             model = gp.Model(f"consistency_t{time}")
#             model.setParam('OutputFlag', 0)
#             initial_constrs = model.NumConstrs

#             updated_model, _ = always_formula.add_constraints(
#                 model, self.signal, time_ins=time, solve_type='log'
#             )

#             constraints_added = updated_model.NumConstrs - initial_constrs
#             constraint_counts.append(constraints_added)

#         # All time instances should add some constraints
#         for i, count in enumerate(constraint_counts):
#             assert count > 0, f"No constraints added at time {i}"

#         # Constraint counts should be reasonably consistent
#         # (allowing for boundary effects)
#         assert len(set(constraint_counts)) <= 2, \
#             f"Inconsistent constraint counts across time: {constraint_counts}"
#     """Test logarithmic constraint adding for WSTL formulas."""

#     def setup_method(self):
#         """Set up test fixtures."""
#         # Create test signals with more time points for temporal operators
#         self.signal_data = np.array([[0.5], [1.0], [0.2], [0.8], [0.3]]).reshape(1,-1,1,1)
#         self.signal = Signal("x", self.signal_data)

#         # Create simple predicate
#         self.predicate = wgp.GreaterThan(self.signal, 0.3)

#         # Create Gurobi model
#         self.model = gp.Model("test_log_constraints")
#         self.model.setParam('OutputFlag', 0)  # Suppress output

#     def test_predicate_log_constraint_adding(self):
#         """Test that predicates can add logarithmic constraints."""
#         initial_constrs = self.model.NumConstrs

#         # Add logarithmic constraints for predicate
#         updated_model, rob_vars = self.predicate.add_constraints(
#             self.model, self.signal, time_ins=0, solve_type='log'
#         )

#         # Should have added constraints
#         assert updated_model.NumConstrs > initial_constrs
#         assert rob_vars is not None
#         assert isinstance(rob_vars, gp.tupledict)

#     def test_always_log_constraint_adding(self):
#         """Test Always operator with logarithmic constraints."""
#         always_formula = wgp.Always(self.predicate, [0, 3])
#         initial_constrs = self.model.NumConstrs

#         # Add logarithmic constraints
#         updated_model, rob_vars = always_formula.add_constraints(
#             self.model, self.signal, time_ins=0, solve_type='log'
#         )

#         # Should have more constraints than basic predicate
#         assert updated_model.NumConstrs > initial_constrs
#         assert rob_vars is not None

#     def test_eventually_log_constraint_adding(self):
#         """Test Eventually operator with logarithmic constraints."""
#         eventually_formula = wgp.Eventually(self.predicate, [0, 2])
#         initial_constrs = self.model.NumConstrs

#         # Add logarithmic constraints
#         updated_model, rob_vars = eventually_formula.add_constraints(
#             self.model, self.signal, time_ins=0, solve_type='log'
#         )

#         # Should add constraints for Eventually operator
#         assert updated_model.NumConstrs > initial_constrs
#         assert rob_vars is not None

#     def test_log_constraints_with_bounds(self):
#         """Test logarithmic constraints with different bounds."""
#         # Test with custom bounds
#         bound_value = 5.0
#         initial_constrs = self.model.NumConstrs

#         updated_model, rob_vars = self.predicate.add_constraints(
#             self.model, self.signal, time_ins=0, solve_type='log', bound=bound_value
#         )

#         # Should add constraints regardless of bound value
#         assert updated_model.NumConstrs > initial_constrs
#         assert rob_vars is not None


# class TestLogConstraintErrorHandling:
#     """Test error handling in logarithmic constraint adding."""

#     def setup_method(self):
#         """Set up test fixtures."""
#         self.signal_data = np.array([[0.5], [1.0], [0.2]])
#         self.signal = Signal("x", self.signal_data)
#         self.predicate = wgp.GreaterThan(self.signal, 0.3)
#         self.model = gp.Model("test_log_errors")
#         self.model.setParam('OutputFlag', 0)

#     def test_log_constraints_invalid_model(self):
#         """Test logarithmic constraints with invalid model."""
#         with pytest.raises((TypeError, AssertionError)):
#             self.predicate.add_constraints(
#                 "not_a_model", self.signal, solve_type='log'
#             )

#     def test_log_constraints_invalid_time(self):
#         """Test logarithmic constraints with invalid time."""
#         with pytest.raises((ValueError, IndexError, AssertionError)):
#             self.predicate.add_constraints(
#                 self.model, self.signal, time_ins=-1, solve_type='log'
#             )

#     def test_log_constraints_time_beyond_signal(self):
#         """Test logarithmic constraints with time beyond signal length."""
#         with pytest.raises((ValueError, IndexError, AssertionError)):
#             self.predicate.add_constraints(
#                 self.model, self.signal, time_ins=10, solve_type='log'
#             )


# class TestLogVsTraditionalConstraints:
#     """Compare logarithmic vs traditional constraint adding."""

#     def setup_method(self):
#         """Set up comparison test fixtures."""
#         self.signal_data = np.array([[0.4], [0.6], [0.3], [0.7]])
#         self.signal = Signal("x", self.signal_data)
#         self.predicate = wgp.GreaterThan(self.signal, 0.35)

#     def test_constraint_count_comparison(self):
#         """Compare constraint counts between log and traditional methods."""
#         # Test traditional constraints
#         model_trad = gp.Model("traditional")
#         model_trad.setParam('OutputFlag', 0)

#         updated_trad, _ = self.predicate.add_constraints(
#             model_trad, self.signal, time_ins=0, solve_type='traditional'
#         )
#         trad_constrs = updated_trad.NumConstrs

#         # Test logarithmic constraints
#         model_log = gp.Model("logarithmic")
#         model_log.setParam('OutputFlag', 0)

#         updated_log, _ = self.predicate.add_constraints(
#             model_log, self.signal, time_ins=0, solve_type='log'
#         )
#         log_constrs = updated_log.NumConstrs

#         # Both should add constraints (counts may differ)
#         assert trad_constrs > 0
#         assert log_constrs > 0

#     def test_temporal_operator_constraint_differences(self):
#         """Test constraint differences for temporal operators."""
#         always_formula = wgp.Always(self.predicate, [0, 2])

#         # Traditional constraints
#         model_trad = gp.Model("always_traditional")
#         model_trad.setParam('OutputFlag', 0)

#         updated_trad, _ = always_formula.add_constraints(
#             model_trad, self.signal, time_ins=0, solve_type='traditional'
#         )

#         # Logarithmic constraints
#         model_log = gp.Model("always_logarithmic")
#         model_log.setParam('OutputFlag', 0)

#         updated_log, _ = always_formula.add_constraints(
#             model_log, self.signal, time_ins=0, solve_type='log'
#         )

#         # Both should successfully add constraints
#         assert updated_trad.NumConstrs > 0
#         assert updated_log.NumConstrs > 0

#         # Logarithmic formulation often requires more variables/constraints
#         # but this is implementation-dependent, so we just check both work


# # class TestComplexLogConstraints:
# #     """Test logarithmic constraints for complex formulas."""

# #     def setup_method(self):
# #         """Set up complex logarithmic test fixtures."""
# #         signal_data = np.array([[0.2], [0.5], [0.8], [0.3], [0.6]])
# #         self.signal = Signal("x", signal_data)

# #         # Create complex nested formula
# #         pred1 = wgp.GreaterThan(self.signal, 0.1)
# #         pred2 = wgp.LessThan(self.signal, 0.9)
# #         and_formula = wgp.And(pred1, pred2)
# #         self.complex_formula = wgp.Eventually(and_formula, [1, 3])

# #         self.model = gp.Model("test_complex_log")
# #         self.model.setParam('OutputFlag', 0)

# #     def test_nested_log_constraints(self):
# #         """Test logarithmic constraints for nested formulas."""
# #         initial_constrs = self.model.NumConstrs

# #         # Add logarithmic constraints for complex formula
# #         signals = (self.signal, self.signal)  # For And operator
# #         updated_model, rob_vars = self.complex_formula.add_constraints(
# #             self.model, signals, time_ins=0, solve_type='log'
# #         )

# #         # Should add multiple constraints for nested structure
# #         assert updated_model.NumConstrs > initial_constrs
# #         assert rob_vars is not None

# #         # Should have substantial constraints due to complexity
# #         assert updated_model.NumConstrs >= 2  # At least some constraints
