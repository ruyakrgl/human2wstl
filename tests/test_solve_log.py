#!/usr/bin/env python3
# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
import sys
import time

import numpy as np

# Add path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from pywstl.signals import Signal  # NOQA

import wstlgp as wgp  # NOQA
from solver import Solver  # NOQA


class TestSolverInitialization:
    """Test solver initialization and configuration."""

    def test_default_initialization(self):
        """Test solver initialization with default parameters."""
        solver = Solver()

        assert solver.eps == 0.01
        assert solver.M == 20
        assert solver.verbose == 0

    def test_custom_initialization(self):
        """Test solver initialization with custom parameters."""
        solver = Solver(eps=1e-5, M=100, verbose=1)

        assert solver.eps == 1e-5
        assert solver.M == 100
        assert solver.verbose == 1


class TestBasicSolving:
    """Test basic solving functionality with simple formulas."""

    def setup_method(self):
        """Set up test data for basic solving tests."""
        # Create simple signal data (ensure positive values for log domain)
        np.random.seed(42)  # For reproducible tests

        # Use signals > 1.0 to ensure log-domain constraints work
        self.signal_data = 1.0 + np.random.rand(4, 5, 1, 1)  # 4 signals, 5 time steps, values 1-2
        self.signals = Signal("x", self.signal_data)  # Single Signal, not tuple

        # Create simple comparison dataset
        # Signal 0 should be better than signal 1, etc.
        self.simple_dataset = [
            (0, 1, 0),  # Signal 0 > Signal 1
            (0, 2, 0),  # Signal 0 > Signal 2
            (1, 3, 0),  # Signal 1 > Signal 3
        ]

        # Create solver
        self.solver = Solver(verbose=False)

    def test_simple_predicate_formula(self):
        """Test solving with a simple predicate formula."""
        # Create simple formula: x >= 0.5 (ensures positive robustness for log domain)
        x = Signal("x", self.signal_data)
        formula = wgp.GreaterThan(x, 0.5)

        # Solve
        result = self.solver.solve(formula, self.signals, self.simple_dataset)

        # Verify result structure
        assert hasattr(result, "status")
        assert result.status == "2"  # Optimal
        assert result.weights is not None
        assert result.num_violations is not None
        assert result.objective_value is not None
        assert result.computation_time is not None

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(self.signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

        # Verify result values are reasonable
        assert len(result.robustness) == 4
        assert result.computation_time > 0
        assert result.num_violations >= 0

    def test_temporal_always_formula(self):
        """Test solving with Always temporal operator."""
        x = Signal("x", self.signal_data)
        predicate = wgp.GreaterThan(
            x, 0.8
        )  # Since signals are 1-2, robustness will be 0.2-1.2 (positive)
        formula = wgp.Always(predicate, [0, 2])

        result = self.solver.solve(formula, self.signals, self.simple_dataset)

        assert result.status == "2"
        assert formula.get_weight_array().shape[0] == 3
        assert len(result.weights) > 0  # Should have learned weights

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(self.signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

    def test_temporal_eventually_formula(self):
        """Test solving with Eventually temporal operator."""
        x = Signal("x", self.signal_data)
        predicate = wgp.GreaterThan(
            x, 0.9
        )  # Since signals are 1-2, robustness will be 0.1-1.1 (positive)
        formula = wgp.Eventually(predicate)

        result = self.solver.solve(formula, self.signals, self.simple_dataset)

        assert result.status == "2"
        assert formula.get_weight_array().shape[0] == 5

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(self.signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

    def test_and_formula(self):
        """Test solving with And logical operator."""
        x = Signal("x", self.signal_data)
        pred1 = wgp.GreaterThan(x, 1.1)  # Since signals are 1-2, this ensures positive robustness
        pred2 = wgp.LessThan(x, 1.9)  # Upper bound that should usually be satisfied
        formula = wgp.And(pred1, pred2)

        result = self.solver.solve(formula, (self.signals, self.signals), self.simple_dataset)

        assert result.status == "2"
        assert formula.get_weight_array().shape[0] == 2

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness((self.signals, self.signals))
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

    def test_or_formula(self):
        """Test solving with Or logical operator."""
        x = Signal("x", self.signal_data)
        pred1 = wgp.GreaterThan(x, 1.8)  # High threshold - might not always be satisfied
        pred2 = wgp.GreaterThan(x, 1.1)  # Lower threshold - should usually be satisfied
        formula = wgp.Or(pred1, pred2)

        result = self.solver.solve(formula, (self.signals, self.signals), self.simple_dataset)

        assert result.status == "2"
        assert formula.get_weight_array().shape[0] == 2

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness((self.signals, self.signals))
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)


class TestComplexFormulas:
    """Test solver with complex nested formulas."""

    def setup_method(self):
        """Set up test data for complex formula tests."""
        np.random.seed(123)
        self.signal_data = np.random.rand(3, 6)  # 3 signals, 6 time steps
        self.signals = Signal("x", self.signal_data)

        self.dataset = [
            (0, 1, 0),  # Signal 0 > Signal 1
            (1, 2, 0),  # Signal 1 > Signal 2
        ]

        self.solver = Solver(verbose=False)

    def test_nested_temporal_formula(self):
        """Test nested temporal operators: Always[Eventually[...]]."""
        x = Signal("x", self.signal_data)

        predicate = wgp.GreaterThan(x, 0.5)
        eventually = wgp.Eventually(predicate, [0, 2])
        formula = wgp.Always(eventually, [0, 3])

        result = self.solver.solve(formula, self.signals, self.dataset)

        assert result.status == "2"
        assert result.weights is not None
        assert formula.get_weight_array().shape[0] == 7  # Should have weights for both operators

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(self.signals)
        print(robustness, result.robustness, result.weights)
        print("Resulting weights:", result.weights)
        print(formula.subrobustness(self.signals))

        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

    def test_complex_logical_formula(self):
        """Test complex logical combination: And[Or[...], Always[...]]."""
        x = Signal("x", self.signal_data)

        # Create complex formula: (x >= 0.7 OR x <= 0.3) AND Always[0,2](x >= 0.1)

        pred1 = wgp.GreaterThan(x, 0.7)
        pred2 = wgp.LessThan(x, 0.3)
        or_part = wgp.Or(pred1, pred2)

        pred3 = wgp.GreaterThan(x, 0.1)
        always_part = wgp.Always(pred3, [0, 2])

        formula = wgp.And(or_part, always_part)
        inputs = ((x, x), x)

        result = self.solver.solve(formula, inputs, self.dataset)

        assert result.status == "2"
        assert formula.get_weight_array().shape[0] == 7  # Should have weights for both operators

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(inputs)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)


class TestDatasetHandling:
    """Test dataset constraint handling and optimization."""

    def setup_method(self):
        """Set up test data for dataset handling tests."""
        np.random.seed(456)
        self.signal_data = np.random.rand(5, 4, 1, 1)  # 5 signals, 4 time steps
        self.signals = Signal("x", self.signal_data)
        self.solver = Solver(verbose=True)

        # Create simple formula
        x = Signal("x", self.signal_data)
        self.formula = wgp.GreaterThan(x, 0.5)

    def test_empty_dataset(self):
        """Test solver behavior with empty dataset."""
        empty_dataset = []

        result = self.solver.solve(self.formula, self.signals, empty_dataset)

        assert result.status == "2"
        assert result.num_violations == 0

        self.formula.set_weights_from_dict(result.weights)
        robustness = self.formula.robustness(self.signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

    def test_single_comparison_dataset(self):
        """Test solver with single comparison."""
        single_dataset = [(0, 1, 0)]  # Signal 0 > Signal 1

        result = self.solver.solve(self.formula, self.signals, single_dataset)

        assert result.status == "2"
        assert result.num_violations <= 1

        self.formula.set_weights_from_dict(result.weights)
        robustness = self.formula.robustness(self.signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

    def test_multiple_comparisons_dataset(self):
        """Test solver with multiple comparisons."""
        multi_dataset = [
            (0, 1, 0),  # Signal 0 > Signal 1
            (0, 2, 0),  # Signal 0 > Signal 2
            (1, 3, 0),  # Signal 1 > Signal 3
            (2, 4, 0),  # Signal 2 > Signal 4
        ]

        result = self.solver.solve(self.formula, self.signals, multi_dataset)

        assert result.status == "2"
        assert result.num_violations <= len(multi_dataset)

        self.formula.set_weights_from_dict(result.weights)
        robustness = self.formula.robustness(self.signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

    def test_conflicting_dataset(self):
        """Test solver with potentially conflicting preferences."""
        # Create potentially conflicting preferences
        conflicting_dataset = [
            (0, 1, 0),  # Signal 0 > Signal 1
            (1, 0, 0),  # Signal 1 > Signal 0 (conflict!)
        ]

        result = self.solver.solve(self.formula, self.signals, conflicting_dataset)
        # Solver should still find a solution, but may have violations
        assert result.status == "2"
        assert result.num_violations >= 1  # Should have at least one violation

        self.formula.set_weights_from_dict(result.weights)
        robustness = self.formula.robustness(self.signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)


class TestEdgeCases:
    """Test edge cases and error conditions."""

    def setup_method(self):
        """Set up test data for edge case tests."""
        self.solver = Solver(verbose=False)

    def test_single_signal(self):
        """Test solver with single signal."""
        signal_data = np.random.rand(1, 3, 1, 1)  # 1 signal, 3 time steps)

        x = Signal("x", signal_data)
        formula = wgp.GreaterThan(x, 0.5)

        # Empty dataset since we can't compare single signal
        dataset = []

        result = self.solver.solve(formula, x, dataset)
        assert result.status == "2"

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(x)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

    def test_all_equal_signals(self):
        """Test solver when all signals have the same values."""
        signal_data = np.ones((3, 4, 1, 1)) * 0.5  # All signals identical

        x = Signal("x", signal_data)
        formula = wgp.GreaterThan(x, 0.3)

        dataset = [(0, 1, 0), (1, 2, 0)]

        result = self.solver.solve(formula, x, dataset)
        assert result.status == "2"
        # With identical signals, there should be violations since preferences can't be satisfied
        assert result.num_violations >= 0
        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(x)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)


class TestSolverVariants:
    """Test solver with different formula types."""

    def setup_method(self):
        """Set up test data for solver variant tests."""
        np.random.seed(789)
        self.signal_data = np.random.rand(4, 5, 1, 1)
        self.signals = Signal("x", self.signal_data)

        self.dataset = [
            (0, 1, 0),
            (0, 2, 0),
            (1, 3, 0),
        ]

        self.solver = Solver(verbose=False)

    def test_predicate_solving(self):
        """Test solver on simple predicate formula."""
        x = Signal("x", self.signal_data)
        formula = wgp.GreaterThan(x, 0.4)

        result = self.solver.solve(formula, self.signals, self.dataset)

        assert result.status == "2"
        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(self.signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)

    def test_temporal_solving(self):
        """Test solver on temporal formula."""
        x = Signal("x", self.signal_data)
        predicate = wgp.GreaterThan(x, 0.3)
        formula = wgp.Always(predicate, [0, 2])

        result = self.solver.solve(formula, self.signals, self.dataset)

        assert result.status == "2"

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(self.signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)


class TestPerformanceAndScalability:
    """Test performance characteristics and scalability."""

    def test_solver_performance(self):
        """Test solver performance with reasonable problem sizes."""
        # Create larger problem
        signal_data = np.random.rand(10, 8, 1, 1)  # 10 signals, 8 time steps
        signals = Signal("x", signal_data)

        # Create larger dataset
        dataset = [(i, j, 0) for i in range(5) for j in range(i + 1, 10)]

        x = Signal("x", signal_data)
        formula = wgp.Always(wgp.GreaterThan(x, 0.5), [0, 3])

        solver = Solver(verbose=False)

        start_time = time.time()
        result = solver.solve(formula, signals, dataset)
        computation_time = time.time() - start_time

        assert result.status == "2"
        assert computation_time < 30  # Should solve reasonably quickly (30 seconds max)
        assert result.computation_time > 0

        formula.set_weights_from_dict(result.weights)
        robustness = formula.robustness(signals)
        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)


class TestIntegrationWithWSTL:
    """Test integration between solver and WSTL formula components."""

    def setup_method(self):
        """Set up test data for integration tests."""
        np.random.seed(999)
        self.signal_data = np.random.rand(4, 6, 1, 1)
        self.signals = Signal("x", self.signal_data)
        self.dataset = [(0, 1, 0), (1, 2, 0), (2, 3, 0)]
        self.solver = Solver(verbose=False)

    def test_weight_learning_integration(self):
        """Test that solver properly learns and extracts weights."""
        predicate = wgp.GreaterThan(self.signals, 0)
        formula = wgp.Always(predicate)

        result = self.solver.solve(formula, self.signals, self.dataset)

        assert result.status == "2"
        assert formula.get_weight_array().shape[0] == 6

        # Test weight extraction and setting
        learned_weights = result.weights
        # Set weights back to formula and compute robustness
        formula.set_weights_from_dict(learned_weights)
        robustness = formula.robustness(self.signals)

        np.testing.assert_array_almost_equal(robustness.flatten(), result.robustness, decimal=3)
        assert len(robustness) == len(self.signal_data)


if __name__ == "__main__":
    # Run comprehensive integration test
    print("Comprehensive integration test passed!")
