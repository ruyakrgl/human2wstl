# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
MILP Solver for STL Robustness Learning

This module implements solvers for learning WSTL weights from preference data.
It supports log-transform (MILP) approach for optimization.
The solver takes a dataset of signal comparisons and learns formula weights that
best satisfy the preference constraints while minimizing violations.

Classes:
    Solver: Main optimization solver class supporting log (MILP) formulations.
    Naive MIQP is omitted as it is a harder class of problem and MILP formulation
    is the exact reformulation of MIQP.

Example:
    >>> solver = Solver()
    >>> result = solver.solve(formula, signals, dataset)
    >>> logger.info(f"Learned weights: {result.weights}")
"""
import os
import sys
import time

import gurobipy as gp
import numpy as np
from gurobipy import GRB

sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from pywstl.signals import Signal  # NOQA

from utils.errors import Validator  # NOQA
from utils.evaluation_metrics import find_best_sample  # NOQA
from utils.helpers import get_max_bound, get_signal_shape  # NOQA
from utils.logging_config import get_logger, set_log_level  # NOQA
from utils.result_reporting import OptimizationResult  # NOQA
from wstlgp import WSTLFormula  # NOQA

logger = get_logger(__name__)


class Solver:
    def __init__(
        self,
        eps: float = 0.01,
        M: float = 20,
        margin: float = 0.0,
        lambda_margin: float = 0.0,
        lambda_l1: float = 0.0,
        verbose: int | bool = False,
        warm_start: bool = False,
    ) -> None:
        """
        Initialize the solver.

        Parameters:
            eps : float, default=0.01.
                Threshold value for handling strict inequalities.
            M : float, default=20.
                Big M parameter used in optimization constraints.
            margin : float, default=0.0.
                Fixed minimum robustness margin between preferred and
                non-preferred signals. Used when lambda_margin=0.
            lambda_margin : float, default=0.0.
                If > 0, margin becomes a decision variable maximized with
                this weight: obj += -lambda_margin * margin. Overrides
                the fixed margin parameter.
            lambda_l1 : float, default=0.0.
                If > 0, adds L1 regularization on log-weights to the
                objective: obj += lambda_l1 * sum(|log_w_i|). Linearized
                via auxiliary variables, preserving MILP structure.
            verbose : bool, default=False.
                If True, enables verbose output during solving process.
            warm_start : bool, default=False.
                If True, initializes the MILP solver with the best random
                sample (by accuracy) as a starting point.
        """
        if verbose not in [False, 0]:
            set_log_level("INFO")
            self.verbose = 1
        else:
            set_log_level("WARNING")
            self.verbose = 0

        self.warm_start = warm_start
        self.eps = eps
        self.M = M
        self.margin = margin
        self.lambda_margin = lambda_margin
        self.lambda_l1 = lambda_l1

    def _get_weight_vars(self, formula: WSTLFormula, model: gp.Model) -> list:
        """Return all log-weight Gurobi variables added by formula.add_constraints."""
        weight_vars = []
        for key_hash in formula.key_map[1]:
            i = 0
            while True:
                v = model.getVarByName(f"{key_hash}[{i}]")
                if v is None:
                    break
                weight_vars.append(v)
                i += 1
        return weight_vars

    def _add_dataset_constraints(
        self,
        model: gp.Model,
        formula: WSTLFormula,
        signals: tuple | Signal,
        t: int,
        violations: gp.tupledict,
        dataset: list[tuple[int, int, int]],
        margin,
    ) -> gp.Model:
        """
        Add dataset comparison constraints to the optimization model.

        For each comparison (s1, s2, label), the preferred signal (label=0 → s1,
        label=1 → s2) should have strictly higher log-robustness than the other.
        Sign-based branching determines whether to add big-M soft constraints or
        fix the violation variable deterministically.

        Args:
            model: Gurobi optimization model
            violations: Violation variables for soft constraints
            dataset: List of comparison tuples (i, j, preference)
            margin: Minimum robustness gap — either a float (fixed) or a Gurobi
                variable (decision variable, when lambda_margin > 0).
        """
        robustness = formula.robustness(signals)
        rob_signs = np.sign(robustness)
        threshold = self.eps + margin  # works for both float and GRB.Var

        for i, (s1_idx, s2_idx, label) in enumerate(dataset):
            # pref should have strictly higher robustness than other
            pref, other = (s1_idx, s2_idx) if label == 0 else (s2_idx, s1_idx)
            s_pref, s_other = int(rob_signs[pref]), int(rob_signs[other])
            rho_p, rho_o = self.robustness[pref, t], self.robustness[other, t]
            v = violations[i]

            if s_pref == 1 and s_other == 1:
                # Both positive: order log-robustness directly
                model.addConstr(rho_p >= rho_o + threshold - self.M * v)
            elif s_pref == -1 and s_other == -1:
                # Both negative: order negated log-robustness
                model.addConstr(-rho_p >= -rho_o + threshold - self.M * v)
            elif s_pref == 1 and s_other == -1:
                # pref positive, other negative: trivially satisfied
                model.addConstr(v == 0)
            elif s_pref == -1 and s_other == 1:
                # pref negative, other positive: trivially violated
                model.addConstr(v == 1)
            # s == 0 edge case: robustness is exactly zero; objective (min violations)
            # will drive unconstrained violation variables to 0

        return model

    def _add_objective(
        self,
        model: gp.Model,
        dataset: list[tuple[int, int, int]],
        violations: gp.tupledict,
        margin_var=None,
        l1_vars=None,
    ) -> gp.Model:
        """
        Add optimization objective to the model.

        obj = sum(violations)
              - lambda_margin * margin_var   [if margin_var provided]
              + lambda_l1 * sum(l1_vars)     [if l1_vars provided]

        Args:
            model: Gurobi optimization model
            dataset: Comparison dataset
            violations: Violation variables
            margin_var: Gurobi variable for soft margin (optional)
            l1_vars: Gurobi tupledict of L1 aux variables (optional)
        """
        obj = gp.quicksum(violations[i] for i in range(len(dataset)))

        if margin_var is not None:
            obj = obj - self.lambda_margin * margin_var

        if l1_vars is not None:
            obj = obj + self.lambda_l1 * gp.quicksum(l1_vars[i] for i in range(len(l1_vars)))

        model.modelSense = GRB.MINIMIZE
        model.setObjective(obj)
        return model

    def solve(
        self,
        formula: WSTLFormula,
        signals: tuple | Signal,
        dataset: list[tuple[int, int, int]],
        worklimit: float = 300,
        w_range: list = [-2, 2],
    ) -> OptimizationResult:
        """
        Solve STL robustness learning using log-transform MILP approach.

        Args:
            formula: WSTL formula specification
            signals: Signal dataset of shape (N, T, K)
            dataset: List of (s1_idx, s2_idx, label) comparisons
            worklimit: Maximum work units allowed for solving the
            optimization problem. Note that the reason why we use work limit
            is time limit is not deterministic in the sense that wall clock-
            timinig may differ based on machine's load.
                If the work limit is reached, the method will return a result
                with status 'timeout' or 'timeout_nosoln' depending on whether
                a feasible solution was found.

        Returns:
            OptimizationResult with learned weights and statistics

        Notes:
            If debug, the model is saved to a file named "model.lp". This
            allows users to inspect the optimization model's structure and
            constraints in case of issues or for further analysis.
        """
        logger.info(f"Solving for {len(dataset)} comparisons.")

        # Get number of signals
        signal_length, _ = get_signal_shape(signals)

        # Start solution time
        start_time = time.time()

        # Create Gurobi model
        model_name = "LogMILP"
        model = gp.Model(model_name)

        # Dynamically determine bounds for log_robustness
        bound = get_max_bound(formula, signals, w_range[1])
        r_UB = 5 * bound

        add_cstr = time.time()
        model, self.robustness = formula.add_constraints(model, signals, 0, r_UB, w_range)
        logger.info(f"Constraints added in {time.time() - add_cstr:.2f} s.")

        # Violation variables for soft constraints
        violations = model.addVars(len(dataset), vtype=GRB.BINARY, name="viol")

        # Set up margin: decision variable (lambda_margin > 0) or fixed float
        if self.lambda_margin > 0:
            margin_var = model.addVar(lb=0.0, vtype=GRB.CONTINUOUS, name="margin")
            margin = margin_var
        else:
            margin_var = None
            margin = self.margin

        # Set up L1 regularization on log-weights
        if self.lambda_l1 > 0:
            weight_vars = self._get_weight_vars(formula, model)
            l1_vars = model.addVars(len(weight_vars), lb=0.0, vtype=GRB.CONTINUOUS, name="l1_aux")
            for i, wv in enumerate(weight_vars):
                model.addConstr(l1_vars[i] >= wv)
                model.addConstr(l1_vars[i] >= -wv)
        else:
            l1_vars = None

        # Add pairwise comparison constraints
        model = self._add_dataset_constraints(
            model, formula, signals, 0, violations, dataset, margin
        )

        # Add objective function
        model = self._add_objective(model, dataset, violations, margin_var, l1_vars)

        model.setParam("LogToConsole", self.verbose)
        model.setParam("WorkLimit", worklimit)

        model_params = {
            "PreSparsify": 2,
            "Presolve": 2,
            "PreDual": 2,
            "Heuristics": 0.5,
            "NodefileStart": 0.5,
            "MIPFocus": 1,
            "IISMethod": 1,
            "NumericFocus": 3,
        }

        for param_name, value in model_params.items():
            model.setParam(param_name, value)

        logger.info(f"Warm start {self.warm_start}.")
        if self.warm_start:
            warmstart = find_best_sample(
                formula, signals, dataset, w_range=[np.exp(w_range[0]), np.exp(w_range[1])]
            )

            # Apply warm start weights
            for key in warmstart.keys():
                key_hash = formula.key_map[1][formula.key_map[0].index(key)]
                for i in range(len(warmstart[key])):
                    v = model.getVarByName(f"{key_hash}[{i}]")
                    assign_value = np.log(warmstart[key][i])
                    v.Start = assign_value

        # Solve
        model.optimize()

        # End the solution timer
        computation_time = time.time() - start_time
        return self._write_results(
            model, formula, signals, dataset, signal_length, violations, computation_time
        )

    def _write_results(
        self, model, formula, signals, dataset, signal_length, violations, computation_time
    ):
        # Save model for debugging
        if model.status == GRB.INFEASIBLE:
            # Model is infeasible
            logger.warning("Model is infeasible.")

            # Save IIS (Irreducible Infeasible Subsystem) for debugging
            if self.verbose:
                logger.info("Attempting to find Irreducible Infeasible Subsystem (IIS).")
                model.computeIIS()

            return OptimizationResult(status="infeasible", model=model)
        else:
            if model.status == GRB.WORK_LIMIT and model.SolCount == 0:
                logger.info("Work limit reached. No solution found, returning empty.")
                return OptimizationResult(status="timeout_nosoln", model=model)
            else:
                if model.status == GRB.WORK_LIMIT:
                    logger.info("At least one feasible solution found.")
                if model.status == GRB.OPTIMAL:
                    logger.info("Optimal solution found.")

                formula.set_weights(signals)
                robustness = formula.robustness(signals)
                rob_signs = np.sign(robustness)

                weights = formula.get_learned_weights(model)
                num_violations = sum(violations[i].x for i in range(len(dataset)))
                logr_values = [self.robustness[i, 0].x for i in range(signal_length)]
                r_values = np.array(
                    [
                        (rob_signs[i] * np.exp(self.robustness[i, 0].x))
                        for i in range(signal_length)
                    ]
                ).flatten()

                accuracy = 1 - num_violations / len(dataset) if len(dataset) > 0 else 0
                metrics = {"accuracy": accuracy}

            return OptimizationResult(
                status=str(model.status),
                weights=weights,
                num_violations=num_violations,
                metrics=metrics,
                objective_value=model.objVal,
                computation_time=computation_time,
                log_robustness=logr_values,
                robustness=r_values,
                model=model,
            )
