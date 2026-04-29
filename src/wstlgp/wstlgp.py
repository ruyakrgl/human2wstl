# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
WSTL (Weighted Signal Temporal Logic) Gurobi Programming Module

This module implements Weighted Signal Temporal Logic (WSTL) formulas and operators
for use with Gurobi optimization. It provides classes for creating and evaluating
WSTL formulas with support for logarithmic constraint formulations.

Classes:
    WSTLFormula: Base class for all WSTL formulas
    UnaryOperator: Base class for unary temporal operators (Always, Eventually)
    BinaryOperator: Base class for binary logical operators (And, Or)
    Negation: Negation operator (not implemented - requires positive normal form)
    And: Logical conjunction operator
    Or: Logical disjunction operator
    Always: Temporal "always" operator (globally)
    Eventually: Temporal "eventually" operator (finally)
    Predicate: Base class for atomic predicates
    LessThan: Less than or equal predicate (<=)
    GreaterThan: Greater than or equal predicate (>=)
    Equal: Equality predicate (==)
"""
import multiprocessing as mp
import numbers

import gurobipy as gp
import numpy as np
from pywstl import signals, wstlpy

import utils
from utils.logging_config import get_logger

logger = get_logger(__name__)

# ================== CONSTANTS =========================
LARGE_NUMBER = 1e6
LB_LOG = -2
UB_LOG = 2
LB = np.exp(LB_LOG)
UB = np.exp(UB_LOG)

CUTOFF_VALUE = 240


# ================= WSTL FORMULA CLASS =================
class WSTLFormula(wstlpy.WSTLFormula):
    """
    Base class for all WSTL formula objects.

    Attributes:
        rho: Gurobi variables for robustness values.
        key: Unique identifier for the formula's weight.
        weights: Dictionary storing weight values for the formula.

    Methods:
        get_learned_weights: Extract learned weights from the solved model.
        get_weight_vars: Extract weight variables from the Gurobi model.
        add_variables: Add formula variables to the Gurobi model.
        add_constraints: Add formula constraints to the Gurobi model.
        prune: Prune the formula based on the robustness signs.
    """

    def __init__(self, *args, **kwargs):
        """
        Initialize a WSTLFormula instance.
        """
        super().__init__(*args, **kwargs)

    def set_weights_from_dict(self, weights_dict: dict) -> None:
        """Override to handle key disambiguation caused by shared predicates.

        When the same signal appears in multiple branches of a formula, pywstl
        disambiguates duplicate predicate keys by appending underscores (e.g.
        'x>=7_' for the second occurrence of 'x>=7'). The weights dict returned
        by get_learned_weights uses these globally-disambiguated keys, but each
        subformula's .keys list is computed locally and still uses the original
        undisambiguated versions. pywstl's internal validation in
        _set_weights_from_dict then fails because the local keys are not found
        in the dict.

        This override augments the dict with undisambiguated aliases so that
        pywstl's validation passes throughout the recursion. The actual
        weight-setting inside pywstl uses self.key (the global key), which is
        always correct.

        Disambiguation underscores appear as '_)' inside compound keys and as
        a trailing '_' on simple predicate keys.
        """
        extended = dict(weights_dict)
        for key, val in weights_dict.items():
            local_key = key.replace("_)", ")").rstrip("_")
            if local_key not in extended:
                extended[local_key] = val
        super().set_weights_from_dict(extended)

    def get_learned_weights(self, model: gp.Model) -> dict[str, np.ndarray]:
        """
        Extract learned weights from the solved model.

        Args:
            model: Solved Gurobi model

        Returns:
            Dictionary of learned weight values

        Raises:
            TypeError: If model is not a Gurobi Model
            ValueError: If model has not been solved
        """
        utils.errors.Validator._validate_gurobi_model(model)

        learned_weights_dict = {}
        for key_hash in self.key_hashes:
            key = self.keys[self.key_hashes.index(key_hash)]
            learned_weights_dict[key] = np.array([])

        # Find variables in the model that match the dictionary names
        for var in model.getVars():
            matching_indices = [
                self.key_hashes.index(h)
                for h in self.key_hashes
                if var.varName.removeprefix(h)[0] == "["
            ]

            # If there is a match, extract the variable value
            if len(matching_indices) > 0:
                idx = matching_indices[0]
                key = self.keys[idx]
                weight_dict = learned_weights_dict[key]
                val = np.exp(var.x)

                learned_weights_dict[key] = np.append(weight_dict, val)

        return learned_weights_dict

    def prune(self, signal, time_ins):
        """
        Prune the formula based on the robustness signs.

        Args:
            signal: Input signal for the formula
            time_ins: Time instance for constraints

        Returns:
            Pruned formula
        """
        # get robustness sign
        signal_length, _ = utils.helpers.get_signal_shape(signal)

        subrobustness = self.subrobustness(signal, time_ins)
        subrobustness = {k: np.sign(v).flatten() for k, v in subrobustness.items()}
        robustness_sign = subrobustness[(self.key, time_ins)].flatten()

        prune_labels = {i: {} for i in range(signal_length)}

        signal_args = []
        for i in range(signal_length):
            signal_args.append(
                {
                    "prune_labels": {},
                    "key": (self.key_hash, time_ins),
                    "key_map": self.key_map,
                    "subrobustness": subrobustness,
                    "signal_id": i,
                    "robustness_sign": robustness_sign[i],
                }
            )

        if signal_length >= 5:
            logger.info("Using multiprocessing for pruning.")
            num_workers = min(mp.cpu_count(), signal_length)
            with mp.Pool(num_workers) as pool:
                results = pool.map(utils.helpers.sub2prune, signal_args)

                for i, res in enumerate(results):
                    prune_labels[i] = res
        else:
            for i in range(signal_length):
                res = utils.helpers.sub2prune(signal_args[i])
                prune_labels[i] = res

        return prune_labels

    def _add_variables(self, model: gp.Model) -> gp.Model:
        """
        Add formula variables to the Gurobi model.

        Args:
            model: The Gurobi model to which variables are added

        Returns:
            Updated Gurobi model with variables added
        """

        var_name = f"r_{self.key_hash}"
        model.update()

        # Find variables that match our naming pattern
        matching_vars = []
        for var in model.getVars():
            if var_name in var.varName:
                matching_vars.append(model.getVarByName(var.varName))

        if matching_vars:
            self.rho = gp.tupledict()

            for var in matching_vars:
                # Extract indices from variable name
                # (e.g., "rho_formula[0,1]" -> (0,1))
                if "[" in var.varName and "]" in var.varName:
                    indices_str = var.varName.split("[")[-1]
                    indices_str = indices_str.split("]")[0]
                    indices = tuple(map(int, indices_str.split(",")))
                    self.rho[indices] = var

        else:
            raise ValueError(f"No variables found in the model matching pattern {var_name}")

    def add_constraints(
        self,
        model: gp.Model,
        signals: tuple,
        time_ins: int = 0,
        bound=2,
        w_range=[np.exp(-2), np.exp(2)],
    ) -> tuple[gp.Model, gp.tupledict]:
        """
        Add formula constraints to the Gurobi model.

        Args:
            model: The Gurobi model to which constraints are added
            signals: Input signals for the formula
            rob_variable: Robustness variables
            mask: Optional masking for input signals. Should be a list
                of lists, where each inner list contains indices of
                time steps to be masked for each signal.
            time_ins: Time instance for constraints

        Returns:
            Updated Gurobi model with constraints added

        Raises:
            TypeError: If inputs have invalid types
            ValueError: If parameters have invalid values
        """
        # Get the number of signals and their time length
        signal_length, time_length = utils.helpers.get_signal_shape(signals)

        # Validate inputs
        utils.errors.Validator._validate_gurobi_model(model)
        utils.errors.Validator._validate_time_parameter(time_ins, time_length)

        variable_bounds = [-bound, bound]
        horizon = self.get_horizon(signals, time_ins)

        logger.info(f"----- Adding constraints for {self}:")

        prune_list = self.prune(signals, time_ins)
        signal_ids = list(prune_list.keys())
        model = self._add_log_constraints(
            model,
            signals,
            signal_ids,
            prune_list,
            time_ins,
            variable_bounds,
            w_range,
            horizon,
            np.sign(self.robustness(signals, time_ins)),
        )

        logger.info(f"Added constraints for {self}. ------")

        # Add variables to the model
        logger.info(f"----- Adding variables for {self}:")
        self._add_variables(model)
        logger.info(f"Added variables for {self}. ------")
        return model, self.rho

    def get_weight_vars(self, model):
        """
        Extract weight variables from the Gurobi model.

        Args:
            model: The Gurobi model from which to extract weight variables

        Returns:
            A list of Gurobi variables representing weights
        """
        utils.errors.Validator._validate_gurobi_model(model)

        excluded_prefixes = ["r", "sf"]
        weight_vars = []
        for var in model.getVars():
            if not any(var.varName.startswith(prefix) for prefix in excluded_prefixes):
                weight_vars.append(var)
        return weight_vars


class UnaryOperator(WSTLFormula, wstlpy.UnaryOperator):
    """
    Defines Temporal operators in the syntax: Always, Eventually.
    Until is defined separately.

    Attributes:
        self.w_added: Flag to track if weights have been added in the model.
        self.visited_nodes: To track visited (signal_id, time_ins) pairs.

    Methods:
        _add_log_constraints: Adds logarithmic constraints for the temporal operator.
    """

    def __init__(self, subformula: WSTLFormula, interval: list[int] | None = None):
        """
        Initialize a UnaryOperator instance.

        Args:
            subformula: Subformula encapsulated by the temporal operator
            interval: Time interval associated with the temporal operator (optional)

        Raises:
            TypeError: If subformula is not a WSTLFormula
            ValueError: If interval format is invalid
        """
        super().__init__(subformula=subformula, interval=interval)
        self.w_added = False
        self.visited_nodes = set()

    def _add_log_constraints(
        self,
        model: gp.Model,
        signals: signals.Signal,
        signal_ids: int,
        prune_list: list[list[int]],
        time_ins: int,
        variable_bounds: tuple[float, float],
        w_range: list,
        horizon: int,
        robustness_sign: float,
    ) -> gp.Model:
        """
        Add logarithmic constraint for unary operators (Always, Eventually).

        Args::
            model: The Gurobi model.
            signals: Input signals.
            s_id: Signal index.
            prune_list: Pruning information for the formula.
            time_ins: Time instance for constraints.
            variable_bounds: Bounds for robustness variables.
            horizon: Horizon length for the formula.
            robustness_sign: Sign of the robustness value.

        Returns:
            gp.Model: Updated Gurobi model.
        """
        utils.errors.Validator._validate_gurobi_model(model)
        utils.errors.Validator._validate_time_parameter(time_ins)

        # Set the interval for the operator
        _, time_length = utils.helpers.get_signal_shape(signals)
        self.interval.set_interval(time_length)

        prue_info = {i: prune_list[i][(self.key_hash, time_ins)] for i in signal_ids}

        # effective time length
        start = time_ins + self.interval.value[0]
        etl = min(
            self.interval.value[1] - self.interval.value[0] + 1,  # interval length
            time_length - start,
        )

        # First add constraints for the subformula at all relevant time steps
        for tt in range(etl):
            active_signals = [i for i in signal_ids if prue_info[i][tt]]
            ct = start + tt
            model = self.subformula._add_log_constraints(
                model,
                signals,
                active_signals,
                prune_list,
                ct,
                variable_bounds,
                w_range,
                horizon,
                robustness_sign,
            )

        # Then add this operator's constraints
        model = self._add_log_operator_constraints(
            model,
            signals,
            signal_ids,
            prune_list,
            time_ins,
            variable_bounds,
            w_range,
            robustness_sign,
        )
        return model

    def _add_log_operator_variables(
        self, model, signal_list, prune_info, time_ins, variable_bounds, w_range
    ):
        """
        Add variables for Always operator in logarithmic domain.

        Args::
            model (gp.Model): The Gurobi model.
            signal_length (int): Length of the input signals.
            time_length (int): Length of the time dimension.

        Returns:
            gp.Model: Updated Gurobi model with Always operator variables added.
        """
        try:
            self.rho
        except Exception:
            self.rho = {}
            self.wrho = {}

        for signal_id in signal_list:
            if (signal_id, time_ins) not in self.rho.keys():
                self.rho[(signal_id, time_ins)] = model.addVar(
                    ub=variable_bounds[1],
                    lb=variable_bounds[0],
                    name=f"r_{self.key_hash}[{signal_id},{time_ins}]",
                )

                # wrho: robustness values for subformula
                for tp in range(len(prune_info[signal_id])):
                    if prune_info[signal_id][tp]:
                        if (time_ins, signal_id, tp) not in self.wrho.keys():
                            # add sub_rho for all affected signals
                            self.wrho[(time_ins, signal_id, tp)] = model.addVar(
                                ub=variable_bounds[1],
                                lb=variable_bounds[0],
                                name=f"sf_{self.key_hash}[{time_ins},{signal_id},{tp}]",
                            )

        if self.w_added is False:
            self.w = model.addVars(
                len(self.interval), lb=w_range[0], ub=w_range[1], name=f"{self.key_hash}"
            )
            self.w_added = True

        return model

    def _add_log_operator_constraints(
        self,
        model,
        signal,
        signal_ids,
        prune_list,
        time_ins,
        variable_bounds,
        w_range,
        robustness_sign,
    ):
        """
        Add logarithmic constraints for Always operator.

        Args::
            model (gp.Model): The Gurobi model.
            inputs (Signal): Input signals.
            mask (list): List of time steps to be masked.

        Returns:
            gp.Model: Updated Gurobi model.
        """
        prune_info = {i: prune_list[i][(self.key_hash, time_ins)] for i in signal_ids}

        model = self._add_log_operator_variables(
            model, signal_ids, prune_info, time_ins, variable_bounds, w_range
        )
        t_start = time_ins + self.interval.value[0]
        _, time_length = utils.helpers.get_signal_shape(signal)

        etl = min(
            self.interval.value[1] - self.interval.value[0] + 1,  # interval length
            time_length - t_start,
        )

        model.addConstrs(
            (
                self.wrho[(time_ins, signal_id, tp)]
                == self.w[tp] + self.subformula.rho[(signal_id, t_start + tp)]
                for signal_id in signal_ids
                for tp in range(etl)
                if prune_info[signal_id][tp]
                if (signal_id, time_ins) not in self.visited_nodes
            ),
            name=f"cint_{self.key_hash}[{time_ins}]",
        )

        model.addConstrs(
            (
                self.rho[(signal_id, time_ins)]
                == self.gp_operation(
                    self.wrho[(time_ins, signal_id, tp)]
                    for tp in range(etl)
                    if prune_info[signal_id][tp]
                )
                for signal_id in signal_ids
                if robustness_sign[signal_id] == 1
                if (signal_id, time_ins) not in self.visited_nodes
            ),
            name=f"c_{self.key_hash}[{time_ins}]",
        )

        model.addConstrs(
            (
                self.rho[(signal_id, time_ins)]
                == self.gp_negoperation(
                    self.wrho[(time_ins, signal_id, tp)]
                    for tp in range(etl)
                    if prune_info[signal_id][tp]
                )
                for signal_id in signal_ids
                if robustness_sign[signal_id] == -1
                if (signal_id, time_ins) not in self.visited_nodes
            ),
            name=f"c_{self.key_hash}[{time_ins}]",
        )

        for signal_id in signal_ids:
            if (signal_id, time_ins) not in self.visited_nodes:
                self.visited_nodes.add((signal_id, time_ins))

        return model


class BinaryOperator(WSTLFormula, wstlpy.BinaryOperator):
    """
    Defines Logic Operators in the syntax: And, Or.

    Attributes:
        subformula1: Subformula1 operated the binary operator.
        subformula2: Subformula2 operated by the binary operator.
        operation: Placeholder for the specific operation.
            Subclasses must define this attribute to specify the behavior of the operator.

    Methods:
        _add_log_constraints: Adds logarithmic constraints for the
            binary operator.
        _add_log_operator_variables: Adds variables for the binary operator in logarithmic domain.
        _add_log_operator_constraints: Adds logarithmic constraints for the binary operator.
    """

    def __init__(self, subformula1: WSTLFormula, subformula2: WSTLFormula):
        """
        Initialize a BinaryOperator instance.

        Args:
            subformula1: First subformula
            subformula2: Second subformula

        Raises:
            TypeError: If subformulas are not WSTLFormula instances
        """
        super().__init__(subformula1=subformula1, subformula2=subformula2)
        self.w_added = False  # Flag to track if weights have been added in the model
        self.visited_nodes = set()

    def _add_log_constraints(
        self,
        model: gp.Model,
        signals: tuple,
        inp_id: int,
        prune_list: dict,
        time_ins: int,
        variable_bounds: dict,
        w_range,
        horizon: int,
        robustness_sign: int,
    ):
        """
        Add logarithmic constraint for binary operators (And, Or).

        Args::
            model (gp.Model): The Gurobi model.
            inp (tuple): Tuple of input signals for both subformulas.
            mask (List[List[int]]): Optional masking for input signals.

        Returns:
            gp.Model: Updated Gurobi model.
        """
        signal_length, _ = utils.helpers.get_signal_shape(signals)

        prue_info = {
            i: prune_list[i][(self.key_hash, time_ins)]
            for i in range(signal_length)
            if (self.key_hash, time_ins) in prune_list[i].keys()
        }

        # Get active signals for both subformulas
        active_signals0 = [
            i for i in range(signal_length) if i in prue_info.keys() and prue_info[i][0]
        ]
        active_signals1 = [
            i for i in range(signal_length) if i in prue_info.keys() and prue_info[i][1]
        ]

        active_signals_union = list(set(active_signals0) | set(active_signals1))

        # Add constraints for both subformulas
        model = self.subformula1._add_log_constraints(
            model,
            signals[0],
            active_signals0,
            prune_list,
            time_ins,
            variable_bounds,
            w_range,
            horizon,
            robustness_sign,
        )

        model = self.subformula2._add_log_constraints(
            model,
            signals[1],
            active_signals1,
            prune_list,
            time_ins,
            variable_bounds,
            w_range,
            horizon,
            robustness_sign,
        )

        # Add this operator's constraints
        model = self._add_log_operator_constraints(
            model,
            signals,
            active_signals_union,
            prune_list,
            time_ins,
            variable_bounds,
            w_range,
            robustness_sign,
        )

        return model

    def _add_log_operator_variables(self, model, signal_ids, time_ins, variable_bounds, w_range):
        """
        Add variables for And operator in logarithmic domain.

        Args::
            model (gp.Model): The Gurobi model.
            inputs (tuple): Input signals.
            signal_length (int): Length of the input signals.
            time_length (int): Length of the time dimension.
        """
        # Initialize rho, wrho1, and wrho2 dictionaries if they do not exist
        try:
            self.rho
        except Exception:
            self.rho = {}
            self.wrho = {}

        # Add variables for the Or operator

        for signal in signal_ids:
            if (signal, time_ins) not in self.rho.keys():
                # add rho for all affected signals
                self.rho[(signal, time_ins)] = model.addVar(
                    ub=variable_bounds[1],
                    lb=variable_bounds[0],
                    name=f"r_{self.key_hash}[{signal},{time_ins}]",
                )

                # add weighted robustness values for subformulas
                self.wrho[(signal, time_ins, 0)] = model.addVar(
                    ub=variable_bounds[1],
                    lb=variable_bounds[0],
                    name=f"sf1_{self.key_hash}[{signal},{time_ins}]",
                )

                self.wrho[(signal, time_ins, 1)] = model.addVar(
                    ub=variable_bounds[1],
                    lb=variable_bounds[0],
                    name=f"sf2_{self.key_hash}[{signal},{time_ins}]",
                )

        # Add weight variables for Or operator
        if not self.w_added:
            self.w = model.addVars(2, lb=w_range[0], ub=w_range[1], name=f"{self.key_hash}")
            self.w_added = True

        return model

    def _add_log_operator_constraints(
        self,
        model,
        signal,
        signal_ids,
        prune_list,
        time_ins,
        variable_bounds,
        w_range,
        robustness_sign=1,
    ):
        """
        Add logarithmic constraints for And operator.

        Args::
            model (gp.Model): The Gurobi model.
            mask (dict): Mask dictionary for input signals.
            time (int): Current time step.

        Returns:
            gp.Model: Updated Gurobi model.
        """
        # get the mask for the current operator and time step
        prune_info = {i: prune_list[i][(self.key_hash, time_ins)] for i in signal_ids}

        # add variables for the And operator
        model = self._add_log_operator_variables(
            model, signal_ids, time_ins, variable_bounds, w_range
        )

        # add constraints for the And operator
        sf = [self.subformula1, self.subformula2]
        model.addConstrs(
            (
                self.wrho[(signal_id, time_ins, i)] == self.w[i] + sf[i].rho[(signal_id, time_ins)]
                for i in [0, 1]
                for signal_id in signal_ids
                if prune_info[signal_id][i]
                if (signal_id, time_ins) not in self.visited_nodes
            ),
            name=f"cint_{self.key_hash}[{time_ins}]",
        )

        model.addConstrs(
            (
                self.rho[(signal_id, time_ins)]
                == self.gp_operation(
                    self.wrho[(signal_id, time_ins, i)] for i in [0, 1] if prune_info[signal_id][i]
                )
                for signal_id in signal_ids
                if (signal_id, time_ins) not in self.visited_nodes
                if robustness_sign[signal_id] == 1
            ),
            name=f"c_{self.key_hash}[{time_ins}]",
        )

        model.addConstrs(
            (
                self.rho[(signal_id, time_ins)]
                == self.gp_negoperation(
                    self.wrho[(signal_id, time_ins, i)] for i in [0, 1] if prune_info[signal_id][i]
                )
                for signal_id in signal_ids
                if (signal_id, time_ins) not in self.visited_nodes
                if robustness_sign[signal_id] == -1
            ),
            name=f"c_{self.key_hash}[{time_ins}]",
        )

        for signal_id in signal_ids:
            if (signal_id, time_ins) not in self.visited_nodes:
                self.visited_nodes.add((signal_id, time_ins))

        return model


class Negation(WSTLFormula):
    """Defines Negation operator. Negation operator needs one subformula.

    Negation is not directly implemented in the model, and the formula should
    be in positive normal form."""

    def __init__(self, subformula):
        """
        Initialize a Negation instance.

        Args::
            subformula: Subformula to be negated.
        """
        raise NotImplementedError("The formula should be in positive normal form.")

    def add_log_constraint(self, model, inputs):
        raise NotImplementedError(
            "Negation operator does not support logarithmic constraints directly."
        )


class And(BinaryOperator, wstlpy.And):
    """
    Defines "And" operator. And operator needs two subformulas.

    Attributes:
        subformula1: First subformula.
        subformula2: Second subformula.
        operation: gp.min_ - The operation used for conjunction.
    """

    def __init__(self, subformula1: WSTLFormula, subformula2: WSTLFormula):
        """Initialize an And instance."""
        super().__init__(subformula1=subformula1, subformula2=subformula2)

    @property
    def gp_operation(self):
        return gp.min_

    @property
    def gp_negoperation(self):
        return gp.max_


class Or(BinaryOperator, wstlpy.Or):
    """
    Defines Or operator. Or operator needs two subformulas.

    Attributes:
        subformula1: First subformula.
        subformula2: Second subformula.
        operation: gp.max_ - The operation used for disjunction.

    """

    def __init__(self, subformula1: WSTLFormula, subformula2: WSTLFormula):
        """
        Initialize an Or instance.

        Args:
            subformula1: First subformula
            subformula2: Second subformula
        """
        super().__init__(subformula1=subformula1, subformula2=subformula2)

    @property
    def gp_operation(self):
        return gp.max_

    @property
    def gp_negoperation(self):
        return gp.min_


class Always(UnaryOperator, wstlpy.Always):
    """
    Defines Always operator. Always operator needs one subformula and an interval.
    If interval is not defined then it is accepted as [0,inf).

    Attributes:
        subformula: The subformula associated with the Always operator.
        interval: The interval over which the Always operator is evaluated.
        operation: gp.min_ - The operation used for Always.
    """

    def __init__(self, subformula: WSTLFormula, interval: list = None):
        super().__init__(subformula=subformula, interval=interval)

    @property
    def gp_operation(self):
        return gp.min_

    @property
    def gp_negoperation(self):
        return gp.max_


class Eventually(UnaryOperator, wstlpy.Eventually):
    """
    Defines Eventually operator. Eventually operator needs one subformula and an interval.
    If interval is not defined then it is accepted as [0,inf).

    Attributes:
        subformula: The subformula associated with the Eventually operator.
        interval: The interval over which the Eventually operator is evaluated.
        operation: gp.max_ - The operation used for computation.
    """

    def __init__(self, subformula, interval=None):
        super().__init__(subformula=subformula, interval=interval)

    @property
    def gp_operation(self):
        return gp.max_

    @property
    def gp_negoperation(self):
        return gp.min_


class Predicate(WSTLFormula, signals.Predicate):
    """Defines predicates. Predicates are atomic formulas that compare a signal to
    a constant value using a specific operator (e.g., <=, >=, ==)."""

    def __init__(self, signals: signals.Signal, value: float = 0):
        """
        Initialize a Predicate.

        Args:
            signals (Signal): Left-hand side Signal of the predicate.
            value (float): Right-hand side value of the predicate.
        """
        assert isinstance(
            value, numbers.Number
        ), f"value should be a int or float, not {type(value)}."

        super().__init__(signals=signals, value=value)
        self.signals = signals
        self.value = value
        self.visited_nodes = set()

    def _add_log_constraints(
        self,
        model,
        signals,
        signal_ids,
        prune_list,
        time_ins,
        variable_bounds,
        w_range,
        horizon,
        robustness_sign,
    ):
        """
        Add logarithmic constraints for the predicate.

        Args::
            model (gp.Model): The Gurobi model.
            signals (Signal): Input signals.

        Returns:
            gp.Model: Updated Gurobi model.
        """
        utils.errors.Validator._validate_gurobi_model(model)
        utils.errors.Validator._validate_signal_input(signals)
        utils.errors.Validator._validate_time_parameter(time_ins)

        # Add log constraints for the predicate
        model = self._add_log_operator_constraints(
            model, signals, signal_ids, prune_list, time_ins, variable_bounds, robustness_sign
        )
        return model

    def _add_log_operator_variables(self, model, signal_ids, time_ins, variable_bounds):
        """
        Add variables for LessThan predicate in logarithmic domain.

        Args::
            model: The Gurobi model.
            signal_length: Number of signals.
            time_ins: Time instance for constraints.
            variable_bounds: Bounds for the robustness variables.

        Returns:
            gp.Model: Updated Gurobi model with added variables.
        """
        assert isinstance(model, gp.Model), "Model must be a Gurobi model."

        try:
            self.rho
        except Exception:
            self.rho = {}

        # Add rho variable for each signal at the given time instance
        for signal_id in signal_ids:
            if (signal_id, time_ins) not in self.rho.keys():
                self.rho[(signal_id, time_ins)] = model.addVar(
                    ub=variable_bounds[1],
                    lb=variable_bounds[0],
                    name=f"r_{self.key_hash}[{signal_id},{time_ins}]",
                )

        return model

    def _add_log_operator_constraints(
        self, model, signals, signal_ids, prune_list, time_ins, variable_bounds, robustness_sign
    ):
        """
        Add logarithmic constraints for LessThan predicate.

        Args::
            model: The Gurobi model.
            signals: Input signals.
        Returns:
            Updated Gurobi model with added constraints.
        """
        model = self._add_log_operator_variables(model, signal_ids, time_ins, variable_bounds)

        model.addConstrs(
            (
                self.rho[(signal_id, time_ins)]
                == self.log_comparator(signals._value[signal_id, time_ins, 0, 0], self.value)
                for signal_id in signal_ids
                if (signal_id, time_ins) not in self.visited_nodes
            ),
            name=f"c_{self.key_hash}[{time_ins}]",
        )

        for signal_id in signal_ids:
            if (signal_id, time_ins) not in self.visited_nodes:
                self.visited_nodes.add((signal_id, time_ins))

        return model


class LessThan(Predicate, signals.LessThan):
    """Defines the predicate with less than comparison 'signal <= val'."""

    def __init__(self, signals: signals.Signal, value: float):
        super().__init__(signals=signals, value=value)

    def log_comparator(self, signal, value):
        return np.log(np.abs(value - signal))


class GreaterThan(Predicate, signals.GreaterThan):
    """Defines the predicate with greater than comparison 'signal >= val'."""

    def __init__(self, signals: signals.Signal, value: float):
        super().__init__(signals=signals, value=value)

    def log_comparator(self, signal, value):
        return np.log(np.abs(signal - value))


class Equal(Predicate, signals.Equal):
    """Defines the predicate with equality comparison 'signal == val'."""

    def __init__(self, signals: signals.Signal, value: float):
        super().__init__(signals=signals, value=value)

    def log_comparator(self, signal, value):
        # this is tricky, in the non-log domain, equality and GE  shouldn't be the same
        # but as we take abs of all values to ensure positivity, they become the same.
        # Mathematically, and since we prune things and work with the same sign,
        # this is correct.
        return np.log(np.abs(signal - value))
