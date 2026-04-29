# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Module for reporting results of the WSTL weight synthesis problems.

This module provides functionality to report and log the results obtained
from the WSTL weight synthesis optimization process.

"""

from dataclasses import dataclass

import numpy as np
from gurobipy import Model


@dataclass
class OptimizationResult:
    """
    Represents the results obtained from an optimization process.

    Attributes:
        status: The status of the optimization process ('optimal', 'infeasible', 'timeout').
        log_weights: Logarithmic weights of WSTL formula, if applicable.
        weights: Weights of WSTL formula.
        num_violations: The number of pairwise order violations observed.
        objective_value: The value of the objective function after optimization.
        computation_time: Time taken to complete the optimization process.
        log_robustness: Logarithmic robustness values computed during optimization.
        robustness: Robustness values computed during optimization.
        model: The optimization model used in the process.
    """

    status: str
    log_weights: dict[str, np.ndarray] | None = None
    weights: dict[str, np.ndarray] | None = None
    num_violations: float | None = None
    metrics: dict[str, float] | None = None
    objective_value: float | None = None
    computation_time: float | None = None
    log_robustness: list | None = None
    robustness: list | None = None
    model: Model | None = None
