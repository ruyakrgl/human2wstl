# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
WSTLGP: Gurobi Backend for PyWSTL

This module extends the PyWSTL library with Gurobi-based optimization support,
including pruning and log-transform MILP encoding.

Usage:
    from pywstl import Signal, wstlpy  # Core library (external pywstl package)
    from wstlgp import WSTLFormula  # Gurobi backend (this module)
"""

# Import Gurobi backend classes and make them available at package level
from pywstl.signals import Signal  # NOQA

from .wstlgp import (  # NOQA
    Always,
    And,
    BinaryOperator,
    Equal,
    Eventually,
    GreaterThan,
    LessThan,
    Or,
    Predicate,
    UnaryOperator,
    WSTLFormula,
)

__all__ = [
    "Signal",
    "WSTLFormula",
    "UnaryOperator",
    "BinaryOperator",
    "Predicate",
    "And",
    "Or",
    "Always",
    "Eventually",
    "GreaterThan",
    "LessThan",
    "Equal",
]
