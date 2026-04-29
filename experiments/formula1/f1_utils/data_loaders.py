# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
Formula 1 Data Loading Utilities

This module provides functions for loading and processing Formula 1 race data
for use in WSTL learning experiments. It handles signal creation and formula
construction specific to F1 lap time prediction tasks.

Key Functions:
    set_signals: Create WSTL signals from F1 race data
    set_formula: Construct the WSTL formula for F1 lap time prediction
    create_arguments: Parse command-line arguments for F1 experiments

The module works with F1 race data including lap times, track positions,
tire compounds, and other telemetry data to create temporal logic formulas
for predicting driver performance.
"""
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

from pywstl.signals import Signal  # NOQA

import wstlgp as wgp  # NOQA

# ---------------------------------------------------------------------------
# Formula configuration registry
#   lb_lap        : lower bound for lap-completion signal (Eventually(lap_no >= lb_lap))
#                   -0.01 => continuous gradient, always positive (OG)
#                    0.9  => forces negative robustness for drivers who DNF early
#   cumulative_dtl: if True, delta_to_lead is a cumulative gap (new);
#                   if False, it is the per-lap difference (legacy/OG)
#   sc_gate_dtl   : if True, DTL constraint is relaxed during safety car laps
#                   Always(Or(safety_car >= lb, dtl <= ub))
#   fix_pit       : if True, replaces the trivially-satisfied pit formula with
#                   Always(Or(safety_car >= lb, pit_times <= ub))
# ---------------------------------------------------------------------------
FORMULA_CONFIGS = {
    "v1": {
        "lb_lap": -0.01,
        "cumulative_dtl": False,
        "sc_gate_dtl": False,
        "fix_pit": False,
        "drop_lap": False,
    },  # OG
    "v2": {
        "lb_lap": 0.90,
        "cumulative_dtl": False,
        "sc_gate_dtl": False,
        "fix_pit": False,
        "drop_lap": False,
    },  # changed completion
    "v3": {
        "lb_lap": -0.01,
        "cumulative_dtl": True,
        "sc_gate_dtl": False,
        "fix_pit": False,
        "drop_lap": False,
    },  # changed DTL
    "v4": {
        "lb_lap": 0.90,
        "cumulative_dtl": True,
        "sc_gate_dtl": False,
        "fix_pit": False,
        "drop_lap": False,
    },  # both changes
    "v5": {
        "lb_lap": -0.01,
        "cumulative_dtl": True,
        "sc_gate_dtl": True,
        "fix_pit": False,
        "drop_lap": False,
    },  # v3 + SC gate on DTL
    "v5_nolap": {
        "lb_lap": -0.01,
        "cumulative_dtl": True,
        "sc_gate_dtl": True,
        "fix_pit": False,
        "drop_lap": True,
    },  # v5 − formula_lap
    "v6": {
        "lb_lap": -0.01,
        "cumulative_dtl": True,
        "sc_gate_dtl": False,
        "fix_pit": True,
        "drop_lap": False,
    },  # v3 + fixed pit
    "v7": {
        "lb_lap": -0.01,
        "cumulative_dtl": True,
        "sc_gate_dtl": True,
        "fix_pit": True,
        "drop_lap": False,
    },  # v3 + both
}


def parse_arguments():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Run complete F1 experiment pipeline")
    parser.add_argument("--race", type=str, required=True, help="Race name (e.g., Monza)")
    parser.add_argument(
        "--train_years",
        type=int,
        nargs="+",
        required=True,
        help="Training years (e.g., 2021 2022 2024)",
    )
    parser.add_argument("--test_year", type=int, required=True, help="Test year (e.g., 2025)")
    parser.add_argument(
        "--dnf",
        type=str,
        choices=["remove", "keep"],
        default="remove",
        help="How to handle DNF (Did Not Finish) drivers",
    )
    parser.add_argument(
        "--rs_repeats", type=int, default=100, help="Number of repeats for random sampling"
    )
    parser.add_argument(
        "--rs_samples",
        type=int,
        default=50,
        help="Number of samples per repeat for random sampling",
    )
    parser.add_argument(
        "--milp_worklimit",
        type=int,
        default=3600,
        help="Work limit for MILP solver in Gurobi work units (default: 3600)",
    )
    parser.add_argument(
        "--milp_margin",
        type=float,
        default=0.0,
        help="Minimum robustness margin between preferred and non-preferred signals (default: 0.0)",
    )
    parser.add_argument(
        "--lambda_margin",
        type=float,
        default=0.0,
        help="Weight for soft max-margin objective. If > 0, margin becomes a decision variable (default: 0.0)",
    )
    parser.add_argument(
        "--lambda_l1",
        type=float,
        default=0.0,
        help="Weight for L1 regularization on log-weights (default: 0.0)",
    )
    parser.add_argument(
        "--visualize", action="store_true", default=False, help="Generate visualizations"
    )
    parser.add_argument(
        "--formula_config",
        type=str,
        choices=list(FORMULA_CONFIGS.keys()),
        default="v1",
        help="Formula configuration to use (v1=OG, v3=cumulative DTL, v5=+SC gate, v5_nolap=v5-lap, ...)",
    )
    parser.add_argument(
        "--formulas",
        type=str,
        nargs="+",
        choices=list(FORMULA_CONFIGS.keys()),
        default=None,
        help="Formula configs to sweep in formula_analysis.py (default: v3 v5 v6 v7)",
    )
    return parser.parse_args()


def set_signals(data, T=None) -> tuple[Signal, Signal, Signal, Signal, Signal, Signal, Signal]:
    """
    Define the signals from the data.

    Args:
        data: Data object containing the relevant fields.
    Returns:
        Tuple of Signal objects: (lap_no, position, normalized_lap_times, pit_times, delta_lap_times, safety_car, delta_to_lead)
    """
    if T is not None:
        lap_no = Signal("LapNumber", data.lap_no[:, :T])
        position = Signal("Position", data.position[:, :T])
        normalized_lap_times = Signal("NormalizedLapTimes", data.lap_time[:, :T])
        pit_times = Signal("PitTime", data.pit_time[:, :T])
        delta_lap_times = Signal("DeltaLapTimes", data.delta_lap_time[:, :T])
        safety_car = Signal("SafetyCar", data.safety_car[:, :T])
        delta_to_lead = Signal("DeltaToLead", data.delta_to_lead[:, :T])
    else:
        lap_no = Signal("LapNumber", data.lap_no)
        position = Signal("Position", data.position)
        normalized_lap_times = Signal("NormalizedLapTimes", data.lap_time)
        pit_times = Signal("PitTime", data.pit_time)
        delta_lap_times = Signal("DeltaLapTimes", data.delta_lap_time)
        safety_car = Signal("SafetyCar", data.safety_car)
        delta_to_lead = Signal("DeltaToLead", data.delta_to_lead)

    return (
        lap_no,
        position,
        normalized_lap_times,
        pit_times,
        delta_lap_times,
        safety_car,
        delta_to_lead,
    )


def set_formula(
    data, T=None, lb_lap=-0.01, sc_gate_dtl=False, fix_pit=False, drop_lap=False
) -> tuple[wgp.WSTLFormula, tuple]:
    """
    Define the WSTL formula and its inputs.

    Args:
        data: Data object containing the relevant fields.
        T: Optional time horizon (number of laps to use).
        lb_lap: Lower bound for the lap-completion sub-formula.
                -0.01 => always positive, continuous gradient (OG).
                 0.9  => negative robustness for early DNFs.
        sc_gate_dtl: If True, relax the DTL constraint during safety car laps:
                     Always(Or(safety_car >= lb, dtl <= ub)).
        fix_pit: If True, replace the trivially-satisfied pit formula with
                 Always(Or(safety_car >= lb, pit_times <= ub)).
        drop_lap: If True, omit the formula_lap sub-formula entirely
                  (least effective sub-formula per RS ablation study).

    Returns:
        formula (wgp.Formula): The defined WSTL formula.
        inputs (tuple): Tuple of signals used as inputs to the formula.
    """
    (
        lap_no,
        position,
        normalized_lap_times,
        pit_times,
        delta_lap_times,
        safety_car,
        delta_to_lead,
    ) = set_signals(data, T)

    # since signals are normalized, bounds in [0,1] achieves positive robustness
    lb = lb_lap
    ub = 1.01

    # Create separate Signal objects for each safety_car use to avoid pywstl
    # weight-name disambiguation (_/__ suffix) which causes train/test key mismatches.
    sc_data = data.safety_car[:, :T] if T is not None else data.safety_car
    safety_car_dtl = Signal("SafetyCarDTL", sc_data)
    safety_car_pit = Signal("SafetyCarPit", sc_data)

    formula_init_pos = wgp.Always(wgp.LessThan(position, ub), [0, 1])
    formula_lap = wgp.Eventually(wgp.GreaterThan(lap_no, lb))
    formula_times = wgp.Always(
        wgp.Or(wgp.GreaterThan(safety_car, lb), wgp.LessThan(normalized_lap_times, ub))
    )

    if sc_gate_dtl:
        # Relax DTL constraint during safety car laps (reduces SC-induced noise)
        formula_delta_to_lead = wgp.Always(
            wgp.Or(wgp.GreaterThan(safety_car_dtl, lb), wgp.LessThan(delta_to_lead, ub))
        )
        dtl_inputs = (safety_car_dtl, delta_to_lead)
    else:
        formula_delta_to_lead = wgp.Always(wgp.LessThan(delta_to_lead, ub))
        dtl_inputs = delta_to_lead

    if fix_pit:
        # SC-gated pit: a slow pit stop is only penalized under green flag
        formula_pit = wgp.Always(
            wgp.Or(wgp.GreaterThan(safety_car_pit, lb), wgp.LessThan(pit_times, ub))
        )
        pit_inputs = (safety_car_pit, pit_times)
    else:
        # OG: trivially satisfied (kept for backward compatibility)
        formula_pit = wgp.Always(wgp.Or(wgp.LessThan(pit_times, lb), wgp.LessThan(pit_times, ub)))
        pit_inputs = (pit_times, pit_times)

    if drop_lap:
        formula1 = wgp.And(
            wgp.And(formula_init_pos, formula_delta_to_lead),
            wgp.And(formula_times, formula_pit),
        )
        formula1_inputs = (
            (position, dtl_inputs),
            ((safety_car, normalized_lap_times), pit_inputs),
        )
    else:
        formula1 = wgp.And(
            wgp.And(formula_init_pos, formula_delta_to_lead),
            wgp.And(wgp.And(formula_lap, formula_times), formula_pit),
        )
        formula1_inputs = (
            (position, dtl_inputs),
            ((lap_no, (safety_car, normalized_lap_times)), pit_inputs),
        )

    return formula1, formula1_inputs
