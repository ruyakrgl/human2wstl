# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
import pickle
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "src")))

import wstlgp as wgp  # NOQA


def set_formula(x, y):
    """Define the STL formula for the robotics experiment"""
    A = np.array([[7, 9], [1, 3]])
    B = np.array([[1, 3], [7, 9]])
    C = np.array([[7, 9], [7, 9]])
    U = np.array([[3, 6], [3, 6]])
    Bound = np.array([[0, 10], [0, 10]])

    inA = wgp.And(
        wgp.And(wgp.GreaterThan(x, A[0, 0]), wgp.LessThan(x, A[0, 1])),
        wgp.And(wgp.GreaterThan(y, A[1, 0]), wgp.LessThan(y, A[1, 1])),
    )

    inB = wgp.And(
        wgp.And(wgp.GreaterThan(x, B[0, 0]), wgp.LessThan(x, B[0, 1])),
        wgp.And(wgp.GreaterThan(y, B[1, 0]), wgp.LessThan(y, B[1, 1])),
    )

    inC = wgp.And(
        wgp.And(wgp.GreaterThan(x, C[0, 0]), wgp.LessThan(x, C[0, 1])),
        wgp.And(wgp.GreaterThan(y, C[1, 0]), wgp.LessThan(y, C[1, 1])),
    )

    inBound = wgp.And(
        wgp.And(wgp.GreaterThan(x, Bound[0, 0]), wgp.LessThan(x, Bound[0, 1])),
        wgp.And(wgp.GreaterThan(y, Bound[1, 0]), wgp.LessThan(y, Bound[1, 1])),
    )

    safe = wgp.Or(
        wgp.Or(wgp.LessThan(x, U[0, 0]), wgp.GreaterThan(x, U[0, 1])),
        wgp.Or(wgp.LessThan(y, U[1, 0]), wgp.GreaterThan(y, U[1, 1])),
    )

    visitAorB = wgp.Eventually(wgp.Or(inA, inB), [0, 10])
    visitC = wgp.Eventually(wgp.Always(inC, [0, 10]), [10, 20])
    inBounds = wgp.Always(inBound, [0, 20])
    alwaysSafe = wgp.Always(safe, [0, 20])

    formula = wgp.And(wgp.And(visitAorB, visitC), wgp.And(inBounds, alwaysSafe))

    return formula


def set_signals(x, y):
    """Define the signals for the robotics experiment"""
    signal_in = ((x, x), (y, y))
    signal_AB = (signal_in, signal_in)
    signals = ((signal_AB, signal_in), (signal_in, signal_in))

    return signals


def load_preferences(filename):
    """Load user preferences from a file"""
    with open(filename, "rb") as f:
        preference_data = pickle.load(f)
    return preference_data


def load_trajectories(filename):
    """Load robot trajectories from a file"""
    with open(filename, "rb") as f:
        trajectory = pickle.load(f)
    return trajectory
