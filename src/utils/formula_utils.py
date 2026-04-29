# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""
WSTL Formula Utility Functions

This module provides utility functions for working with WSTL formulas, including:
- Signal preprocessing and normalization
- Input signal creation from various data formats
- Formula construction from configurations
- Preference data validation and consistency checking

Key Functions:
    preprocess_signals: Normalize and prepare signal data for optimization
    create_inputs: Convert raw data into Signal objects for WSTL formulas
    create_input_signals: Create signals from trajectory data
    get_formula: Load and construct WSTL formulas from configuration files
    check_preference_consistency: Validate preference data for logical consistency
"""
import os
import pickle
import sys

import numpy as np

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from pywstl.signals import Signal  # NOQA

import wstlgp as wgp  # NOQA
from utils.logging_config import get_logger  # NOQA

logger = get_logger(__name__)


# --- UTILITY FUNCTIONS ---
def pad_signal(signal: np.ndarray, max_length: int) -> np.ndarray:
    """
    Pads the signal with its last element to
    the specified maximum length.

    Args:
        signal: Input signal array.
        max_length: Target maximum length.

    Returns:
        Padded signal array.
    """
    # Create padding array with the last element repeated
    padding_length = max_length - signal.shape[0]
    if padding_length < 0:
        logger.warning(
            f"signal length {signal.shape[0]} >= max_length {max_length}. No padding applied."
        )
        padding_length = 0
    padding = np.full(padding_length, signal[-1])

    # Concatenate signal with padding
    # Add dimensions, we want shape (1, max_length, 1)
    padded_signal = np.concatenate([signal, padding], axis=0).reshape(1, -1, 1, 1)

    return padded_signal


def get_max_length_signals(*signals: np.ndarray) -> tuple:
    """
    Get the maximum length signals for each input signal.

    Args:
        *signals: Variable number of input signal arrays.

    Returns:
        Tuple of maximum value signals.
    """
    max_signals = []
    for signal in signals:
        max_signals.append(signal[0, :, :, :].reshape(1, -1, 1, 1))

    if len(max_signals) == 1:
        return max_signals[0]
    else:
        return tuple(max_signals)


def create_input_signals(
    scenario: str,
    position: np.ndarray,
    speed: np.ndarray,
    pedestrian: np.ndarray = None,
):
    """
    Create input signals and max signal for the specified scenario.

    Args:
        scenario: Scenario for the signals, either 'stop_sign' or 'pedestrian'.
        position: Array representing position signals.
        speed: Array representing speed signals.
        pedestrian: Array representing pedestrian signals for 'pedestrian' scenario.

    Returns:
        Tuple containing input signals and max signal.

    Raises:
        TypeError: If the scenario is not 'stop_sign' or 'pedestrian'.
    """

    if scenario not in ["stop_sign", "pedestrian"]:
        raise ValueError(f"'{scenario}' is not a valid scenario.")

    position_signal = Signal("pos", position)
    speed_signal = Signal("speed", speed)

    max_pos, max_speed = get_max_length_signals(position, speed)

    if pedestrian is not None:
        pedestrian_signal = Signal("ped", pedestrian)
        max_pedestrian = get_max_length_signals(pedestrian)

    if scenario == "stop_sign":
        input_signals = ((position_signal, position_signal), speed_signal)
        max_signal = ((max_pos, max_pos), max_speed)

    else:
        input_signals = (
            ((pedestrian_signal, position_signal), (position_signal, pedestrian_signal)),
            speed_signal,
        )
        max_signal = (((max_pedestrian, max_pos), (max_pos, max_pedestrian)), max_speed)

    return input_signals, max_signal


def create_formula(scenario, max_input):
    """
    Create a WSTL formula for the specified scenario.

    Args:
        scenario: Scenario for the formula, either 'stop_sign' or 'pedestrian'.
        max_input: Tuple of maximum input signals for the scenario.

    Returns:
        formula: The created WSTL formula.

    Raises:
        ValueError: If the scenario is not 'stop_sign' or 'pedestrian'.
        NotImplementedError: If the 'pedestrian' scenario is selected,
    """
    if scenario not in ["stop_sign", "pedestrian"]:
        raise ValueError(f"'{scenario}' is not a valid scenario.")

    if scenario == "stop_sign":
        # Formula: G(FG(0 <= x_stop-x <= 3) & v >= 0)
        # The car eventually stops before stop sign and never backs up.
        s1 = Signal("p", max_input[0][0])
        s2 = Signal("v", max_input[1])

        position_lb = wgp.GreaterThan(s1, 0.0)
        position_ub = wgp.LessThan(s1, 3.0)
        speed_lb = wgp.GreaterThan(s2, 0.0)

        position_bound = wgp.And(position_lb, position_ub)
        position_rule = wgp.Eventually(wgp.Always(position_bound))

        formula = wgp.Always(wgp.And(position_rule, speed_lb))
    else:
        raise NotImplementedError("Pedestrian scenario is not implemented yet.")

    return formula


# --- DATA LOADERS ---
# flake8: noqa: C901
def create_inputs(signals: list, scenario: str, padded=False):
    """
    Create signal inputs suitable for using with wstlpy.

    It transforms signal list into a tuple of arrays (or list of tuple of arrays if not padded).

    Args:
        signals: Signals. List of lists or list of arrays.
        scenario: Either 'stop_sign' or 'pedestrian'.
        padded: If True, function returns an array with the same signal length.
            If False (default), it returns a tuple of lists of arrays.

    Returns:
        input_signals: input signals of the suitable form
        max_signal: the tuple of the suitable form with the maximum time length.

    Note:
        max_signal is required for weight initialization.
    """

    if scenario not in ["stop_sign", "pedestrian"]:
        raise ValueError(f"{scenario} is not a valid scenario.")

    no_signals = len(signals[0])
    if padded:
        padded_pedestrians = None
        padded_positions = None
        padded_speeds = None
        max_length = max([len(p) for p in signals[0]])
        for i in range(no_signals):
            _padded_pos = pad_signal(signals[0][i], max_length)
            if padded_positions is None:
                padded_positions = _padded_pos
            else:
                padded_positions = np.concatenate((padded_positions, _padded_pos), axis=0)

            _padded_speed = pad_signal(signals[1][i], max_length)
            if padded_speeds is None:
                padded_speeds = _padded_speed
            else:
                padded_speeds = np.concatenate((padded_speeds, _padded_speed), axis=0)

            if scenario == "pedestrian":
                _padded_ped = pad_signal(signals[2][i], max_length)
                if padded_pedestrians is None:
                    padded_pedestrians = _padded_ped
                else:
                    padded_pedestrians = np.concatenate((padded_pedestrians, _padded_ped), axis=0)

        input_signals, max_signal = create_input_signals(
            scenario, padded_positions, padded_speeds, padded_pedestrians
        )

    else:
        input_signals = []
        max_time_length = 0
        for i in range(no_signals):
            position = np.array(signals[0][i]).reshape(1, -1, 1, 1)
            speed = np.array(signals[1][i]).reshape(1, -1, 1, 1)

            if scenario == "pedestrian":
                pedestrian = np.array(signals[2][i]).reshape(1, -1, 1, 1)
            else:
                pedestrian = None

            signal_tuple, _ = create_input_signals(scenario, position, speed, pedestrian)
            input_signals.append(signal_tuple)

            time_length = position.shape[1]
            if time_length > max_time_length:
                max_signal = input_signals[i]
                max_time_length = time_length

    return input_signals, max_signal


def preprocess_signals(filename: str, scenario: str):
    """
    Signal data loader function.

    It transforms simulation units to [m] and [m/s] and transforms signals into predicates of
    the form f(x).

    Args:
        filename: The name of the file containing signal data.
        scenario: The scenario type, either "stop_sign" or "pedestrian".

    Returns:
        A tuple of signal data, depending on the scenario:
            For 'stop_sign', (pos, v), where pos is the position signal and v is the speed signal.
            For 'pedestrian', (pos, v, ped), where pos is the position, v is the speed,
            and ped is the pedestrian boolean signal.
    """

    if scenario not in ["stop_sign", "pedestrian"]:
        raise ValueError(f"'{scenario}' is not a valid scenario.")

    with open(filename, "rb") as f:
        trajs = pickle.load(f)

    dpi = 50  # dpi of videos
    in2m = 0.4  # conversion to m

    if scenario == "stop_sign":
        # Parameters related to the simulation
        stop_correct = 1200  # pixel value of correct position

        # Position in the file is the distance from the origin
        # (leftmost part of the simulation screen),
        # now, we change it to the distance to the stop sign.
        all_position = list(zip(*trajs))[0]
        all_speed = list(zip(*trajs))[1]

        position = [
            (stop_correct - np.array(all_position[i])) / (dpi * in2m)
            for i in range(len(all_position))
        ]

        speed = [
            (np.array(all_speed[i])) / (dpi * in2m) for i in range(len(all_speed))
        ]  # conversion to [m/s]

        return position, speed

    elif scenario == "pedestrian":
        # Parameters related to the simulation
        x_stop = 48 * dpi * in2m

        no_pairs = len(trajs)
        pos = (2 * no_pairs) * [[]]
        v = (2 * no_pairs) * [[]]
        ped = (2 * no_pairs) * [[]]

        for i in range(no_pairs):
            # forgot to adjust initial velocity during simulation.
            # this line is to prevent velocity jump.
            trajs[i][0][2][0] = trajs[i][0][2][1]
            trajs[i][1][2][0] = trajs[i][1][2][1]

            pos[i] = (trajs[i][0][0] - x_stop) / dpi / in2m
            pos[i + no_pairs] = (trajs[i][1][0] - x_stop) / dpi / in2m

            v[i] = (trajs[i][0][2]) / dpi / in2m
            v[i + no_pairs] = (trajs[i][1][2]) / dpi / in2m

            ped[i] = -1 * np.ones(max(trajs[i][0].shape[1], trajs[i][1].shape[1]))
            ped[i][: trajs[i][2].shape[1]] = 1
            ped[i + no_pairs] = ped[i]

        return pos, v, ped


def load_preferences(filename: str, scenario: str) -> list:
    """
    Load preferences from the file.

    Args:
        filename: The name of the file containing preference data.
        scenario: The scenario type, either "stop_sign" or "pedestrian".

    Returns:
        raw_preference_data: List of lists. Each inner list is of the form
        [preferred_signal_index, non_preferred_signal_index].
    """
    if scenario not in ["stop_sign", "pedestrian"]:
        raise ValueError(f"'{scenario}' is not a valid scenario.")

    with open(filename, "rb") as f:
        raw_preference_data = pickle.load(f)

    if scenario == "stop_sign":
        return raw_preference_data[0]
    else:
        return raw_preference_data


def check_preference_consistency(filename: str):
    """
    Compute the consistency of the preferences in the file.

    Args:
        filename: The name of the file containing preference data.

    Returns:
        The consistency percentage between two sets of preference data.

    Raises:
        ValueError: If the preference data format is invalid.

    Notes:
        It only works for the stop_sign scenario.
    """
    with open(filename, "rb") as f:
        raw_data = pickle.load(f)

    if not isinstance(raw_data, list) or len(raw_data) != 2:
        raise ValueError("Invalid preference data format to check consistency.")

    consistency = sum([raw_data[0][i] == raw_data[1][i] for i in range(len(raw_data[0]))])

    return consistency / len(raw_data[0])
