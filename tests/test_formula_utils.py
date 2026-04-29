#!/usr/bin/env python3
# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
"""Test suite for the formula_utils module."""

import os
import pickle
import sys

import numpy as np
import pytest

sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

from pywstl.signals import Signal  # NOQA

import utils.formula_utils as fu  # NOQA

# ── physics constants mirrored from formula_utils ──────────────────────────
_DPI = 50
_IN2M = 0.4
_SCALE = _DPI * _IN2M  # 20.0
_STOP_CORRECT = 1200  # pixel reference for stop-sign position
_X_STOP = 48 * _DPI * _IN2M  # 960.0  pedestrian crossing pixel reference


# ── helpers for building synthetic pkl data ────────────────────────────────


def _stop_sign_trajs(n: int, t: int, rng: np.random.Generator):
    """Return a stop-sign trajs list with n signals of length t."""
    pixel_pos = [rng.uniform(100, 1100, t) for _ in range(n)]
    pixel_speed = [rng.uniform(50, 350, t) for _ in range(n)]
    return list(zip(pixel_pos, pixel_speed)), pixel_pos, pixel_speed


def _ped_trajs(n_pairs: int, t: int, t_ped: int, rng: np.random.Generator):
    """Return a pedestrian trajs list with n_pairs pairs (→ 2*n_pairs signals)."""
    trajs = []
    for _ in range(n_pairs):
        pair0 = np.zeros((3, t))
        pair0[0] = rng.uniform(0, 200, t)
        pair0[2] = rng.uniform(100, 300, t)
        pair1 = np.zeros((3, t))
        pair1[0] = rng.uniform(0, 200, t)
        pair1[2] = rng.uniform(100, 300, t)
        ped_data = np.ones((1, t_ped))
        trajs.append((pair0, pair1, ped_data))
    return trajs


class TestLoadPreferences:
    def test_stop_sign(self, tmp_path):
        data = [[[i, i + 1] for i in range(50)], [[i + 1, i] for i in range(50)]]
        f = tmp_path / "stop.pkl"
        with open(f, "wb") as fp:
            pickle.dump(data, fp)

        prefs = fu.load_preferences(str(f), "stop_sign")

        assert isinstance(prefs, list)
        assert len(prefs) == 50
        assert all(len(p) == 2 for p in prefs)
        assert prefs == data[0]

    def test_pedestrian(self, tmp_path):
        data = [[i, i + 1] for i in range(50)]
        f = tmp_path / "ped.pkl"
        with open(f, "wb") as fp:
            pickle.dump(data, fp)

        prefs = fu.load_preferences(str(f), "pedestrian")

        assert isinstance(prefs, list)
        assert len(prefs) == 50
        assert all(len(p) == 2 for p in prefs)
        assert prefs == data

    def test_invalid_scenario(self, tmp_path):
        f = tmp_path / "dummy.pkl"
        with open(f, "wb") as fp:
            pickle.dump([], fp)
        with pytest.raises(ValueError):
            fu.load_preferences(str(f), "invalid")


class TestPadSignal:
    def test_pad_shorter(self):
        signal = np.array([1, 2, 3])
        padded = fu.pad_signal(signal, 5)
        np.testing.assert_array_equal(padded, np.array([1, 2, 3, 3, 3]).reshape(1, -1, 1, 1))

    def test_pad_exact(self):
        signal = np.array([1, 2, 3])
        padded = fu.pad_signal(signal, 3)
        np.testing.assert_array_equal(padded, np.array([1, 2, 3]).reshape(1, -1, 1, 1))

    def test_pad_longer(self):
        signal = np.array([1, 2, 3])
        padded = fu.pad_signal(signal, 2)
        np.testing.assert_array_equal(padded, np.array([1, 2, 3]).reshape(1, -1, 1, 1))


class TestGetMaxLengthSignals:
    def test_two_arrays(self):
        arr1 = np.random.rand(3, 25, 1, 1)
        arr2 = np.random.rand(3, 20, 1, 1)
        max1, max2 = fu.get_max_length_signals(arr1, arr2)
        assert max1.shape[1] == 25
        assert max2.shape[1] == 20

    def test_single_array(self):
        arr = np.random.rand(3, 25, 1, 1)
        result = fu.get_max_length_signals(arr)
        assert result.shape[1] == 25


class TestCreateFormula:
    def test_stop_sign_formula_string(self):
        mock_pos = np.random.rand(20).reshape(1, -1, 1, 1)
        mock_speed = np.random.rand(20).reshape(1, -1, 1, 1)
        max_input = ((mock_pos, mock_pos), mock_speed)

        formula = fu.create_formula("stop_sign", max_input)
        assert str(formula) == "G((F(G((p>=0.0)and(p<=3.0))))and(v>=0.0))"

    def test_stop_sign_weights(self):
        mock_pos = np.random.rand(20).reshape(1, -1, 1, 1)
        mock_speed = np.random.rand(20).reshape(1, -1, 1, 1)
        max_input = ((mock_pos, mock_pos), mock_speed)
        formula = fu.create_formula("stop_sign", max_input)

        signals = ((Signal("p", mock_pos), Signal("p", mock_pos)), Signal("v", mock_speed))
        formula.set_weights(signals)

        and_expected = np.array([1.0, 1.0]).reshape(2, 1)
        temporal_expected = np.array([1.0] * 20).reshape(20, 1)
        np.testing.assert_array_equal(formula.weights["(p>=0_0)and(p<=3_0)"], and_expected)
        np.testing.assert_array_equal(
            formula.weights["(F(G((p>=0_0)and(p<=3_0))))and(v>=0_0)"], and_expected
        )
        np.testing.assert_array_equal(formula.weights["G((p>=0_0)and(p<=3_0))"], temporal_expected)
        np.testing.assert_array_equal(
            formula.weights["F(G((p>=0_0)and(p<=3_0)))"], temporal_expected
        )
        np.testing.assert_array_equal(
            formula.weights["G((F(G((p>=0_0)and(p<=3_0))))and(v>=0_0))"], temporal_expected
        )

    def test_pedestrian_not_implemented(self):
        mock = np.random.rand(20).reshape(1, -1, 1, 1)
        with pytest.raises(NotImplementedError):
            fu.create_formula("pedestrian", ((mock, mock), mock))

    def test_invalid_scenario(self):
        mock = np.random.rand(20).reshape(1, -1, 1, 1)
        with pytest.raises(ValueError):
            fu.create_formula("invalid", ((mock, mock), mock))


class TestPreprocessSignals:
    def test_stop_sign_conversion(self, tmp_path):
        rng = np.random.default_rng(0)
        n, t = 5, 20
        trajs, pixel_pos, pixel_speed = _stop_sign_trajs(n, t, rng)

        f = tmp_path / "stop.pkl"
        with open(f, "wb") as fp:
            pickle.dump(trajs, fp)

        pos, v = fu.preprocess_signals(str(f), "stop_sign")

        assert isinstance(pos, list) and isinstance(v, list)
        assert len(pos) == n and len(v) == n
        for i in range(n):
            np.testing.assert_array_almost_equal(pos[i], (_STOP_CORRECT - pixel_pos[i]) / _SCALE)
            np.testing.assert_array_almost_equal(v[i], pixel_speed[i] / _SCALE)
            assert pos[i].shape == v[i].shape
            assert all(pos[i] >= 0) and all(pos[i] <= 60)
            assert all(v[i] >= 0) and all(v[i] <= 20)

    def test_pedestrian_structure(self, tmp_path):
        rng = np.random.default_rng(1)
        n_pairs, t, t_ped = 3, 15, 10
        trajs = _ped_trajs(n_pairs, t, t_ped, rng)

        f = tmp_path / "ped.pkl"
        with open(f, "wb") as fp:
            pickle.dump(trajs, fp)

        pos, v, ped = fu.preprocess_signals(str(f), "pedestrian")

        assert isinstance(pos, list) and isinstance(v, list) and isinstance(ped, list)
        assert len(pos) == 2 * n_pairs
        for i in range(len(pos)):
            assert isinstance(pos[i], np.ndarray)
            assert isinstance(v[i], np.ndarray)
            assert isinstance(ped[i], np.ndarray)
            assert pos[i].shape == v[i].shape
            assert set(ped[i]).issubset({-1.0, 1.0})

    def test_invalid_scenario(self, tmp_path):
        f = tmp_path / "dummy.pkl"
        with open(f, "wb") as fp:
            pickle.dump([], fp)
        with pytest.raises(ValueError):
            fu.preprocess_signals(str(f), "invalid")


class TestCreateInputsStopSign:
    # 8 signals: first 3 have length T_SHORT, rest have T_LONG
    N = 8
    T_SHORT = 15
    T_LONG = 20

    def _make_signals(self):
        rng = np.random.default_rng(2)
        pos = [rng.uniform(0, 30, self.T_SHORT if i < 3 else self.T_LONG) for i in range(self.N)]
        v = [rng.uniform(0, 10, self.T_SHORT if i < 3 else self.T_LONG) for i in range(self.N)]
        return pos, v

    def test_padded(self):
        pos, v = self._make_signals()
        inputs, max_input = fu.create_inputs((pos, v), "stop_sign", padded=True)

        assert isinstance(inputs, tuple) and isinstance(max_input, tuple)
        assert len(inputs) == 2 and len(max_input) == 2
        assert isinstance(inputs[0], tuple) and len(inputs[0]) == 2
        # All signals padded to T_LONG
        assert inputs[1].value.shape == (self.N, self.T_LONG, 1, 1)
        assert inputs[0][0].value.shape == (self.N, self.T_LONG, 1, 1)

    def test_not_padded(self):
        pos, v = self._make_signals()
        inputs, max_input = fu.create_inputs((pos, v), "stop_sign")

        assert isinstance(inputs, list) and len(inputs) == self.N
        assert isinstance(max_input, tuple) and len(max_input) == 2
        assert isinstance(inputs[0], tuple) and len(inputs[0]) == 2
        # First signal has length T_SHORT
        assert inputs[0][1].value.shape == (1, self.T_SHORT, 1, 1)  # speed
        assert inputs[0][0][0].value.shape == (1, self.T_SHORT, 1, 1)  # position

    def test_invalid_scenario(self):
        rng = np.random.default_rng(2)
        pos = [rng.uniform(0, 30, 10) for _ in range(3)]
        v = [rng.uniform(0, 10, 10) for _ in range(3)]
        with pytest.raises(ValueError):
            fu.create_inputs((pos, v), "invalid", padded=True)

    def test_invalid_create_input_signals(self):
        with pytest.raises(ValueError):
            fu.create_input_signals("invalid", np.zeros((1, 10, 1, 1)), np.zeros((1, 10, 1, 1)))


class TestCreateInputsPedestrian:
    N = 8
    T_SHORT = 15
    T_LONG = 20

    def _make_signals(self):
        rng = np.random.default_rng(3)
        t = [self.T_SHORT if i < 3 else self.T_LONG for i in range(self.N)]
        pos = [rng.uniform(0, 30, t[i]) for i in range(self.N)]
        v = [rng.uniform(0, 10, t[i]) for i in range(self.N)]
        ped = [rng.choice([-1.0, 1.0], t[i]) for i in range(self.N)]
        return pos, v, ped

    def test_padded(self):
        pos, v, ped = self._make_signals()
        inputs, max_input = fu.create_inputs((pos, v, ped), "pedestrian", padded=True)

        assert isinstance(inputs, tuple) and isinstance(max_input, tuple)
        assert len(inputs) == 2 and len(max_input) == 2
        assert isinstance(inputs[0], tuple) and len(inputs[0]) == 2
        # inputs = (((ped, pos), (pos, ped)), speed)
        assert inputs[1].value.shape == (self.N, self.T_LONG, 1, 1)  # speed
        assert inputs[0][0][1].value.shape == (self.N, self.T_LONG, 1, 1)  # position

    def test_not_padded(self):
        pos, v, ped = self._make_signals()
        inputs, max_input = fu.create_inputs((pos, v, ped), "pedestrian")

        assert isinstance(inputs, list) and len(inputs) == self.N
        assert isinstance(max_input, tuple) and len(max_input) == 2
        assert isinstance(inputs[0], tuple) and len(inputs[0]) == 2
        # inputs[0] = (((ped, pos), (pos, ped)), speed); first signal has T_SHORT
        assert inputs[0][1].value.shape == (1, self.T_SHORT, 1, 1)  # speed
        assert inputs[0][0][0][0].value.shape == (1, self.T_SHORT, 1, 1)  # ped


class TestCheckConsistency:
    def test_known_consistency(self, tmp_path):
        n = 10
        list_a = [[i, i + 1] for i in range(n)]
        # first 7 match list_a, last 3 are flipped
        list_b = [[i, i + 1] for i in range(7)] + [[i + 1, i] for i in range(7, n)]

        f = tmp_path / "stop.pkl"
        with open(f, "wb") as fp:
            pickle.dump([list_a, list_b], fp)

        consistency = fu.check_preference_consistency(str(f))
        assert isinstance(consistency, float)
        assert consistency == pytest.approx(0.7)

    def test_perfect_consistency(self, tmp_path):
        data = [[[i, i + 1] for i in range(20)]] * 2
        f = tmp_path / "perfect.pkl"
        with open(f, "wb") as fp:
            pickle.dump(data, fp)
        assert fu.check_preference_consistency(str(f)) == pytest.approx(1.0)

    def test_invalid_format_raises(self, tmp_path):
        # Single list (pedestrian format) → not a list of exactly 2
        data = [[i, i + 1] for i in range(10)]
        f = tmp_path / "ped.pkl"
        with open(f, "wb") as fp:
            pickle.dump(data, fp)
        with pytest.raises(ValueError):
            fu.check_preference_consistency(str(f))
