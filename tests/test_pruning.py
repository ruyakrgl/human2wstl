# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import os
import sys

# Add path for imports
sys.path.append(os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from pywstl.signals import Signal

import utils.errors  # required so wstlgp can access utils.errors.Validator  # NOQA
import wstlgp as wgp
from utils.helpers import sub2prune


def _make_signal(values, T=3):
    """Helper: build a Signal from a list of per-signal scalar values.

    Args:
        values: list of floats, one constant value per signal
        T: number of timesteps (default 3)

    Returns:
        Signal of shape (N, T, 1, 1)
    """
    N = len(values)
    data = np.array([[[[v]] * T] for v in values], dtype=float).reshape(N, T, 1, 1)
    return Signal("x", data)


class TestAndFormulaPruning:
    """Pruning tests for binary And formulas."""

    def test_both_subformulas_positive(self):
        """When both subformulas are satisfied, both should be labelled relevant."""
        # x=0.5: x>=0.3 (pos) and x>=0.1 (pos) → And is pos
        x = _make_signal([0.5, 0.5])
        formula = wgp.And(x >= 0.3, x >= 0.1)
        signals = (x, x)
        formula.set_weights(signals)

        result = formula.prune(signals, 0)

        for sig_id in range(2):
            labels = result[sig_id][(formula.key_hash, 0)]
            np.testing.assert_array_equal(labels, [1, 1])

    def test_first_subformula_determines_sign(self):
        """When the first subformula is negative (overall neg), only it is relevant."""
        # sig0: x=0.2 → x>=0.3 is neg (-0.1), x>=0.1 is pos (0.1) → And is neg
        # sig1: x=0.5 → both pos → And is pos
        x = _make_signal([0.2, 0.5])
        formula = wgp.And(x >= 0.3, x >= 0.1)
        signals = (x, x)
        formula.set_weights(signals)

        result = formula.prune(signals, 0)

        # sig0: overall neg, sub1 is neg → sub1 relevant, sub2 not
        np.testing.assert_array_equal(result[0][(formula.key_hash, 0)], [1, 0])
        # sig1: overall pos, both pos → both relevant
        np.testing.assert_array_equal(result[1][(formula.key_hash, 0)], [1, 1])

    def test_second_subformula_determines_sign(self):
        """When the second subformula is the only negative one, only it is relevant."""
        # sig0: x=0.4 → x>=0.5 is neg (-0.1), x>=0.3 is pos (0.1) → And is neg
        x = _make_signal([0.4, 0.6])
        formula = wgp.And(x >= 0.3, x >= 0.5)
        signals = (x, x)
        formula.set_weights(signals)

        result = formula.prune(signals, 0)

        # sig0: overall neg due to sub2 (x>=0.5 is neg) → sub2 relevant, sub1 not
        np.testing.assert_array_equal(result[0][(formula.key_hash, 0)], [0, 1])
        # sig1: both pos
        np.testing.assert_array_equal(result[1][(formula.key_hash, 0)], [1, 1])

    def test_prune_labels_are_binary(self):
        """Prune labels should only contain 0 or 1."""
        x = _make_signal([0.2, 0.5, 0.8])
        formula = wgp.And(x >= 0.5, x >= 0.3)
        signals = (x, x)
        formula.set_weights(signals)

        result = formula.prune(signals, 0)

        for sig_id in range(3):
            labels = result[sig_id][(formula.key_hash, 0)]
            assert set(labels).issubset({0, 1})


class TestAlwaysFormulaPruning:
    """Pruning tests for Always (G) formulas."""

    def test_all_timesteps_positive(self):
        """When all timesteps satisfy the predicate, all should be relevant."""
        # x=0.5 at all timesteps: x>=0.3 is always pos → G is pos
        x = _make_signal([0.5, 0.5], T=3)
        formula = wgp.Always(x >= 0.3, [0, 2])
        formula.set_weights(x)

        result = formula.prune(x, 0)

        for sig_id in range(2):
            labels = result[sig_id][(formula.key_hash, 0)]
            np.testing.assert_array_equal(labels, [1, 1, 1])

    def test_one_bad_timestep(self):
        """When one timestep violates, only that timestep is relevant."""
        # sig0: x=[0.5, 0.2, 0.5] → x>=0.3 neg at t=1 → G is neg
        # sig1: x=0.5 always → G is pos
        data = np.zeros((2, 3, 1, 1))
        data[0, :, 0, 0] = [0.5, 0.2, 0.5]
        data[1, :, 0, 0] = [0.5, 0.5, 0.5]
        x = Signal("x", data)
        formula = wgp.Always(x >= 0.3, [0, 2])
        formula.set_weights(x)

        result = formula.prune(x, 0)

        # sig0: neg at t=1 → only t=1 (index 1) is relevant
        np.testing.assert_array_equal(result[0][(formula.key_hash, 0)], [0, 1, 0])
        # sig1: all pos → all relevant
        np.testing.assert_array_equal(result[1][(formula.key_hash, 0)], [1, 1, 1])

    def test_label_length_matches_interval(self):
        """The prune label array should have length = interval_end - interval_start + 1."""
        x = _make_signal([0.5], T=6)
        formula = wgp.Always(x >= 0.3, [0, 4])
        formula.set_weights(x)

        result = formula.prune(x, 0)

        labels = result[0][(formula.key_hash, 0)]
        assert len(labels) == 5  # interval [0, 4] → 5 timesteps


class TestEventuallyFormulaPruning:
    """Pruning tests for Eventually (F) formulas."""

    def test_one_positive_timestep(self):
        """When only one timestep satisfies the predicate, only that is relevant."""
        # sig0: x=[0.2, 0.5, 0.2] → x>=0.3 pos only at t=1 → F is pos
        # sig1: x=0.2 always → F is neg
        data = np.zeros((2, 3, 1, 1))
        data[0, :, 0, 0] = [0.2, 0.5, 0.2]
        data[1, :, 0, 0] = [0.2, 0.2, 0.2]
        x = Signal("x", data)
        formula = wgp.Eventually(x >= 0.3, [0, 2])
        formula.set_weights(x)

        result = formula.prune(x, 0)

        # sig0: overall pos due to t=1 → only t=1 relevant
        np.testing.assert_array_equal(result[0][(formula.key_hash, 0)], [0, 1, 0])

    def test_all_negative_timesteps(self):
        """When all timesteps violate, all are relevant (all contribute to failure)."""
        x = _make_signal([0.2], T=3)
        formula = wgp.Eventually(x >= 0.3, [0, 2])
        formula.set_weights(x)

        result = formula.prune(x, 0)

        np.testing.assert_array_equal(result[0][(formula.key_hash, 0)], [1, 1, 1])


class TestNestedFormulaPruning:
    """Pruning tests for nested composite formulas."""

    def test_nested_and_always_neg_due_to_predicate(self):
        """And(G, pred): when pred fails, only the pred branch is labelled relevant."""
        # sig0: x=0.4 → G(x>=0.3,[0,2]) is pos, x>=0.5 is neg → And is neg due to pred
        # sig1: x=0.6 → both pos → And is pos; G recurses to all-ones
        data = np.zeros((2, 3, 1, 1))
        data[0] = 0.4
        data[1] = 0.6
        x = Signal("x", data)
        formula = wgp.And(wgp.Always(x >= 0.3, [0, 2]), x >= 0.5)
        signals = (x, x)
        formula.set_weights(signals)

        result = formula.prune(signals, 0)

        and_hash = formula.key_hash
        # sig0: And is neg; G (sub1) is pos so not relevant; pred (sub2) is neg → relevant
        np.testing.assert_array_equal(result[0][(and_hash, 0)], [0, 1])
        # sig1: And is pos; both relevant → G also recurses, producing its own entry
        np.testing.assert_array_equal(result[1][(and_hash, 0)], [1, 1])

    def test_nested_and_always_neg_due_to_always(self):
        """And(G, pred): when G fails, only the G branch is labelled relevant."""
        # sig0: x=0.2 → G(x>=0.3) is neg, x>=0.1 is pos → And is neg due to G
        data = np.zeros((2, 3, 1, 1))
        data[0] = 0.2  # G fails
        data[1] = 0.5  # both pass
        x = Signal("x", data)
        formula = wgp.And(wgp.Always(x >= 0.3, [0, 2]), x >= 0.1)
        signals = (x, x)
        formula.set_weights(signals)

        result = formula.prune(signals, 0)

        and_hash = formula.key_hash
        # sig0: And neg; G (sub1) is neg → relevant; pred (sub2) is pos → not relevant
        np.testing.assert_array_equal(result[0][(and_hash, 0)], [1, 0])

    def test_nested_prune_recurses_into_relevant_subformulas(self):
        """Pruning should recurse: relevant subformulas should also have prune entries."""
        # sig0: all positive → And is pos → both subs relevant → G recurses
        x = _make_signal([0.6, 0.6], T=3)
        formula = wgp.And(wgp.Always(x >= 0.3, [0, 2]), x >= 0.5)
        signals = (x, x)
        formula.set_weights(signals)

        result = formula.prune(signals, 0)

        and_hash = formula.key_hash
        # And hash is present
        assert (and_hash, 0) in result[0]
        # G hash should also appear since G is relevant and recurses
        g_hash = formula.subformula1.key_hash
        assert (g_hash, 0) in result[0]


class TestSub2PruneWrapper:
    """Tests for the sub2prune dict-unpacking wrapper."""

    def test_sub2prune_matches_direct_prune(self):
        """sub2prune called with the same args as formula.prune should give identical results."""
        x = _make_signal([0.2, 0.5])
        formula = wgp.And(x >= 0.3, x >= 0.1)
        signals = (x, x)
        formula.set_weights(signals)

        # Replicate what formula.prune() does internally for signal 0
        subrobustness = formula.subrobustness(signals, 0)
        subrobustness_signs = {k: np.sign(v).flatten() for k, v in subrobustness.items()}
        robustness_sign = subrobustness_signs[(formula.key, 0)].flatten()

        args = {
            "prune_labels": {},
            "key": (formula.key_hash, 0),
            "key_map": formula.key_map,
            "subrobustness": subrobustness_signs,
            "signal_id": 0,
            "robustness_sign": robustness_sign[0],
        }

        wrapper_result = sub2prune(args)

        # Compare with formula.prune()
        direct_result = formula.prune(signals, 0)

        np.testing.assert_array_equal(
            wrapper_result[(formula.key_hash, 0)],
            direct_result[0][(formula.key_hash, 0)],
        )


class TestMultiprocessingPath:
    """Tests for the multiprocessing vs sequential code paths in formula.prune()."""

    def test_multiprocessing_gives_same_result_as_sequential(self):
        """Results from >=5 signals (multiprocessing) should match <5 (sequential)."""
        # Use the same formula + signals at two different sizes
        vals_small = [0.2, 0.5, 0.6, 0.1]  # 4 signals → sequential
        vals_large = vals_small + [0.3, 0.7]  # 6 signals → multiprocessing

        def run(vals):
            x = _make_signal(vals)
            formula = wgp.And(x >= 0.3, x >= 0.1)
            signals = (x, x)
            formula.set_weights(signals)
            result = formula.prune(signals, 0)
            return [result[i][(formula.key_hash, 0)].tolist() for i in range(len(vals))]

        small = run(vals_small)
        large = run(vals_large)

        # First 4 signals should have identical labels
        assert small == large[:4]
