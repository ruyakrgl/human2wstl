# Copyright (c) 2025 Regents of University of Michigan
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
import numpy as np
from pywstl.utils import get_signal_shape, get_subformulas


def get_nested_operations_count(formula) -> int:
    """
    Count the number of nested operations in the WSTL formula.

    Args:
        formula: WSTL formula specification

    Returns:
        Number of nested operations in the formula
    """
    if hasattr(formula, "signals"):
        return 0  # No nested operations in predicates
    elif hasattr(formula, "subformula1") and hasattr(formula, "subformula2"):
        count1 = get_nested_operations_count(formula.subformula1)
        count2 = get_nested_operations_count(formula.subformula2)
        return 1 + max(count1, count2)
    elif hasattr(formula, "subformula"):
        return 1 + get_nested_operations_count(formula.subformula)


def get_predicate_robustness(formula, signals, all_values=None) -> np.ndarray:
    """
    Get predicate robustness for all signals from the input dataset.
    Args:
        signals: Signal dataset of shape (N, T, K) or a single Signal object

    Returns:
        Numpy array of all signals
    """
    signal_length, time_length = get_signal_shape(signals)

    if hasattr(formula, "signals"):
        formula.set_weights(signals)
        robs = np.zeros((signal_length, time_length))  # Initialize robustness array
        for t in range(time_length):
            robs[:, t] = formula.robustness(signals, t).flatten()
        if all_values is not None:
            all_values = np.concatenate((all_values, robs))
        else:
            all_values = robs
    elif hasattr(formula, "subformula1") and hasattr(formula, "subformula2"):
        all_values = get_predicate_robustness(formula.subformula1, signals[0], all_values)
        all_values = get_predicate_robustness(formula.subformula2, signals[1], all_values)
    elif hasattr(formula, "subformula"):
        all_values = get_predicate_robustness(formula.subformula, signals, all_values)
    return all_values


def get_max_bound(formula, signals, w_bound) -> float:
    """
    Get maximum bound for log-domain robustness based on formula and signals.

    Args:
        formula: WSTL formula specification
        signals: Signal dataset of shape (N, T, K)
        w_bound: Weight bound (log-domain upper bound) in the optimization problem

    Returns:
        Maximum bound for log robustness
    """
    nested_operations = get_nested_operations_count(formula)
    all_preds = get_predicate_robustness(formula, signals)
    max_log = np.max(np.log(np.abs(all_preds)))
    return w_bound * nested_operations + np.abs(max_log)


def sub2prune(args):
    prune_labels = args["prune_labels"]
    key = args["key"]
    key_map = args["key_map"]
    subrobustness = args["subrobustness"]
    signal_id = args["signal_id"]
    robustness_sign = args["robustness_sign"]

    return _sub2prune(prune_labels, key, key_map, subrobustness, signal_id, robustness_sign)


def _sub2prune(prune_labels, key, key_map, subrobustness, signal_id, robustness_sign):  # NOQA
    """
    Convert subrobustness information to a pruning list.

    Args:
        subrobustness: Dictionary containing subrobustness values

    Returns:
        Pruning list
    """
    key_hash, time_ins = key
    fkey = key_map[0][key_map[1].index(key_hash)]

    if fkey.startswith("G") or fkey.startswith("F"):
        subf = fkey[fkey.find("(") + 1 : fkey.rfind(")")]
        interval = fkey[fkey.find("[") + 1 : fkey.find("]")].split(",")
        subfs = list(subrobustness.keys())

        indices = [s[1] for s in subfs if s[0].startswith(subf)]

        if len(interval) == 2:
            start = int(interval[0]) + time_ins
            end = min(int(interval[1]) + time_ins, max(indices))
        else:
            subfs = list(subrobustness.keys())
            indices = [s[1] for s in subfs if s[0].startswith(subf)]
            start = min(indices) + time_ins
            end = max(indices)

        prune_labels[key] = np.zeros(end - start + 1, dtype=int)
        for t in range(start, end + 1):
            for fk, hk in zip(*key_map):
                if fk == subf:
                    subhash = hk
                    sub = fk
            new_key = (subhash, t)

            if subrobustness[(sub, t)][signal_id] == robustness_sign:
                prune_labels[key][t - start] = 1
                _sub2prune(
                    prune_labels, new_key, key_map, subrobustness, signal_id, robustness_sign
                )

    elif fkey.startswith("("):
        skey1, skey2 = get_subformulas(fkey)
        for fk, hk in zip(*key_map):
            if fk == skey1:
                subhash1 = hk
                sub1 = fk
            if fk == skey2:
                subhash2 = hk
                sub2 = fk

        key1 = (subhash1, time_ins)
        key2 = (subhash2, time_ins)

        prune_labels[key] = np.zeros(2, dtype=int)
        if subrobustness[(sub1, time_ins)][signal_id] == robustness_sign:
            prune_labels[key][0] = 1
            _sub2prune(prune_labels, key1, key_map, subrobustness, signal_id, robustness_sign)
        if subrobustness[(sub2, time_ins)][signal_id] == robustness_sign:
            prune_labels[key][1] = 1
            _sub2prune(prune_labels, key2, key_map, subrobustness, signal_id, robustness_sign)
        else:
            return prune_labels

    return prune_labels
