"""Shared circuit interface for the two-H-gate experiment."""

from __future__ import annotations

import numpy as np

import baseline
import fusion
from common import validate_state_vector


def validate_case(n_qubits, gate_sequence, fusion_groups):
    """Shared circuit input contract: two distinct H targets, one fusion group.

    Example: n_qubits=20, gate_sequence=[('H', 0), ('H', 5)],
    fusion_groups=[[0, 1]]. Group entries index gates, not qubits.
    More general circuits require additional A/B capabilities and are rejected.
    """
    if type(n_qubits) is not int or not 2 <= n_qubits <= 24:
        raise ValueError("n_qubits must be a Python int between 2 and 24 (not bool)")
    if not isinstance(gate_sequence, (list, tuple)) or len(gate_sequence) != 2:
        raise ValueError("gate_sequence must contain exactly two ('H', target) gates")
    targets = []
    for gate in gate_sequence:
        if (not isinstance(gate, (list, tuple)) or len(gate) != 2
                or not isinstance(gate[0], str) or gate[0] != "H"):
            raise ValueError("Each gate must be ('H', target)")
        target = gate[1]
        if type(target) is not int or not 0 <= target < n_qubits:
            raise ValueError("Gate targets must be Python ints in [0, n_qubits), not bool")
        targets.append(target)
    if targets[0] == targets[1]:
        raise ValueError("The current two-gate fusion requires distinct targets")
    if (not isinstance(fusion_groups, (list, tuple)) or len(fusion_groups) != 1
            or not isinstance(fusion_groups[0], (list, tuple))
            or len(fusion_groups[0]) != 2
            or any(type(i) is not int for i in fusion_groups[0])
            or list(fusion_groups[0]) != [0, 1]):
        raise ValueError("fusion_groups must be [[0, 1]], indexing the two gates")
    return {"n_qubits": n_qubits, "targets": tuple(targets),
            "gate_sequence": [("H", q) for q in targets], "fusion_groups": [[0, 1]]}


def resolve_methods(timing_scope: str = "kernel") -> dict:
    """Return the common (state, q1, q2) entry points for each timing scope.

    Kernel callers must validate the case and state before execution. The
    generic baseline kernel is used for every target pair in kernel mode.
    """
    if timing_scope == "kernel":
        return {"baseline": baseline._baseline_targets_kernel,
                "fusion": fusion._fusion_kernel}
    if timing_scope == "public":
        return {"baseline": baseline.run_baseline_inplace,
                "fusion": fusion.run_fusion_inplace}
    raise ValueError("timing_scope must be kernel or public")


def run_circuit_inplace(
    state: np.ndarray, n_qubits: int, gate_sequence, fusion_groups, *, method: str
) -> None:
    """Execute the same validated circuit via either baseline or fusion.

    The state must contain exactly 2**n_qubits amplitudes. Gate targets use
    least-significant-bit indexing and the state is updated in place.
    """
    case = validate_case(n_qubits, gate_sequence, fusion_groups)
    validate_state_vector(state)
    if state.size != 1 << case["n_qubits"]:
        raise ValueError("state length must equal 2**n_qubits")
    methods = resolve_methods("public")
    if method not in methods:
        raise ValueError("method must be baseline or fusion")
    methods[method](state, *case["targets"])
