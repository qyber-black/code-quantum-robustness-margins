#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Replay xQRM examples with complex ball arithmetic and rational decisions.

The default is a trace-amplitude replay of the paired CNOT controllers,
``verify_xqrm_replay.py INPUT OUTPUT``. With ``--worst-case CANDIDATES``
(from search_cnot_wc_witnesses.py) the same reversal test uses worst-case
amplitude F_wc = min_psi |<psi|W|psi>|: lower bounds from the Gershgorin
arc of xqrm_certify.worst_case_interval, upper bounds at an explicit
stored state psi, radii with half spread ||u_k X_j||_c = |u_k|
(X_j^2 = I, Tr X_j = 0), equal to the Frobenius speed of the
trace-amplitude replay.
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import hashlib
import json
from pathlib import Path

from flint import acb, acb_mat, arb, ctx

from xqrm_enclosures import (
    angular_budget,
    assembly_corrected_diamond_bound,
    ball,
    bounds,
    evolution,
    fidelity_interval,
)

DT = Fraction(1, 5)
PRECISIONS = (128, 256, 512)
GRID = 1 << 48
MAX_STEPS = 10000
TARGET = acb_mat([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
X = (
    acb_mat([[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]]),
    acb_mat([[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]),
)


def floor_grid(value):
    return Fraction(value * GRID // 1, GRID)


class Cnot:
    def __init__(self, controls, channel):
        self.controls = tuple(tuple(map(Fraction, row)) for row in controls)
        self.channel = channel
        if len(self.controls) != 2 or any(len(row) != 20 for row in self.controls):
            raise ValueError("expected two control rows of 20 coefficients")
        # Each X has traceless Frobenius norm sqrt(4), so its Choi speed
        # integrates to the exact area of the perturbed control.
        self.speed = DT * sum(map(abs, self.controls[channel]))

    def fidelity(self, trajectory):
        return fidelity_interval(abs((TARGET * self.unitary(trajectory)).trace()) / 4)

    def unitary(self, trajectory):
        if len(trajectory) != 20:
            raise ValueError("expected 20 perturbation values")
        drift = arb.pi() * acb_mat(
            [
                [1, 0, 0, 0],
                [0, ball(Fraction(-4, 5)), 0, 0],
                [0, 0, ball(Fraction(-6, 5)), 0],
                [0, 0, 0, 1],
            ]
        )
        generators = []
        for step, delta in enumerate(trajectory):
            amplitudes = [row[step] for row in self.controls]
            amplitudes[self.channel] *= 1 + delta
            hamiltonian = (
                drift + ball(amplitudes[0]) * X[0] + ball(amplitudes[1]) * X[1]
            )
            generators.append(acb(0, -1) * hamiltonian)
        return evolution(generators, DT, 4)

    def worst(self, trajectory):
        """Enclosure (lo, hi) of F_wc and the state psi giving ``hi``."""
        return worst_case_bounds(self.unitary(trajectory))

    def radius(self, lower, threshold):
        if lower <= threshold or self.speed == 0:
            return Fraction(0)
        guarantee = angular_budget(lower, threshold) / ball(self.speed)
        return max(Fraction(0), floor_grid(bounds(guarantee)[0]))


def worst_case_bounds(unitary):
    """Rational (lo, hi) of F_wc for W = CNOT U, and the state behind ``hi``.

    ``lo`` is the Gershgorin-arc lower bound of xqrm_certify; ``hi`` is
    enclosed |<psi|W|psi>| / <psi|psi> at psi = v_1 + v_2, floating Schur
    vectors at the two ends of the shortest spectral arc (minimiser when
    those ends are exact eigenvalues). State returned as exact binary64
    pairs.
    """
    import numpy as np
    from scipy.linalg import schur

    import xqrm_certify as xc

    w = TARGET * unitary
    trace_hi = fidelity_interval(abs(w.trace()) / 4)[1]
    lo = xc.worst_case_interval(xc.Target(TARGET), unitary, trace_hi).lower
    t, q = schur(xc.midpoint(w), output="complex")
    _, _, i_lo, i_hi = xc._arc(np.angle(np.diag(t)))
    psi = q[:, i_lo] + q[:, i_hi]
    p = acb_mat([[xc.cball(v)] for v in psi])
    pd = p.conjugate().transpose()
    value = abs((pd * w * p)[0, 0]) / (pd * p)[0, 0].real
    hi = min(Fraction(1), bounds(value)[1])
    if lo > hi:
        raise ArithmeticError("worst-case bounds cross")
    state = [[repr(float(v.real)), repr(float(v.imag))] for v in psi]
    return lo, hi, state


def static_prefix(model, target, threshold, sign, nominal, evaluate=None):
    evaluate = evaluate or model.fidelity
    centre = Fraction(0)
    interval = nominal
    trace = []
    for _ in range(MAX_STEPS):
        radius = model.radius(interval[0], threshold)
        end = min(target, centre + radius)
        if end <= centre:
            break
        trace.append(
            {
                "centre": str(centre),
                "radius": str(radius),
                "end": str(end),
                "fidelity_lower": str(interval[0]),
            }
        )
        if end == target:
            return trace
        centre = end
        interval = evaluate([sign * centre] * 20)
    return None


def checked_witness(model, trajectory, threshold):
    interval = model.fidelity(trajectory)
    if interval[1] >= threshold:
        return None
    return {
        "trajectory": list(map(str, trajectory)),
        "amplitude": str(max(map(abs, trajectory))),
        "fidelity_upper": str(interval[1]),
    }


def check_pair(nominal, robust, channel, threshold):
    tag = f"X{channel + 1}"
    nom_data, rob_data = nominal["channels"][tag], robust["channels"][tag]
    offsets = [Fraction(s) for s in nom_data["static_witnesses"]]
    trajectory = rob_data["trajectory_witness"]
    robust_estimate = Fraction(rob_data["static_prefix"])
    if not offsets or trajectory is None:
        return {"status": "unresolved", "reason": "missing candidate witness"}
    offset = min(offsets, key=abs)
    if abs(offset) >= robust_estimate:
        return {"status": "unresolved", "reason": "static candidate intervals overlap"}
    static_budget = (abs(offset) + robust_estimate) / 2
    trajectory = list(map(Fraction, trajectory))
    amplitude = max(map(abs, trajectory))

    for precision in PRECISIONS:
        try:
            with ctx.workprec(precision):
                nom = Cnot(nominal["controls"], channel)
                rob = Cnot(robust["controls"], channel)
                nom_lower, _ = nom.fidelity([Fraction(0)] * 20)
                trajectory_radius = nom.radius(nom_lower, threshold)
                if amplitude >= trajectory_radius:
                    continue
                trajectory_budget = (amplitude + trajectory_radius) / 2
                static_witness = checked_witness(nom, [offset] * 20, threshold)
                trajectory_witness = checked_witness(rob, trajectory, threshold)
                if static_witness is None or trajectory_witness is None:
                    continue
                centre = rob.fidelity([Fraction(0)] * 20)
                minus = static_prefix(rob, static_budget, threshold, -1, centre)
                plus = static_prefix(rob, static_budget, threshold, 1, centre)
                if minus is not None and plus is not None:
                    return {
                        "status": "verified",
                        "precision": precision,
                        "static_budget": str(static_budget),
                        "static_witness": static_witness,
                        "static_minus": minus,
                        "static_plus": plus,
                        "trajectory_budget": str(trajectory_budget),
                        "trajectory_radius": str(trajectory_radius),
                        "trajectory_nominal_lower": str(nom_lower),
                        "trajectory_witness": trajectory_witness,
                    }
        except (ArithmeticError, ValueError):
            continue
    return {"status": "unresolved", "reason": "no separating enclosures"}


def checked_worst_witness(model, trajectory, threshold):
    lo, hi, state = model.worst(trajectory)
    if hi >= threshold:
        return None
    return {
        "trajectory": list(map(str, trajectory)),
        "amplitude": str(max(map(abs, trajectory))),
        "fidelity_upper": str(hi),
        "fidelity_lower": str(lo),
        "state": state,
    }


def check_pair_worst(nominal, robust, channel, threshold, candidate):
    """The reversal test of check_pair with F_wc in place of the trace amplitude.

    Static: nominal controller has an enclosed worst-case unsafe uniform
    offset; robust worst-case static prefix covers both signs up to a
    larger budget. Trajectory: robust controller has an enclosed worst-case
    unsafe trajectory with amplitude below the nominal uniform worst-case
    trajectory radius.
    """
    tag = f"X{channel + 1}"
    offset = Fraction(candidate["nominal_static_witness"])
    robust_estimate = Fraction(candidate["robust_static_margin"])
    source = "search"
    trajectory = candidate["robust_trajectory_witness"]
    if trajectory is None:
        source = "stored trace-amplitude witness"
        trajectory = robust["channels"][tag]["trajectory_witness"]
    info = {
        "candidate": {
            "nominal_static_offset": str(offset),
            "robust_static_estimate": str(robust_estimate),
            "trajectory_source": source,
        }
    }
    if trajectory is None:
        return {"status": "unresolved", "reason": "missing candidate witness", **info}
    if abs(offset) >= robust_estimate:
        return {
            "status": "unresolved",
            "reason": "static candidate intervals overlap",
            **info,
        }
    static_budget = (abs(offset) + robust_estimate) / 2
    trajectory = list(map(Fraction, trajectory))
    amplitude = max(map(abs, trajectory))
    reason = "no separating enclosures"

    for precision in PRECISIONS:
        try:
            with ctx.workprec(precision):
                x = X[channel]
                square = (x * x - _eye()).entries()
                if not all(v.is_zero() for v in square) or not x.trace().is_zero():
                    raise ArithmeticError("control is not a traceless involution")
                nom = Cnot(nominal["controls"], channel)
                rob = Cnot(robust["controls"], channel)
                nom_lower = nom.worst([Fraction(0)] * 20)[0]
                trajectory_radius = nom.radius(nom_lower, threshold)
                if amplitude >= trajectory_radius:
                    reason = "trajectory candidate not below the nominal radius"
                    continue
                trajectory_budget = (amplitude + trajectory_radius) / 2
                static_witness = checked_worst_witness(nom, [offset] * 20, threshold)
                trajectory_witness = checked_worst_witness(rob, trajectory, threshold)
                if static_witness is None or trajectory_witness is None:
                    reason = "candidate witness not enclosed below the threshold"
                    continue

                def evaluate(t, rob=rob):
                    return rob.worst(t)[:2]

                centre = evaluate([Fraction(0)] * 20)
                minus = static_prefix(
                    rob, static_budget, threshold, -1, centre, evaluate
                )
                plus = static_prefix(rob, static_budget, threshold, 1, centre, evaluate)
                if minus is not None and plus is not None:
                    return {
                        "status": "verified",
                        "precision": precision,
                        "static_budget": str(static_budget),
                        "static_witness": static_witness,
                        "static_minus": minus,
                        "static_plus": plus,
                        "trajectory_budget": str(trajectory_budget),
                        "trajectory_radius": str(trajectory_radius),
                        "trajectory_nominal_lower": str(nom_lower),
                        "trajectory_witness": trajectory_witness,
                        **info,
                    }
                reason = "static prefix stalled below the budget"
        except (ArithmeticError, ValueError):
            reason = "enclosure failure"
            continue
    return {"status": "unresolved", "reason": reason, **info}


def _eye():
    return acb_mat([[int(i == j) for j in range(4)] for i in range(4)])


def replay_worst(data, candidates):
    if data["model"] != "xqrm-cnot-v1" or candidates["model"] != data["model"]:
        raise ValueError("unexpected model")
    threshold = Fraction(data["threshold"])
    if candidates["threshold"] != data["threshold"] or not 0 < threshold < 1:
        raise ValueError("threshold mismatch or out of range")
    groups = {}
    for controller in data["controllers"]:
        groups.setdefault(controller["seed"], {})[controller["kind"]] = controller
    proposals = {(c["seed"], c["channel"]): c for c in candidates["cases"]}
    cases = []
    for seed, group in sorted(groups.items()):
        if set(group) != {"nominal", "robust"}:
            raise ValueError(f"seed {seed} has no paired controller")
        for channel in range(2):
            tag = f"X{channel + 1}"
            result = check_pair_worst(
                group["nominal"],
                group["robust"],
                channel,
                threshold,
                proposals[(seed, tag)],
            )
            cases.append({"seed": seed, "channel": tag, **result})
    return {
        "threshold": str(threshold),
        "fidelity": "worst-case amplitude over input states",
        "cases": cases,
    }


def analytic_examples():
    with ctx.workprec(PRECISIONS[0]):
        threshold = Fraction(999, 1000)
        # One-qubit overrotation of an exact pi pulse, with trace amplitude.
        # Use the two-dimensional Pauli matrix for the single-qubit model.
        x = acb_mat([[0, 1], [1, 0]])
        rotations = []
        for delta in (Fraction(1, 50), Fraction(3, 100)):
            theta = ball(delta) * arb.pi() / 2
            relative = evolution([acb(0, -1) * theta * x], Fraction(1), 2)
            interval = fidelity_interval(abs(relative.trace()) / 2)
            lo, hi = bounds(theta.cos())
            if interval[1] < lo or hi < interval[0]:
                raise ArithmeticError("unitary enclosure disagrees with cosine")
            rotations.append(interval)
        rates = []
        zero = acb_mat(4, 4)
        if assembly_corrected_diamond_bound(2, zero, zero, 2) != 2:
            raise ArithmeticError("zero assembly residual changed an exact norm bound")
        for gamma in (Fraction(1, 1000), Fraction(11, 10000)):
            g = -2 * ball(gamma)
            diagonal = acb_mat([[0, 0, 0, 0], [0, g, 0, 0], [0, 0, g, 0], [0, 0, 0, 0]])
            channel = evolution([diagonal], Fraction(1), 4)
            interval = fidelity_interval(channel.trace().real / 4)
            lo, hi = bounds((1 + g.exp()) / 2)
            if interval[1] < lo or hi < interval[0]:
                raise ArithmeticError(
                    "channel enclosure disagrees with analytic dephasing"
                )
            rates.append(interval)
        if not rotations[0][0] > threshold > rotations[1][1]:
            raise ArithmeticError("qubit checks failed to separate the threshold")
        if not rates[0][0] > threshold > rates[1][1]:
            raise ArithmeticError("dephasing checks failed to separate the threshold")
    return {
        "qubit": [list(map(str, interval)) for interval in rotations],
        "dephasing": [list(map(str, interval)) for interval in rates],
    }


def replay(data):
    if data["model"] != "xqrm-cnot-v1":
        raise ValueError("unexpected model")
    threshold = Fraction(data["threshold"])
    if not 0 < threshold < 1:
        raise ValueError("threshold must be strictly between zero and one")
    groups = {}
    for controller in data["controllers"]:
        family = controller["kind"]
        if family not in {"nominal", "robust"}:
            raise ValueError(f"unknown family: {family}")
        group = groups.setdefault(controller["seed"], {})
        if family in group:
            raise ValueError("duplicate seed and family")
        group[family] = controller
    cases = []
    for seed, group in sorted(groups.items()):
        if set(group) != {"nominal", "robust"}:
            raise ValueError(f"seed {seed} has no paired controller")
        for channel in range(2):
            result = check_pair(group["nominal"], group["robust"], channel, threshold)
            cases.append({"seed": seed, "channel": f"X{channel + 1}", **result})
    return {
        "threshold": str(threshold),
        "cases": cases,
        "analytic": analytic_examples(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--worst-case",
        type=Path,
        metavar="CANDIDATES",
        help="replay the worst-case amplitude with these floating candidates",
    )
    args = parser.parse_args()
    raw = args.input.read_bytes()
    if args.worst_case is None:
        result = replay(json.loads(raw))
    else:
        candidates_raw = args.worst_case.read_bytes()
        candidates = json.loads(candidates_raw)
        if candidates["input_sha256"] != hashlib.sha256(raw).hexdigest():
            raise ValueError("candidates were searched on a different input")
        result = replay_worst(json.loads(raw), candidates)
        result["candidates_sha256"] = hashlib.sha256(candidates_raw).hexdigest()
    result["input_sha256"] = hashlib.sha256(raw).hexdigest()
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    verified = [
        (row["seed"], row["channel"])
        for row in result["cases"]
        if row["status"] == "verified"
    ]
    print(
        f"Verified {len(verified)} of {len(result['cases'])} pair/channel cases: {verified}"
    )


if __name__ == "__main__":
    main()
