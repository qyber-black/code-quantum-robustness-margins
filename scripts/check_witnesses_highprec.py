#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Recompute every enclosed unsafe witness with independent high-precision
arithmetic.

The Arb replay (verify_xqrm_replay.py, gen_not_pulse_comparison.py)
encloses witness fidelities with ball arithmetic. This check shares no
code with it: mpmath at 50 significant digits, a symmetric
eigendecomposition for each constant CNOT interval, and high-order Taylor
ODE integration (mpmath.odefun) of the laboratory-frame NOT pulses,
including limit control phi' = u, u' = a cos(2 phi). Each recomputed
fidelity must lie below the threshold and, where recorded, below the
recorded upper enclosure. The output records the values for exact later
comparison.

Usage: check_witnesses_highprec.py [EVIDENCE REPORT OUTPUT] [--results DIR]
Defaults: cnot-python/cnot_evidence_0.999.json, verified_cnot_0.999.json
and witness_highprec_0.999.json under DIR (--results, default results/).
"""

from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path

import mpmath as mp

ROOT = Path(__file__).resolve().parents[1]

DIGITS = 50
DT = Fraction(1, 5)


def mpf(value):
    q = Fraction(value)
    return mp.mpf(q.numerator) / q.denominator


def cnot_fidelity(controls, channel, trajectory):
    """Trace amplitude |Tr(CNOT U)|/4 of the CNOT model with a relative offset."""
    pi = mp.pi
    drift = [pi, -pi * mp.mpf(4) / 5, -pi * mp.mpf(6) / 5, pi]
    x1 = [[0, 0, 1, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]]
    x2 = [[0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]]
    unitary = mp.eye(4)
    for step, delta in enumerate(trajectory):
        amps = [mpf(controls[0][step]), mpf(controls[1][step])]
        amps[channel] *= 1 + mpf(delta)
        h = mp.matrix(4, 4)
        for i in range(4):
            h[i, i] = drift[i]
            for j in range(4):
                h[i, j] += amps[0] * x1[i][j] + amps[1] * x2[i][j]
        lam, vec = mp.eigsy(h)
        phase = mp.diag([mp.expj(-mpf(DT) * lam[i]) for i in range(4)])
        unitary = vec * phase * vec.T * unitary
    target = mp.matrix([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]])
    return abs(sum((target * unitary)[i, i] for i in range(4))) / 4


def cnot_witnesses(evidence_path, report_path):
    evidence = json.loads(Path(evidence_path).read_text())
    report = json.loads(Path(report_path).read_text())
    threshold = Fraction(report["threshold"])
    controls = {(c["seed"], c["kind"]): c["controls"] for c in evidence["controllers"]}
    rows = []
    for case in report["cases"]:
        if case["status"] != "verified":
            continue
        channel = int(case["channel"][1]) - 1
        for kind, key in (
            ("nominal", "static_witness"),
            ("robust", "trajectory_witness"),
        ):
            witness = case[key]
            value = cnot_fidelity(
                controls[(case["seed"], kind)], channel, witness["trajectory"]
            )
            upper = mpf(witness["fidelity_upper"])
            rows.append(
                {
                    "seed": case["seed"],
                    "channel": case["channel"],
                    "witness": key,
                    "amplitude": witness["amplitude"],
                    "fidelity": mp.nstr(value, 30),
                    "below_threshold": bool(value < mpf(threshold)),
                    "within_enclosure": bool(value <= upper),
                }
            )
    return str(threshold), rows


def limit_parameters():
    """Root k of J_1 and a = I_1(k)^2 for the limit NOT control."""

    def integrals(k):
        def f(z, weight):
            return weight(z) / mp.sqrt(k + mp.sin(z))

        one = lambda z: 1  # noqa: E731
        lower = -mp.asin(k)
        i1 = mp.quad(lambda z: f(z, one), [0, mp.pi / 2]) + 2 * mp.quad(
            lambda z: f(z, one), [lower, 0]
        )
        j1 = mp.quad(lambda z: f(z, mp.sin), [0, mp.pi / 2]) + 2 * mp.quad(
            lambda z: f(z, mp.sin), [lower, 0]
        )
        return i1, j1

    # The integrands are real on the domain; findroot may carry a zero
    # imaginary part through mpmath's complex intermediates.
    k = mp.re(mp.findroot(lambda k: mp.re(integrals(k)[1]), mp.mpf("0.4624")))
    a = mp.re(integrals(k)[0]) ** 2
    return k, a


def not_fidelity(detuning, limit, switch):
    """|Tr(iX U(1))|/2 for H = u(t) X + delta(t) Z in the laboratory frame.

    State y = (phi, u, U00, U01, U10, U11) with U' = -i H U. The constant
    pulse has u = pi/2; the limit control follows phi' = u, u' = a cos(2 phi).
    """
    if limit is None:
        u0, a = mp.pi / 2, mp.mpf(0)
    else:
        k, a = limit
        u0 = -mp.sqrt(a * k)

    def rhs(t, y, sign):
        phi, u, p, q, r, s = y
        d = sign * detuning
        uu = u if limit is not None else mp.pi / 2
        # H = [[d, uu], [uu, -d]]; U' = -i H U
        dp = -1j * (d * p + uu * r)
        dq = -1j * (d * q + uu * s)
        dr = -1j * (uu * p - d * r)
        ds = -1j * (uu * q - d * s)
        du = a * mp.cos(2 * phi) if limit is not None else mp.mpf(0)
        return [uu, du, dp, dq, dr, ds]

    y = [mp.mpf(0), u0, mp.mpc(1), mp.mpc(0), mp.mpc(0), mp.mpc(1)]
    pieces = [
        (mp.mpf(0), mp.mpf(1) / 2, 1),
        (mp.mpf(1) / 2, mp.mpf(1), -1 if switch else 1),
    ]
    for start, stop, sign in pieces:
        sol = mp.odefun(lambda t, z, sign=sign: rhs(t, z, sign), start, y)
        y = sol(stop)
    phi, u, p, q, r, s = y
    # target -iX: Tr((-iX)^dag U) = i Tr(X U) = i (q + r)
    return abs(1j * (q + r)) / 2, phi


def not_witnesses():
    limit = limit_parameters()
    cases = [
        ("constant", None, "0.071", False),
        ("limit", limit, "0.67", False),
        ("limit", limit, "0.054", True),
    ]
    rows = []
    for name, param, amplitude, switch in cases:
        value, phi = not_fidelity(mpf(amplitude), param, switch)
        rows.append(
            {
                "pulse": name,
                "detuning": amplitude,
                "midtime_sign_switch": switch,
                "fidelity": mp.nstr(value, 30),
                "below_threshold": bool(value < mp.mpf(999) / 1000),
                "final_phase_minus_pi_over_2": mp.nstr(mp.re(phi) - mp.pi / 2, 5),
            }
        )
    nominal, _ = not_fidelity(mp.mpf(0), limit, False)
    return {
        "k": mp.nstr(limit[0], 30),
        "a": mp.nstr(limit[1], 30),
        "limit_nominal_fidelity": mp.nstr(nominal, 30),
        "witnesses": rows,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path, nargs="?")
    parser.add_argument("report", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results",
        help="results tree of the default paths (default: %(default)s)",
    )
    args = parser.parse_args()
    paths = (args.evidence, args.report, args.output)
    if any(p is None for p in paths) and any(p is not None for p in paths):
        parser.error("give all three paths or none")
    cnot = args.results / "cnot-python"
    if args.evidence is None:
        args.evidence = cnot / "cnot_evidence_0.999.json"
        args.report = cnot / "verified_cnot_0.999.json"
        args.output = cnot / "witness_highprec_0.999.json"
    mp.mp.dps = DIGITS
    threshold, cnot = cnot_witnesses(args.evidence, args.report)
    result = {
        "digits": DIGITS,
        "threshold": threshold,
        "cnot": cnot,
        "not_pulse": not_witnesses(),
    }
    failures = [r for r in cnot if not (r["below_threshold"] and r["within_enclosure"])]
    failures += [
        r for r in result["not_pulse"]["witnesses"] if not r["below_threshold"]
    ]
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="ascii")
    if failures:
        raise SystemExit(f"independent check disagrees: {failures}")
    print(
        f"{len(cnot)} CNOT and {len(result['not_pulse']['witnesses'])} NOT witnesses agree"
    )


if __name__ == "__main__":
    main()
