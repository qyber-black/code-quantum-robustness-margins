#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Floating candidates for the worst-case CNOT ranking-reversal replay.

Each paired controller and channel of the frozen
cnot_evidence_<FT>.json. Candidates use the worst-case-over-inputs
amplitude F_wc = min_psi |<psi|CNOT' U|psi>| in place of the trace
amplitude:

    nominal_static_witness   signed uniform multiplicative offset s
                             at which the nominal controller has
                             F_wc < F_T, near the first crossing
                             on the nearer side.
    robust_static_margin     floating connected worst-case static
                             margin of the robust controller
                             (both signs).
    nominal_radius           floating uniform worst-case trajectory
                             radius
                             (arccos F_T - arccos F_wc(0)) / speed.
    robust_trajectory_witness  trajectory delta in [-a, a]^20 with
                             F_wc < F_T for the robust controller,
                             a as small as the search finds.
                             Bisection on a, minimising
                             |<psi|W(delta)|psi>| / <psi|psi>
                             jointly over delta and psi with
                             L-BFGS-B at each a, started from the
                             stored trace-amplitude witness.

Nothing here is a bound. verify_xqrm_replay.py --worst-case
encloses every candidate and decides. Deterministic for a fixed
numpy/scipy build with one BLAS thread.

Usage: search_cnot_wc_witnesses.py [INPUT [OUTPUT]] [--workers N]
       [--results DIR]
INPUT defaults to DIR/cnot-python/cnot_evidence_0.999.json and
OUTPUT to DIR/cnot-python/cnot_evidence_wc_0.999.json, DIR being
--results (default results/).
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy.optimize import minimize  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]

DT = 0.2
STEPS = 20
H0 = np.pi * np.diag([1.0, -0.8, -1.2, 1.0]).astype(complex)
PX = np.array([[0, 1], [1, 0]], dtype=complex)
X = (np.kron(PX, np.eye(2)), np.kron(np.eye(2), PX))
CNOT = np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0]], dtype=complex)
#: Floating slack below F_T demanded of a candidate witness.
SLACK = 1e-9
#: Relative width of the amplitude bisection.
REL_TOL = 1e-6
#: L-BFGS-B iterations per amplitude.
MAXITER = 300
#: Extra random sign-pattern starts per amplitude (seeded by the case).
RANDOM_STARTS = 4


def unitary(controls, channel, trajectory):
    u = np.eye(4, dtype=complex)
    for k in range(STEPS):
        a = [controls[0][k], controls[1][k]]
        a[channel] *= 1 + trajectory[k]
        w, v = np.linalg.eigh(H0 + a[0] * X[0] + a[1] * X[1])
        u = (v * np.exp(-1j * DT * w)) @ v.conj().T @ u
    return CNOT @ u


def worst_case(w):
    """Floating F_wc of a unitary w: cos(L/2) for the shortest arc L < pi."""
    angles = np.sort(np.angle(np.linalg.eigvals(w)))
    gaps = np.append(np.diff(angles), angles[0] + 2 * np.pi - angles[-1])
    length = 2 * np.pi - gaps.max()
    return float(np.cos(length / 2)) if length < np.pi else 0.0


def fwc(controls, channel, trajectory):
    return worst_case(unitary(controls, channel, trajectory))


def speed(controls, channel):
    # ||X_j||_c = 1 (eigenvalues +-1), so the speed is the pulse area times DT.
    return DT * float(np.sum(np.abs(controls[channel])))


def static_margin(controls, channel, sign, threshold):
    """Floating march by worst-case radii, then outward search and bisection.

    Returns (prefix, crossing): the march stall point and a point just past
    the first crossing of F_T.
    """
    v = speed(controls, channel)
    budget = np.arccos(threshold)
    s = 0.0
    for _ in range(100000):
        f = fwc(controls, channel, [sign * s] * STEPS)
        if f <= threshold:
            break
        r = (budget - np.arccos(min(f, 1.0))) / v
        s += r
        if r < 1e-9 * s:
            break
    lo = s
    step = max(1e-7 * s, 1e-12)
    while fwc(controls, channel, [sign * (lo + step)] * STEPS) >= threshold:
        lo += step
        step *= 2
    hi = lo + step
    while hi - lo > 1e-13 * hi:
        mid = 0.5 * (lo + hi)
        if fwc(controls, channel, [sign * mid] * STEPS) >= threshold:
            lo = mid
        else:
            hi = mid
    # Step past the crossing until the floating slack holds.
    step = 1e-9 * hi
    while fwc(controls, channel, [sign * hi] * STEPS) > threshold - SLACK:
        hi += step
        step *= 2
    return s, hi


def _psi_start(w):
    vals, vecs = np.linalg.eig(w)
    best, psi = np.inf, vecs[:, 0]
    for i in range(4):
        for j in range(i + 1, 4):
            p = vecs[:, i] + vecs[:, j]
            value = abs(np.vdot(p, w @ p)) / np.vdot(p, p).real
            if value < best:
                best, psi = value, p
    return psi


def minimise_at(controls, channel, amplitude, start):
    """Joint minimisation of |<psi|W(delta)|psi>| over delta in the box."""
    d0 = np.clip(np.asarray(start, dtype=float), -amplitude, amplitude)
    psi0 = _psi_start(unitary(controls, channel, d0))

    def objective(z):
        w = unitary(controls, channel, z[:STEPS])
        psi = z[STEPS : STEPS + 4] + 1j * z[STEPS + 4 :]
        return abs(np.vdot(psi, w @ psi)) / np.vdot(psi, psi).real

    x0 = np.concatenate([d0, psi0.real, psi0.imag])
    bounds = [(-amplitude, amplitude)] * STEPS + [(None, None)] * 8
    res = minimize(
        objective, x0, method="L-BFGS-B", bounds=bounds, options={"maxiter": MAXITER}
    )
    delta = np.clip(res.x[:STEPS], -amplitude, amplitude)
    return fwc(controls, channel, delta), delta


def trajectory_witness(controls, channel, stored, threshold, seed):
    """Smallest amplitude found with a floating F_wc < F_T - SLACK."""
    rng = np.random.default_rng(seed)
    patterns = [rng.choice([-1.0, 1.0], STEPS) for _ in range(RANDOM_STARTS)]
    stored = np.asarray(stored, dtype=float)
    top = float(np.max(np.abs(stored)))
    pattern = stored / top
    if fwc(controls, channel, stored) > threshold - SLACK:
        f, delta = minimise_at(controls, channel, top, stored)
        if f > threshold - SLACK:
            return None
        best = (top, delta)
    else:
        best = (top, stored)
    lo, hi = 0.0, top
    # Rescaled stored pattern first (cheap), then the joint minimisation.
    while hi - lo > REL_TOL * hi:
        mid = 0.5 * (lo + hi)
        if fwc(controls, channel, mid * pattern) <= threshold - SLACK:
            hi, best = mid, (mid, mid * pattern)
        else:
            lo = mid
    lo = 0.0
    while hi - lo > REL_TOL * hi:
        mid = 0.5 * (lo + hi)
        f, delta = minimise_at(controls, channel, mid, best[1] * (mid / best[0]))
        for signs in patterns:
            if f <= threshold - SLACK:
                break
            f, delta = minimise_at(controls, channel, mid, mid * signs)
        if f <= threshold - SLACK:
            hi, best = mid, (mid, delta)
        else:
            lo = mid
    amplitude, delta = best
    return float(np.max(np.abs(delta))), [float(x) for x in delta]


def search_case(item):
    seed, channel, nominal, robust, threshold = item
    t0 = time.time()
    tag = f"X{channel + 1}"
    un, ur = nominal["controls"], robust["controls"]
    nom = [static_margin(un, channel, s, threshold) for s in (1, -1)]
    rob = [static_margin(ur, channel, s, threshold) for s in (1, -1)]
    side = 0 if nom[0][1] <= nom[1][1] else 1
    f0 = fwc(un, channel, [0.0] * STEPS)
    radius = (np.arccos(threshold) - np.arccos(min(f0, 1.0))) / speed(un, channel)
    stored = robust["channels"][tag]["trajectory_witness"]
    found = None
    if stored is not None:
        found = trajectory_witness(ur, channel, stored, threshold, seed + channel)
    return {
        "seed": seed,
        "channel": tag,
        "nominal_static_witness": float((1, -1)[side] * nom[side][1]),
        "nominal_static_margin": float(min(x[1] for x in nom)),
        "robust_static_margin": float(min(x[0] for x in rob)),
        "nominal_fwc": f0,
        "nominal_radius": float(radius),
        "robust_trajectory_amplitude": None if found is None else found[0],
        "robust_trajectory_witness": None if found is None else found[1],
        "seconds": round(time.time() - t0, 1),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--results",
        type=Path,
        default=ROOT / "results",
        help="results tree of the default paths (default: %(default)s)",
    )
    args = parser.parse_args()
    if args.input is None:
        args.input = args.results / "cnot-python/cnot_evidence_0.999.json"
    if args.output is None:
        args.output = args.results / "cnot-python/cnot_evidence_wc_0.999.json"
    raw = args.input.read_bytes()
    data = json.loads(raw)
    threshold = float(data["threshold"])
    groups = {}
    for c in data["controllers"]:
        groups.setdefault(c["seed"], {})[c["kind"]] = c
    items = [
        (seed, ch, g["nominal"], g["robust"], threshold)
        for seed, g in sorted(groups.items())
        for ch in range(2)
    ]
    if args.workers > 1:
        with Pool(args.workers) as pool:
            cases = pool.map(search_case, items, chunksize=1)
    else:
        cases = [search_case(item) for item in items]
    for c in cases:
        print(
            f"{c['seed']} {c['channel']}: nominal witness "
            f"{abs(c['nominal_static_witness']):.6f}, robust margin "
            f"{c['robust_static_margin']:.6f}, nominal radius "
            f"{c['nominal_radius']:.6f}, robust trajectory amplitude "
            f"{c['robust_trajectory_amplitude']} ({c['seconds']} s)",
            flush=True,
        )
    out = {
        "model": data["model"],
        "threshold": data["threshold"],
        "fidelity": "worst-case amplitude over input states",
        "input_sha256": hashlib.sha256(raw).hexdigest(),
        "cases": [{k: v for k, v in c.items() if k != "seconds"} for c in cases],
    }
    args.output.write_text(
        json.dumps(out, indent=1, allow_nan=False) + "\n", encoding="ascii"
    )


if __name__ == "__main__":
    main()
