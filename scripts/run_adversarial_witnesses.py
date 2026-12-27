#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Adversarial trajectory witnesses (upper ends of M_tv) for three ensembles.

Every controller and structure of: three-qubit (61; H0, H1, H2),
CNOT (50; H0, X1, X2), four-qubit (10; H0, X1..X4). For each pair,
:func:`qrobustness.adversary.trajectory_witness` searches for the
smallest-amplitude piecewise-constant waveform with fidelity below
F_T. SETTINGS["refine"] = 4 sub-steps per control interval. Average
case: trace amplitude. Worst case: over input states, with the
minimising state, started from the average-case witness (F_wc <= F).
Deterministic (no random starts). Peer:
matlab/examples/run_adversarial_witnesses.m.

Witnesses are floating proposals. scripts/certify_witnesses.py
enclose-trajectories encloses each waveform (and state) in Arb.

Writes <out>/trajectory_witnesses_<FT>.csv, one row per (ensemble,
controller, structure, case):
    ensemble, controller, seed, structure, case, steps, F0, found, m_adv,
    F_adv, m_ray, m_const, start, levels, evaluations, seconds.
m_adv = max_k |delta_k|; F_adv its floating value; m_ray the best
fixed-ray crossing before descent; m_const the constant-waveform
crossing; start the start that gave the witness; NaN if not found.
Also <out>/trajectory_witnesses_<FT>.json with waveforms ("delta")
and, in the worst case, states ("psi_re", "psi_im").
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import csv  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402
from pathlib import Path  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "scripts"), str(ROOT / "python/src")]

import numpy as np  # noqa: E402

from _drivers import CTRL, DEFAULT_MAX_ERROR, base_parser, write_rows  # noqa: E402
from qrobustness import adversary, load_controllers, load_problem  # noqa: E402

OUT_DIR = ROOT / "results/adversarial-witnesses-python"
DATA = ROOT / "data/controllers"
ENSEMBLES = ("threeq", "cnot", "fourq")

#: Search settings, shared with the MATLAB/Octave peer.
SETTINGS = {
    # Sub-steps per control interval of searched waveforms: 4 lowers
    # m_adv by up to ~9% against the control grid, 16 by under 1% more.
    "refine": 4,
    "m_cap": 1.0,
    "rel_tol": 5e-3,
    "maxiter": 100,
    "margin": 1e-10,
    "n_gram": 2,
    "n_square": 6,
}

FIELDS = [
    "ensemble",
    "controller",
    "seed",
    "structure",
    "case",
    "steps",
    "F0",
    "found",
    "m_adv",
    "F_adv",
    "m_ray",
    "m_const",
    "start",
    "levels",
    "evaluations",
    "seconds",
]


def _grid_csv(name: str, n_ctrl: int):
    """Problem and controls of a GRAPE ensemble stored as
    problem.npz + controllers.csv."""
    d = np.load(DATA / name / "problem.npz")
    tau = int(d["tau"])
    rows = list(csv.DictReader((DATA / name / "controllers.csv").open()))
    ctrls = [
        {
            "seed": int(r["seed"]),
            "u": np.array(
                [
                    [float(r[f"u{j}_{k}"]) for k in range(tau)]
                    for j in range(1, n_ctrl + 1)
                ]
            ),
        }
        for r in rows
    ]
    xs = [np.asarray(d[f"X{j}"], dtype=complex) for j in range(1, n_ctrl + 1)]
    return (
        np.asarray(d["H0"], dtype=complex),
        xs,
        np.asarray(d["Uf"]),
        float(d["tf"]),
        tau,
        ctrls,
    )


def ensemble(name: str):
    """(controllers, structures, model(ci, tag) -> (H_list, S_list, dt, Uf))."""
    if name == "threeq":
        problem = load_problem(CTRL / "problem9.mat")
        ctrls = load_controllers(CTRL / "controllers.csv", DEFAULT_MAX_ERROR)
        h0, h1, h2, uf = (problem[k] for k in ("H0", "H1", "H2", "Uf"))

        def model(ci, tag):
            c = ctrls[ci]
            tau = int(c["tau"])
            hams = [h0 + c["u1"][k] * h1 + c["u2"][k] * h2 for k in range(tau)]
            if tag == "H0":
                structs = [h0] * tau
            else:
                h, u = (h1, c["u1"]) if tag == "H1" else (h2, c["u2"])
                structs = [u[k] * h for k in range(tau)]
            return hams, structs, c["tf"] / tau, uf

        return [""] * len(ctrls), ("H0", "H1", "H2"), model
    n_ctrl = 2 if name == "cnot" else 4
    folder = "cnot_tf4_K20_lbfgs" if name == "cnot" else "chain4q_tf24_K96_lbfgs"
    h0, xs, uf, tf, tau, ctrls = _grid_csv(folder, n_ctrl)

    def model(ci, tag):
        u = ctrls[ci]["u"]
        hams = [h0 + sum(u[j, k] * xs[j] for j in range(n_ctrl)) for k in range(tau)]
        if tag == "H0":
            structs = [h0] * tau
        else:
            j = int(tag[1:]) - 1
            structs = [u[j, k] * xs[j] for k in range(tau)]
        return hams, structs, tf / tau, uf

    tags = ("H0",) + tuple(f"X{j}" for j in range(1, n_ctrl + 1))
    return [c["seed"] for c in ctrls], tags, model


def search_job(job):
    """Average-case then worst-case witness for one
    (ensemble, controller, structure)."""
    name, ci, tag, ft = job
    seeds, _, model = ensemble(name)
    hams, structs, dt, uf = model(ci, tag)
    q = SETTINGS["refine"]
    hams = [h for h in hams for _ in range(q)]
    structs = [x for x in structs for _ in range(q)]
    dt = dt / q
    search = {k: v for k, v in SETTINGS.items() if k != "refine"}
    gram = adversary.sensitivity_gram(hams, structs, dt)
    out = []
    warm = None
    for case in adversary.CASES:
        t0 = time.time()
        w = adversary.trajectory_witness(
            hams, structs, dt, uf, ft, case, warm=warm, gram=gram, **search
        )
        if case == "avg" and w.found:
            warm = w.delta
        out.append(
            {
                "row": {
                    "ensemble": name,
                    "controller": ci + 1,
                    "seed": seeds[ci],
                    "structure": tag,
                    "case": case,
                    "steps": len(hams),
                    "F0": repr(w.F0),
                    "found": int(w.found),
                    "m_adv": repr(w.m_adv),
                    "F_adv": repr(w.F_adv),
                    "m_ray": repr(w.m_ray),
                    "m_const": repr(w.m_const),
                    "start": w.start,
                    "levels": w.levels,
                    "evaluations": w.evaluations,
                    "seconds": f"{time.time() - t0:.1f}",
                },
                "trajectory": {
                    "ensemble": name,
                    "controller": ci + 1,
                    "structure": tag,
                    "case": case,
                    "delta": None
                    if w.delta is None or not w.found
                    else [float(x) for x in w.delta],
                    "psi_re": None
                    if w.psi is None or not w.found
                    else [float(x) for x in np.real(w.psi)],
                    "psi_im": None
                    if w.psi is None or not w.found
                    else [float(x) for x in np.imag(w.psi)],
                },
            }
        )
    return out


def main() -> None:
    ap = base_parser(OUT_DIR, description=__doc__)
    ap.add_argument("--jobs", type=int, default=8, help="worker processes")
    ap.add_argument(
        "--first", type=int, default=None, help="first N controllers per ensemble"
    )
    ap.add_argument(
        "--ensembles",
        nargs="+",
        choices=ENSEMBLES,
        default=list(ENSEMBLES),
        help="ensembles to search (default: all)",
    )
    args = ap.parse_args()
    jobs = []
    for name in args.ensembles:
        seeds, tags, _ = ensemble(name)
        n = len(seeds) if args.first is None else min(args.first, len(seeds))
        jobs += [(name, ci, tag, args.FT) for ci in range(n) for tag in tags]
    t0 = time.time()
    with Pool(args.jobs) as pool:
        results = pool.map(search_job, jobs, chunksize=1)
    items = [item for r in results for item in r]
    stem = f"trajectory_witnesses_{args.FT:g}"
    write_rows(args.out / f"{stem}.csv", [i["row"] for i in items], FIELDS)
    path = args.out / f"{stem}.json"
    path.write_text(
        json.dumps(
            {
                "threshold": f"{args.FT:g}",
                "settings": SETTINGS,
                "witnesses": [i["trajectory"] for i in items],
            },
            indent=1,
        )
        + "\n",
        encoding="ascii",
    )
    print(f"Wrote {path}")
    found = sum(i["row"]["found"] for i in items)
    print(f"{len(items)} searches, {found} witnesses, {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
