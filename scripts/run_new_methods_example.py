#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sensitivity-aware, worst-case and input-specific certificates on
the CNOT ensemble.

Each committed CNOT controller (data/controllers/cnot_tf4_K20_lbfgs)
and structure H0, X1, X2, at trace-amplitude threshold FT: average
case (Choi) and worst case over inputs, for

* one-step path-length radius and one-step sensitivity-aware ray
  radius (lengthspace.chord_ray_coefficients,
  worstcase.worst_case_ray_coefficients), static class;
* trajectory-box radius from the path length and from the
  sensitivity-aware box bound (timevarying.chord_box,
  worstcase.worst_case_box), trajectory class;
* continued static margin on the positive ray with the path-length
  radius and with the sensitivity-aware radius recomputed at each
  centre (iterative_margin(safe_radius_at_fn=...)), with evaluation
  counts.

For the first --input-controllers: input-specific Lindblad gauge
(lindblad.input_gauge, normalised Choi input) of a unit common
local-dephasing rate offset versus its diamond gauge, at nominal
rates 0, 0.01, 0.05 and 0.1 (xQRM supplement, Additional results).

Floating-point values with the library's analytic quadrature
remainders; not interval enclosures.
Writes results/new-methods-python/new_methods_<FT>.csv and
input_gauge_<FT>.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np

from qrobustness import iterative_margin
from qrobustness import lindblad as lb
from qrobustness import multiparam as mp
from qrobustness import worstcase as wc
from qrobustness.core import gate_fidelity, propagator
from qrobustness.lengthspace import angle_budget, chord_ray_coefficients
from qrobustness.timevarying import chord_box, fs_margin

from _drivers import EYE2, PAULI_Z, base_parser, cnot_model

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/new-methods-python"
DATA = ROOT / "data/controllers/cnot_tf4_K20_lbfgs/controllers.csv"
H0, X1, X2, CNOT = cnot_model()
TF, TAU = 4.0, 20
DT = TF / TAU
Q = 8
STRUCTURES = ("H0", "X1", "X2")


def controllers():
    with DATA.open() as f:
        rows = list(csv.DictReader(f))
    return [
        np.array(
            [
                [float(r[f"u1_{k}"]) for k in range(TAU)],
                [float(r[f"u2_{k}"]) for k in range(TAU)],
            ]
        )
        for r in rows
    ]


def structures(u):
    return {
        "H0": [H0] * TAU,
        "X1": [u[0, k] * X1 for k in range(TAU)],
        "X2": [u[1, k] * X2 for k in range(TAU)],
    }


def continued(fid, radius, ft):
    """Positive-ray continued margin and its evaluation count."""
    res = iterative_margin(
        fid,
        1.0,
        ft,
        omega=(0.0, np.inf),
        safe_radius_at_fn=radius,
        return_diagnostics=True,
        margin_tol=1e-8,
    )
    return res.M_plus, res.n_evals


def structure_row(H_list, dH, ft):
    def build(mu):
        return [H + mu[0] * d for H, d in zip(H_list, dH, strict=True)]

    def fid(s):
        return gate_fidelity(propagator(build([s]), DT), CNOT)

    def fid_wc(s):
        return wc.worst_case_amplitude(propagator(build([s]), DT), CNOT)

    F0, F0wc = fid(0.0), fid_wc(0.0)
    budget, budget_wc = angle_budget(F0, ft), angle_budget(F0wc, ft)
    fs = fs_margin(dH, DT, F0, ft)
    path = fs.r_fs
    chord = chord_ray_coefficients(H_list, [dH], DT, [1.0], Q).radius(budget)
    path_wc = wc.worst_case_fs_margin(dH, DT, F0wc, ft).r
    chord_wc = wc.worst_case_ray_coefficients(H_list, [dH], DT, [1.0], Q).radius(
        budget_wc
    )
    box = chord_box(H_list, [dH], DT, [1.0], q=Q).radius(budget)
    box_wc = wc.worst_case_box(H_list, [dH], DT, [1.0], q=Q).radius(budget_wc)
    angular = mp.chord_radius_fn(build, [dH], DT, [0.0], [1.0], ft, q=Q)

    def path_radius(F, s):
        b = angle_budget(F, ft)
        return b / fs.speed if b > 0 and fs.speed > 0 else 0.0

    M_path, n_path = continued(fid, path_radius, ft)
    M_chord, n_chord = continued(fid, angular, ft)
    radius_wc = wc.worst_case_radius_fn(build, [dH], DT, [0.0], [1.0], ft, q=Q)
    M_wc, n_wc = continued(fid_wc, radius_wc, ft)
    return {
        "F0": F0,
        "F0_wc": F0wc,
        "r_path": path,
        "r_chord": chord,
        "r_path_wc": path_wc,
        "r_chord_wc": chord_wc,
        "box_path": path,
        "box_chord": box,
        "box_chord_wc": box_wc,
        "M_path": M_path,
        "n_path": n_path,
        "M_chord": M_chord,
        "n_chord": n_chord,
        "M_wc": M_wc,
        "n_wc": n_wc,
    }


def input_rows(us, rates, n, q):
    """Input-specific versus diamond gauge of a common dephasing-rate offset.

    The nominal generator is -i[H, .] + g (D[Z_1] + D[Z_2]). The
    structure is the unit rate offset D[Z_1] + D[Z_2], whose diamond
    norm is 4. The quadrature remainder uses the exact closed forms:
    ||-i[H, .]||_dia is the spectral spread of H and
    ||D[Z_1] + D[Z_2]||_dia = 4. The nominal generator is therefore
    bounded by spread(H) + 4 g by the triangle inequality.
    """
    deph = lb.dissipator(np.kron(PAULI_Z, EYE2)) + lb.dissipator(np.kron(EYE2, PAULI_Z))
    rows = []
    for ci, u in enumerate(us[:n]):
        H_list = [H0 + u[0, k] * X1 + u[1, k] * X2 for k in range(TAU)]
        for g in rates:
            bounds = {}
            G0 = []
            for H in H_list:
                G = lb.hamiltonian_superop(H) + g * deph
                w = np.linalg.eigvalsh(H)
                bounds[id(G)] = (G, float(w[-1] - w[0]) + 4.0 * g)
                G0.append(G)
            bounds[id(deph)] = (deph, 4.0)

            def dnorm(S, bounds=bounds):
                return bounds[id(S)][1]

            gauge = lb.input_gauge(G0, [[deph] * TAU], DT, x=[1.0], q=q, dnorm=dnorm)
            diamond = 0.5 * TF * 4.0
            rows.append(
                {
                    "controller": ci + 1,
                    "nominal_rate": g,
                    "input_gauge": gauge.value,
                    "quadrature_part": gauge.correction,
                    "diamond_gauge": diamond,
                    "ratio": gauge.value / diamond,
                }
            )
    return rows


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow(
                {k: (f"{v:.12e}" if isinstance(v, float) else v) for k, v in r.items()}
            )


def main() -> None:
    ap = base_parser(OUT_DIR, description=__doc__)
    ap.add_argument("--controllers", type=int, default=None)
    ap.add_argument("--input-controllers", type=int, default=10)
    ap.add_argument("--input-pieces", type=int, default=64)
    args = ap.parse_args()
    us = controllers()[: args.controllers]
    rows = []
    for ci, u in enumerate(us):
        H_list = [H0 + u[0, k] * X1 + u[1, k] * X2 for k in range(TAU)]
        for tag, dH in structures(u).items():
            row = {"controller": ci + 1, "structure": tag}
            row.update(structure_row(H_list, dH, args.FT))
            rows.append(row)
        print(f"controller {ci + 1}/{len(us)}", flush=True)
    write(args.out / f"new_methods_{args.FT:g}.csv", rows)
    write(
        args.out / f"input_gauge_{args.FT:g}.csv",
        input_rows(
            us, (0.0, 0.01, 0.05, 0.1), args.input_controllers, args.input_pieces
        ),
    )


if __name__ == "__main__":
    main()
