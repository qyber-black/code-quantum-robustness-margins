#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Static continuation with the Kosut-Lidar-Rabitz radius on the CNOT ensemble.

The static margin along a ray is unique. Any valid radius rule
iterated from successive certified centres, with a violation search,
approaches it. This driver measures the cost of each rule. For every
committed CNOT controller (data/controllers/cnot_tf4_K20_lbfgs) and
structure H0, X1, X2: iterative_margin on both signs
(safe_radius_at_fn, margin_tol 1e-8, default band and evaluation
limit), radius recomputed at each centre by

* path:  path-length (Fubini-Study) radius, budget / speed;
* chord: sensitivity-aware ray radius (multiparam.chord_radius_fn);
* klr:   KLR constant-class margin relative to the achieved gate at
  the centre, at the margin-maximising scalar shift
  (kosut.klr_radius_fn).

Same three rules on trace amplitude F (average) and worst-case
amplitude F_wc. path_wc: half-spread path rule of
worstcase.worst_case_fs_margin. chord_wc:
worstcase.worst_case_radius_fn. klr_wc: kosut.klr_radius_fn on F_wc,
which the theorem bounds as the worst state overlap with the
achieved gate. Options: --FT, --out, --jobs, --controllers N.

Writes results/new-methods-python/klr_continuation_<FT>.csv, one row per
controller and structure:
    controller, structure, F0, F0_wc: nominal trace and worst-case
        amplitude.
    r_path, r_chord, r_klr, r_path_wc, r_chord_wc, r_klr_wc:
        one-step radii at the nominal point.
    per rule m in path, chord, klr, path_wc, chord_wc, klr_wc:
    M_m, Mup_m: certified margin min(M_minus, M_plus) and bracket
        upper end (evaluated unsafe witness). n_m: fidelity
        evaluations. c_m: radius computations (centres). status_m:
        status_minus/status_plus. t_m: wall time in seconds (not
        reproducible; exempt from the reproduction check).
"""

from __future__ import annotations

import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from qrobustness import iterative_margin
from qrobustness import kosut
from qrobustness import multiparam as mp
from qrobustness import worstcase as wc
from qrobustness.core import gate_fidelity, propagator
from qrobustness.lengthspace import angle_budget, chord_ray_coefficients
from qrobustness.timevarying import fs_margin

from _drivers import base_parser, cnot_model

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "results/new-methods-python"
DATA = ROOT / "data/controllers/cnot_tf4_K20_lbfgs/controllers.csv"
H0, X1, X2, CNOT = cnot_model()
TF, TAU = 4.0, 20
DT = TF / TAU
Q = 8
STRUCTURES = ("H0", "X1", "X2")
#: Relative bracket tolerance, as in run_new_methods_example.
MARGIN_TOL = 1e-8
RULES = ("path", "chord", "klr", "path_wc", "chord_wc", "klr_wc")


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
    """Both-sign continued margin with evaluation, centre and time counts."""
    centres = [0]

    def counted(F, s):
        centres[0] += 1
        return radius(F, s)

    t = time.perf_counter()
    res = iterative_margin(
        fid,
        1.0,
        ft,
        safe_radius_at_fn=counted,
        return_diagnostics=True,
        margin_tol=MARGIN_TOL,
    )
    return {
        "M": res.M,
        "Mup": res.M_upper,
        "n": res.n_evals,
        "c": centres[0],
        "status": f"{res.status_minus}/{res.status_plus}",
        "t": time.perf_counter() - t,
    }


def structure_row(H_list, dH, ft):
    def build_s(s):
        return [H + s * d for H, d in zip(H_list, dH, strict=True)]

    def build(mu):
        return build_s(mu[0])

    def fid(s):
        return gate_fidelity(propagator(build_s(s), DT), CNOT)

    def fid_wc(s):
        return wc.worst_case_amplitude(propagator(build_s(s), DT), CNOT)

    F0, F0wc = fid(0.0), fid_wc(0.0)
    fs = fs_margin(dH, DT, F0, ft)
    fs_wc = wc.worst_case_fs_margin(dH, DT, F0wc, ft)

    def path(F, s):
        b = angle_budget(F, ft)
        return b / fs.speed if b > 0 and fs.speed > 0 else 0.0

    def path_wc(F, s):
        b = angle_budget(F, ft)
        return b / fs_wc.speed if b > 0 and fs_wc.speed > 0 else 0.0

    klr = kosut.klr_radius_fn(build_s, dH, DT, ft)
    rules = {
        "path": (fid, path),
        "chord": (fid, mp.chord_radius_fn(build, [dH], DT, [0.0], [1.0], ft, q=Q)),
        "klr": (fid, klr),
        "path_wc": (fid_wc, path_wc),
        "chord_wc": (
            fid_wc,
            wc.worst_case_radius_fn(build, [dH], DT, [0.0], [1.0], ft, q=Q),
        ),
        "klr_wc": (fid_wc, klr),
    }
    row = {
        "F0": F0,
        "F0_wc": F0wc,
        "r_path": fs.r_fs,
        "r_chord": chord_ray_coefficients(H_list, [dH], DT, [1.0], Q).radius(
            angle_budget(F0, ft)
        ),
        "r_klr": klr(F0, 0.0),
        "r_path_wc": fs_wc.r,
        "r_chord_wc": wc.worst_case_ray_coefficients(H_list, [dH], DT, [1.0], Q).radius(
            angle_budget(F0wc, ft)
        ),
        "r_klr_wc": klr(F0wc, 0.0),
    }
    for name in RULES:
        f, radius = rules[name]
        out = continued(f, radius, ft)
        for key in ("M", "Mup", "n", "c", "status", "t"):
            row[f"{key}_{name}"] = out[key]
    return row


def controller_rows(item):
    index, u, ft = item
    H_list = [H0 + u[0, k] * X1 + u[1, k] * X2 for k in range(TAU)]
    rows = []
    for tag, dH in structures(u).items():
        row = {"controller": index + 1, "structure": tag}
        row.update(structure_row(H_list, dH, ft))
        rows.append(row)
    return rows


def main() -> None:
    ap = base_parser(OUT_DIR, description=__doc__)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--controllers", type=int, default=0)
    args = ap.parse_args()
    us = controllers()
    if args.controllers:
        us = us[: args.controllers]
    items = [(i, u, args.FT) for i, u in enumerate(us)]
    rows = []
    if args.jobs > 1:
        with Pool(args.jobs) as pool:
            for part in pool.imap(controller_rows, items):
                rows.extend(part)
                print(f"controller {part[0]['controller']} done", flush=True)
    else:
        for item in items:
            rows.extend(controller_rows(item))
            print(f"controller {item[0] + 1} done", flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"klr_continuation_{args.FT:g}.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
