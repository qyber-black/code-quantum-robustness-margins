#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare multiparameter, algorithm, verification and CNOT-pair
tables of a peer with Python.

MATLAB or Octave output of run_multiparameter_case_study,
run_joint_gauge, run_slice_scan, run_algorithm_tests, run_bracket_audit,
run_theorem_verification, run_fs_validity, run_new_methods_example and
run_robust_vs_nominal in results/<tree>-<engine>/, against committed
results/<tree>-python/: same columns and order, rows matched on keys,
text equal, numbers within ``atol + rtol * max(|a|, |b|)``.

Slow drivers use a reduced run (first controllers or fewer synthesised;
SPECS, Makefile test-parity). A reduced run is a prefix: each row
depends only on its controller, seed and settings. ``subset=True``:
every peer row must be a Python row; the report counts coverage.

Default (_compare.ATOL, _compare.RTOL) covers rounding. Looser
per-column tolerances below say why. Engine-dependent columns
(timing, machine description) are skipped and listed. One block per
file, overall=PASS|FAIL; report to --out. Exit 0 pass, 1 mismatch,
2 missing peer file."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from _compare import ATOL, DENOM_FLOOR, MAX_LISTED, RTOL

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"

#: Margins refined to MARGIN_TOL = 1e-8. A last-bit fidelity flip of
#: a continuation or bisection decision moves M or M_upper by at most
#: that bracket.
BRACKET_RTOL = 1e-8

#: Evaluation counts follow the same decisions; a flip changes a
#: count by a few evaluations.
EVALS_ATOL = 3.0


@dataclass
class Spec:
    """How one peer result file is compared."""

    tree: str
    name: str
    key: list[str]
    tol: dict[str, tuple[float, float]] = field(default_factory=dict)
    skip: dict[str, str] = field(default_factory=dict)
    #: Per-row tolerances: column -> (key, {value: (atol, rtol)}).
    #: Unlisted keys use ``tol`` or the default.
    tol_by: dict[str, tuple[str, dict[str, tuple[float, float]]]] = field(
        default_factory=dict
    )
    #: Peer rows are a subset of Python rows (reduced run).
    subset: bool = False
    #: Make target that writes the peer file.
    target: str = ""


MP = "multiparameter-margin"

#: Multiparameter brackets: directional margins, witnesses and
#: counts follow continuation decisions (BRACKET_RTOL).
_DIRS = ["+e0", "+e1", "+e2", "-e0", "-e1", "-e2"] + [
    "diag" + a + b + c for a in "mp" for b in "mp" for c in "mp"
]
_MP_TOL = {f"M_{d}": (0.0, BRACKET_RTOL) for d in _DIRS}
_MP_TOL.update({f"Mupper_{d}": (0.0, BRACKET_RTOL) for d in _DIRS})
_MP_TOL.update({f"nev_{d}": (EVALS_ATOL, 0.0) for d in _DIRS})

#: Adversarial bracket: both engines run L-BFGS-B (SciPy,
#: qrobustness.lbfgsb) from the same NumPy-seeded starts and reach
#: the same local minima to rounding. Last-bit iterate differences
#: may stop a start one iteration earlier or later (a few
#: evaluations). A bisection at F within rounding of F_T could flip
#: and move m_adv by one step (rel_tol 2e-2). F_at_adv is a local
#: minimum, equal to the optimiser tolerance.
ADV_F_ATOL = 1e-9
ADV_EVALS_RTOL = 0.05

SPECS: list[Spec] = [
    Spec(
        MP,
        "multiparam_0.999.csv",
        ["controller"],
        dict(_MP_TOL),
        subset=True,
        target="run-xQRM-multiparam",
    ),
    Spec(
        MP,
        "multiparam_0.999_angular.csv",
        ["controller"],
        dict(_MP_TOL),
        subset=True,
        target="run-xQRM-multiparam",
    ),
    Spec(
        MP,
        "tv_bracket_0.999.csv",
        ["controller", "structure"],
        {
            "M_const": (0.0, BRACKET_RTOL),
            "M_const_upper": (0.0, BRACKET_RTOL),
            "m_adv": (0.0, 1e-8),
            "F_at_adv": (ADV_F_ATOL, 0.0),
            "gap_lower": (1e-9, 1e-6),
            "gap_upper": (0.0, 1e-6),
            "n_adversary_evals": (0.0, ADV_EVALS_RTOL),
        },
        subset=True,
        target="run-xQRM-multiparam",
    ),
    Spec(MP, "joint_gauge_0.999.csv", ["controller"], target="run-xQRM-multiparam"),
    # Grid half-width from axis margins (BRACKET_RTOL), so grid and
    # fidelities move by at most that relative amount.
    Spec(
        MP,
        "slice_ctrl1_0.999.npz",
        [],
        {"mu1": (0.0, BRACKET_RTOL), "mu2": (0.0, BRACKET_RTOL), "F": (1e-9, 0.0)},
        target="run-xQRM-multiparam",
    ),
]


AT = "algorithm-tests"
BA = "bracket-audit"
VF = "verification"
TB = "time-bandwidth-bound"

#: SciPy brentq stops within xtol 2e-12 + 4 eps |x|. The peer runs
#: the same iterations on a closed-form fidelity that agrees with
#: NumPy to rounding.
ROOT_ATOL = 2e-12

#: L-BFGS-B adversarial minimum agrees to rounding if both engines
#: follow the same iterates. One extra or missing iteration moves it
#: by up to ftol (2.2e-9) of F.
ADV_FMIN_ATOL = 5e-9

NM = "new-methods"

#: Angle budgets arccos F_T - arccos F_0 at F_0 = 1 - eps_0,
#: eps_0 near 1e-12 (CNOT). d arccos F / dF = 1/sqrt(1 - F^2) is
#: about 7e5 there. Last-bit F_0 (1.1e-16) moves arccos F_0 by
#: about 1e-10, 2e-9 of a 0.045 budget. Several such steps reach
#: 1e-8. Radii and margins scale with the budget.
NEAR_ONE_RTOL = 1e-7

CN = "cnot"

#: madv witness fidelity: the adversary may stop on another
#: violating trajectory at the same budget (once in 40 rows, 8e-7
#: apart). m_adv still agrees.
WITNESS_F_ATOL = 1e-5

SPECS += [
    # Compared on a run that certifies committed evidence
    # controllers ('controls'). Robust GRAPE stops at its iteration
    # limit on a rounding-steered path (Python alone moves by O(1)
    # if its start moves by 1e-15). A synthesising peer therefore
    # reproduces nominal rows only.
    Spec(
        CN,
        "robust_vs_nominal_0.999.csv",
        ["kind", "seed"],
        {
            "budget": (0.0, NEAR_ONE_RTOL),
            "rfs_H0": (0.0, NEAR_ONE_RTOL),
            "rfs_X1": (0.0, NEAR_ONE_RTOL),
            "rfs_X2": (0.0, NEAR_ONE_RTOL),
            "madv_X1": (0.0, NEAR_ONE_RTOL),
            "madv_X2": (0.0, NEAR_ONE_RTOL),
            "madvF_X1": (WITNESS_F_ATOL, 0.0),
            "madvF_X2": (WITNESS_F_ATOL, 0.0),
            "M_H0": (0.0, BRACKET_RTOL),
            "M_X1": (0.0, BRACKET_RTOL),
            "M_X2": (0.0, BRACKET_RTOL),
            "Mupper_H0": (0.0, BRACKET_RTOL),
            "Mupper_X1": (0.0, BRACKET_RTOL),
            "Mupper_X2": (0.0, BRACKET_RTOL),
        },
        subset=True,
        target="run-xQRM-cnot",
    ),
    Spec(
        NM,
        "new_methods_0.999.csv",
        ["controller", "structure"],
        {
            **dict.fromkeys(
                (
                    "r_path",
                    "r_chord",
                    "r_path_wc",
                    "r_chord_wc",
                    "box_path",
                    "box_chord",
                    "box_chord_wc",
                    "M_path",
                    "M_chord",
                    "M_wc",
                ),
                (0.0, NEAR_ONE_RTOL),
            ),
            "n_path": (EVALS_ATOL, 0.0),
            "n_chord": (EVALS_ATOL, 0.0),
            "n_wc": (EVALS_ATOL, 0.0),
        },
        subset=True,
        target="run-xQRM-cnot",
    ),
    Spec(
        NM,
        "input_gauge_0.999.csv",
        ["controller", "nominal_rate"],
        subset=True,
        target="run-xQRM-cnot",
    ),
    Spec(
        AT,
        "rays_0.999.csv",
        ["case"],
        {
            "M": (0.0, BRACKET_RTOL),
            "M_upper": (0.0, BRACKET_RTOL),
            "n_evals": (EVALS_ATOL, 0.0),
            "first_unsafe": (ROOT_ATOL, 0.0),
            "island_lo": (ROOT_ATOL, 0.0),
            "island_hi": (ROOT_ATOL, 0.0),
        },
        target="run-xQRM-algorithm",
    ),
    Spec(
        AT,
        "crosstalk_0.999.csv",
        ["controller", "kappa"],
        {
            "M_diag": (0.0, BRACKET_RTOL),
            "Mupper_diag": (0.0, BRACKET_RTOL),
            "nev_diag": (EVALS_ATOL, 0.0),
        },
        subset=True,
        target="run-xQRM-algorithm",
    ),
    Spec(
        BA,
        "brackets_0.999.csv",
        ["controller", "direction", "rule", "band"],
        {
            "M": (0.0, BRACKET_RTOL),
            "M_upper": (0.0, BRACKET_RTOL),
            # (M_upper - M)/M of 1e-8 brackets: absolute in those units.
            "rel_width": (2 * BRACKET_RTOL, 0.0),
            "n_evals": (EVALS_ATOL, 0.0),
        },
        subset=True,
        target="run-xQRM-algorithm",
    ),
    Spec(
        BA,
        "timing_0.999.csv",
        ["controller"],
        skip=dict.fromkeys(
            (
                "t_preproc_med",
                "t_preproc_iqr",
                "t_eval_med",
                "t_eval_iqr",
                "t_dir_med",
                "t_dir_iqr",
            ),
            "wall-clock time of this engine on this machine",
        ),
        subset=True,
        target="run-xQRM-algorithm",
    ),
    Spec(
        VF,
        "verification_0.999.csv",
        ["scope", "check"],
        # tol is a rounding allowance (two propagator routes plus
        # unitarity defect), so it agrees only to absolute rounding.
        {"tol": (1e-13, 0.0), "max_fraction_of_bound": (1e-9, 0.0)},
        tol_by={
            "min_slack": (
                "check",
                {
                    # Central differences, step 1e-6, divide fidelity
                    # differences by 2e-6. Octave agrees with NumPy to
                    # about 1e-10. MATLAB expm and BLAS fidelities
                    # differ by up to about 1e-14, slopes by up to
                    # about 5e-9 (3.6e-9 observed).
                    "tv_slope": (1e-8, 0.0),
                    "trajectory_certificate": (ADV_FMIN_ATOL, 0.0),
                    "fs_angle": (1e-11, 0.0),
                },
            )
        },
        subset=True,
        target="run-xQRM-verification",
    ),
    Spec(
        TB,
        "fs_validity_0.999.csv",
        ["controller", "structure"],
        {
            f"Fmin_{k}_x{q}": (ADV_FMIN_ATOL, 0.0)
            for q in (1, 4, 16)
            for k in ("m1", "m105")
        },
        subset=True,
        target="run-xQRM-kosut",
    ),
]


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Header and rows of a CSV, as text."""
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def as_float(text: str) -> float | None:
    """Number in a field ('inf', 'Inf', 'nan' included), or None."""
    try:
        return float(text)
    except ValueError:
        return None


def key_value(text: str) -> float | str:
    """Key as a number if it is one, else as text."""
    value = as_float(text)
    return text if value is None else value


def close(a: np.ndarray, b: np.ndarray, atol, rtol) -> np.ndarray:
    """Mixed closeness; equal infinities and NaNs match."""
    with np.errstate(invalid="ignore"):
        absd = np.abs(a - b)
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), DENOM_FLOOR)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    return same | (absd <= atol + rtol * denom)


def column_line(name, a, b, atol, rtol, labels, lines) -> bool:
    """Compare one numeric column; True if it passes."""
    ok_mask = close(a, b, atol, rtol)
    finite = np.isfinite(a) & np.isfinite(b)
    absd = np.where(finite, np.abs(a - b), 0.0)
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), DENOM_FLOOR)
    nfail = int((~ok_mask).sum())
    lines.append(
        f"  {name}: max_abs={absd.max(initial=0.0):.3e} "
        f"max_rel={(absd / denom).max(initial=0.0):.3e} "
        f"atol={np.max(atol):g} rtol={np.max(rtol):g} fail={nfail}"
    )
    for i in np.where(~ok_mask)[0][:MAX_LISTED]:
        lines.append(f"    row {labels[i]}: peer={a[i]!r} python={b[i]!r}")
    return nfail == 0


def match_rows(spec, rows_a, rows_b, lines):
    """Pair peer and Python rows by key; None if they do not pair."""
    norm_a = [tuple(key_value(r[k]) for k in spec.key) for r in rows_a]
    norm_b = [tuple(key_value(r[k]) for k in spec.key) for r in rows_b]
    if not spec.subset:
        if norm_a != norm_b:
            lines.append(
                f"  rows differ: peer {len(rows_a)} rows, python {len(rows_b)}"
            )
            missing = [k for k in norm_b if k not in norm_a][:MAX_LISTED]
            extra = [k for k in norm_a if k not in norm_b][:MAX_LISTED]
            lines.append(f"    only in python: {missing}  only in peer: {extra}")
            return None
        return list(range(len(rows_b)))
    index = {}
    for i, k in enumerate(norm_b):
        if k in index:
            lines.append(f"  key {k} repeats in the python table")
            return None
        index[k] = i
    extra = [k for k in norm_a if k not in index]
    if extra:
        lines.append(f"  peer rows not in python: {extra[:MAX_LISTED]}")
        return None
    pos = [index[k] for k in norm_a]
    if pos != sorted(pos):
        lines.append("  peer rows are not in the python order")
        return None
    lines.append(f"  reduced run: {len(rows_a)} of {len(rows_b)} python rows")
    return pos


def compare_csv(spec: Spec, peer: Path, ref: Path, lines: list[str]) -> bool:
    """Compare two CSV tables column by column on matched rows."""
    head_a, rows_a = read_csv(peer)
    head_b, rows_b = read_csv(ref)
    if head_a != head_b:
        lines.append(f"  columns differ: peer={head_a} python={head_b}")
        return False
    if not rows_a:
        lines.append("  the peer table has no rows")
        return False
    pos = match_rows(spec, rows_a, rows_b, lines)
    if pos is None:
        return False
    rows_b = [rows_b[i] for i in pos]
    labels = [",".join(r[k] for k in spec.key) or str(i) for i, r in enumerate(rows_a)]
    ok = True
    for col in head_a:
        if col in spec.key:
            continue
        if col in spec.skip:
            lines.append(f"  {col}: SKIPPED ({spec.skip[col]})")
            continue
        va = [r[col] for r in rows_a]
        vb = [r[col] for r in rows_b]
        fa = [as_float(v) for v in va]
        fb = [as_float(v) for v in vb]
        # Text and empty fields: exact. Mixed columns compare numeric
        # fields as numbers.
        bad = [
            i
            for i, (x, y) in enumerate(zip(va, vb, strict=True))
            if (fa[i] is None or fb[i] is None) and x != y
        ]
        if bad:
            lines.append(f"  {col}: text, mismatches={len(bad)}")
            for i in bad[:MAX_LISTED]:
                lines.append(f"    row {labels[i]}: peer={va[i]!r} python={vb[i]!r}")
            ok = False
            continue
        num = [i for i in range(len(va)) if fa[i] is not None]
        if not num:
            lines.append(f"  {col}: text, mismatches=0")
            continue
        atol, rtol = spec.tol.get(col, (ATOL, RTOL))
        a_tol = np.full(len(num), atol)
        r_tol = np.full(len(num), rtol)
        if col in spec.tol_by:
            key_col, by = spec.tol_by[col]
            for j, i in enumerate(num):
                a_tol[j], r_tol[j] = by.get(rows_a[i][key_col], (atol, rtol))
        ok &= column_line(
            col,
            np.array([fa[i] for i in num]),
            np.array([fb[i] for i in num]),
            a_tol,
            r_tol,
            [labels[i] for i in num],
            lines,
        )
    return ok


def compare_npz(spec: Spec, peer: Path, ref: Path, lines: list[str]) -> bool:
    """Compare two .npz archives array by array."""
    a = np.load(peer)
    b = np.load(ref)
    if sorted(a.files) != sorted(b.files):
        lines.append(
            f"  arrays differ: peer={sorted(a.files)} python={sorted(b.files)}"
        )
        return False
    ok = True
    for name in b.files:
        if name in spec.skip:
            lines.append(f"  {name}: SKIPPED ({spec.skip[name]})")
            continue
        va = np.asarray(a[name], dtype=float)
        vb = np.asarray(b[name], dtype=float)
        if va.shape != vb.shape:
            lines.append(f"  {name}: shape peer={va.shape} python={vb.shape}")
            ok = False
            continue
        atol, rtol = spec.tol.get(name, (ATOL, RTOL))
        idx = [str(i) for i in range(va.size)]
        ok &= column_line(name, va.ravel(), vb.ravel(), atol, rtol, idx, lines)
    return ok


def main() -> int:
    """Compare every file; one verdict per file."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True, choices=("matlab", "octave"))
    ap.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="compare only these file names (default: every spec)",
    )
    ap.add_argument(
        "--peer-root",
        type=Path,
        default=RES,
        help="directory holding the peer trees <tree>-<engine> (default results/;"
        " test-parity passes its reduced runs under build/)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="report path (default build/<engine>_python_driver_compare.txt)",
    )
    args = ap.parse_args()
    out = args.out or ROOT / f"build/{args.engine}_python_driver_compare.txt"
    specs = [s for s in SPECS if args.only is None or s.name in args.only]
    if args.only:
        unknown = set(args.only) - {s.name for s in SPECS}
        if unknown:
            print(f"unknown file names: {sorted(unknown)}", file=sys.stderr)
            return 2

    report: list[str] = []
    failed = missing = 0
    for spec in specs:
        peer = args.peer_root / f"{spec.tree}-{args.engine}" / spec.name
        ref = RES / f"{spec.tree}-python" / spec.name
        lines = [f"{spec.tree}/{spec.name}"]
        if not peer.exists() or not ref.exists():
            gone = peer if not peer.exists() else ref
            lines.append(
                f"  missing {gone}; run make {spec.target} ENGINE={args.engine}"
            )
            missing += 1
            ok = False
        else:
            lines.append(f"  peer={peer}")
            lines.append(f"  python={ref.relative_to(ROOT)}")
            if spec.name.endswith(".npz"):
                ok = compare_npz(spec, peer, ref, lines)
            else:
                ok = compare_csv(spec, peer, ref, lines)
        failed += not ok
        lines.append(f"overall={'PASS' if ok else 'FAIL'}")
        report.extend(lines)
        print("\n".join(lines), flush=True)
    summary = f"summary: {len(specs)} files, {failed} failed ({missing} missing)"
    report.append(summary)
    print(summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n")
    if missing:
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
