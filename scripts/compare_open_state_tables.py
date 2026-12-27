#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare open-system and state-example results of a peer with Python.

MATLAB or Octave tables in results/lindblad-margin-<engine>/ and
results/state-examples-<engine>/, column by column and row by row:

* open_margins, open_coherent, open_amp, open_threshold_sweep,
  open_threshold_cohort and five state-example tables against
  committed results/*-python/;
* dnorm_certificates.csv against run_dnorm_certificates.py --solver
  free, mixed_ctrl1.mat against run_mixed_example.py --dnorm closed.
  Committed Python files use the verified SDP, with no MATLAB or
  Octave counterpart. Both engines compute the solver-free bound and
  closed forms. Those two references go to build/parity-python/ and
  are recomputed only if missing or older than driver or library.

Text: exact. Numbers: ``atol + rtol * max(|a|, |b|)``. Default
(_compare.ATOL, _compare.RTOL) covers rounding; looser tolerances
below say why. Columns peers cannot compute (SDP values of
closed_limit.csv) are skipped and listed. One block per file,
overall=PASS|FAIL; report to --out. Exit 0 pass, 1 mismatch,
2 missing file."""

from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from _compare import ATOL, DENOM_FLOOR, MAX_LISTED, RTOL

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
BUILD_REF = ROOT / "build/parity-python"
LIB = sorted((ROOT / "python/src/qrobustness").glob("*.py"))

#: One-step radii, margins and crossings use fidelities that differ
#: in last bits (each engine has its own LAPACK expm and eigensolver).
#: Margins refined to MARGIN_TOL (1e-6); crossings bisected. One
#: last-bit flip moves the result by at most the bracket. 1e-8 covers
#: unbracketed quantities; brackets have their own tolerance.
BRACKET_RTOL = 1e-6

#: Evaluation counts follow the same comparisons. A flip changes
#: the count by a few evaluations.
EVALS_ATOL = 3.0

#: Solver-free diamond-norm bound: projected subgradient descent
#: along eigenvectors of degenerate matrices. Engine eigensolvers
#: return different bases of a degenerate eigenspace, so the descent
#: takes a different path and stops at a slightly different feasible
#: point (observed: 1e-9 relative, Octave vs NumPy). Both values are
#: verified upper bounds, so the tolerance is consistency, not
#: soundness: FREE_RTOL relative on raw and certified. Derived
#: columns inherit it: gap = certified - raw within twice the
#: largest value (6) times FREE_RTOL; rel_inflation = gap / raw
#: (raw >= 2) within half that; |certified - 2n| within 6 FREE_RTOL.
#: Feasibility shift: diagnostic below 1e-9 in both engines.
FREE_RTOL = 1e-7
FREE_GAP_ATOL = 2 * 6 * FREE_RTOL
SHIFT_ATOL = 1e-9

#: Finite-difference preparation speed: eigensolver rounding (1e-16)
#: divided by step 1e-6.
FD_RTOL = 1e-8
FD_ATOL = 1e-9


@dataclass
class Spec:
    """How one peer result file is compared."""

    tree: str
    name: str
    key: list[str]
    tol: dict[str, tuple[float, float]] = field(default_factory=dict)
    skip: dict[str, str] = field(default_factory=dict)
    reference: str | None = None


OPEN = "lindblad-margin"
STATES = "state-examples"

SPECS = [
    Spec(
        OPEN,
        "open_margins_0.999.csv",
        ["controller"],
        {
            "M_gamma": (0.0, BRACKET_RTOL),
            "M_gamma_upper": (0.0, BRACKET_RTOL),
            "conservatism_M": (0.0, BRACKET_RTOL),
            "n_evals": (EVALS_ATOL, 0.0),
        },
    ),
    Spec(
        OPEN,
        "open_coherent_0.999.csv",
        ["controller"],
        {
            "M": (0.0, BRACKET_RTOL),
            "ratio_M": (0.0, BRACKET_RTOL),
            "n_evals": (EVALS_ATOL, 0.0),
        },
    ),
    Spec(
        OPEN,
        "open_amp_0.999.csv",
        ["controller"],
        {
            "M_amp": (0.0, BRACKET_RTOL),
            "conservatism_amp": (0.0, BRACKET_RTOL),
            "M_diag": (0.0, BRACKET_RTOL),
            "conservatism_diag_iter": (0.0, BRACKET_RTOL),
        },
    ),
    Spec(OPEN, "open_threshold_sweep.csv", ["controller", "channel", "FT"]),
    Spec(OPEN, "open_threshold_cohort.csv", ["channel", "FT"]),
    Spec(
        OPEN,
        "dnorm_certificates.csv",
        ["generator", "n_qubits"],
        {
            "raw": (0.0, FREE_RTOL),
            "certified": (0.0, FREE_RTOL),
            "dev_closed_form": (6 * FREE_RTOL, 0.0),
            "gap": (FREE_GAP_ATOL, 0.0),
            "rel_inflation": (FREE_GAP_ATOL / 2, 0.0),
            "feas_shift": (SHIFT_ATOL, 0.0),
        },
        reference="dnorm",
    ),
    Spec(
        OPEN,
        "mixed_ctrl1",
        [],
        {"ray_M": (0.0, BRACKET_RTOL), "F": (ATOL, 0.0)},
        reference="mixed",
    ),
    Spec(
        STATES,
        "ghz_detuning_0.999.csv",
        ["n"],
        {
            "M_all": (0.0, BRACKET_RTOL),
            "M_upper_all": (0.0, BRACKET_RTOL),
            "n_evals_all": (EVALS_ATOL, 0.0),
        },
    ),
    Spec(
        STATES,
        "tfim_preparation_0.999.csv",
        ["L", "h0"],
        {
            "C_prep_fd": (FD_ATOL, FD_RTOL),
            "evals_minus": (EVALS_ATOL, 0.0),
            "evals_plus": (EVALS_ATOL, 0.0),
        },
    ),
    Spec(
        STATES,
        "ghz_dephasing_0.999.csv",
        ["n"],
        {
            "M": (0.0, BRACKET_RTOL),
            "M_upper": (0.0, BRACKET_RTOL),
            "n_evals": (EVALS_ATOL, 0.0),
        },
    ),
    Spec(
        STATES,
        "closed_limit.csv",
        ["structure"],
        {"free_certified": (0.0, FREE_RTOL)},
        skip={
            "sdp_raw": "SDP solver (cvxpy/CLARABEL) has no MATLAB/Octave peer",
            "sdp_certified": "SDP solver (cvxpy/CLARABEL) has no MATLAB/Octave peer",
            "sdp_solver": "SDP solver (cvxpy/CLARABEL) has no MATLAB/Octave peer",
        },
    ),
    Spec(STATES, "state_variance_0.999.csv", ["controller", "structure", "state"]),
]

#: Python reruns where the committed reference used the SDP.
REFERENCE_RUNS = {
    "dnorm": (
        "run_dnorm_certificates.py",
        ["--solver", "free"],
        "dnorm_certificates.csv",
    ),
    "mixed": ("run_mixed_example.py", ["--dnorm", "closed"], "mixed_ctrl1.npz"),
}


def reference_file(spec: Spec) -> Path:
    """Python table, recomputed if the rerun is stale."""
    if spec.reference is None:
        return RES / f"{spec.tree}-python" / spec.name
    script, flags, name = REFERENCE_RUNS[spec.reference]
    out = BUILD_REF / spec.tree
    path = out / name
    driver = ROOT / "scripts" / script
    newest = max(p.stat().st_mtime for p in [driver, *LIB])
    if not path.exists() or path.stat().st_mtime < newest:
        env = dict(os.environ, PYTHONPATH=str(ROOT / "python/src"))
        env.update(OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        cmd = [sys.executable, str(driver), *flags, "--out", str(out)]
        print("rerun:", " ".join(cmd[1:]), flush=True)
        subprocess.run(cmd, check=True, env=env, stdout=subprocess.DEVNULL)
    return path


def read_csv(path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Header and rows of a CSV, as text."""
    with path.open(newline="") as f:
        reader = csv.DictReader(f)
        return list(reader.fieldnames or []), list(reader)


def as_float(text: str) -> float | None:
    """Number in a field, or None."""
    try:
        return float(text)
    except ValueError:
        return None


def key_value(text: str) -> float | str:
    """Key as a number if it is one, else as text."""
    value = as_float(text)
    return text if value is None else value


def close(a: np.ndarray, b: np.ndarray, atol: float, rtol: float) -> np.ndarray:
    """Mixed closeness; equal infinities match."""
    with np.errstate(invalid="ignore"):
        absd = np.abs(a - b)
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), DENOM_FLOOR)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    return same | (absd <= atol + rtol * denom)


def column_line(name, a, b, atol, rtol, rows_a, rows_b, lines) -> bool:
    """Compare one numeric column; True if it passes."""
    ok_mask = close(a, b, atol, rtol)
    finite = np.isfinite(a) & np.isfinite(b)
    absd = np.where(finite, np.abs(a - b), 0.0)
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), DENOM_FLOOR)
    nfail = int((~ok_mask).sum())
    lines.append(
        f"  {name}: max_abs={absd.max(initial=0.0):.3e} "
        f"max_rel={np.where(finite, absd / denom, 0.0).max(initial=0.0):.3e} "
        f"atol={atol:g} rtol={rtol:g} fail={nfail}"
    )
    for i in np.where(~ok_mask)[0][:MAX_LISTED]:
        lines.append(f"    row {rows_a[i]}: peer={a[i]!r} python={b[i]!r}")
    return nfail == 0


def compare_csv(spec: Spec, peer: Path, ref: Path, lines: list[str]) -> bool:
    """Compare two CSV tables row by row in key order."""
    head_a, rows_a = read_csv(peer)
    head_b, rows_b = read_csv(ref)
    if head_a != head_b:
        lines.append(f"  columns differ: peer={head_a} python={head_b}")
        return False
    keys_a = [tuple(r[k] for k in spec.key) for r in rows_a]
    keys_b = [tuple(r[k] for k in spec.key) for r in rows_b]
    # Keys compare as numbers where they are numbers ("45" and "45.0").
    norm = [tuple(key_value(v) for v in k) for k in keys_a]
    normb = [tuple(key_value(v) for v in k) for k in keys_b]
    if norm != normb:
        lines.append(f"  rows differ: peer {len(rows_a)} rows, python {len(rows_b)}")
        missing = [k for k in normb if k not in norm][:MAX_LISTED]
        extra = [k for k in norm if k not in normb][:MAX_LISTED]
        lines.append(f"    only in python: {missing}  only in peer: {extra}")
        return False
    ok = True
    labels = [",".join(k) for k in keys_a]
    for col in head_a:
        if col in spec.key:
            continue
        if col in spec.skip:
            lines.append(f"  {col}: SKIPPED ({spec.skip[col]})")
            continue
        va = [r[col] for r in rows_a]
        vb = [r[col] for r in rows_b]
        # Empty field (e.g. no closed form for a coherent row) must
        # be empty in both tables. Numeric comparison uses NaN.
        blank = [
            i
            for i, (x, y) in enumerate(zip(va, vb, strict=True))
            if (x == "") != (y == "")
        ]
        if blank:
            lines.append(f"  {col}: empty in one table only, rows={len(blank)}")
            ok = False
            continue
        fa = [float("nan") if v == "" else as_float(v) for v in va]
        fb = [float("nan") if v == "" else as_float(v) for v in vb]
        if any(x is None for x in fa + fb):
            # Text: must agree exactly.
            bad = [i for i, (x, y) in enumerate(zip(va, vb, strict=True)) if x != y]
            lines.append(f"  {col}: text, mismatches={len(bad)}")
            for i in bad[:MAX_LISTED]:
                lines.append(f"    row {labels[i]}: peer={va[i]!r} python={vb[i]!r}")
            ok = ok and not bad
            continue
        atol, rtol = spec.tol.get(col, (ATOL, RTOL))
        ok &= column_line(
            col, np.array(fa), np.array(fb), atol, rtol, labels, labels, lines
        )
    return ok


def compare_arrays(spec: Spec, peer: Path, ref: Path, lines: list[str]) -> bool:
    """Compare a peer .mat file with a Python .npz, variable by variable."""
    from scipy.io import loadmat

    a = loadmat(peer)
    b = np.load(ref)
    ok = True
    for name in sorted(b.files):
        if name not in a:
            lines.append(f"  {name}: missing from the peer file")
            ok = False
            continue
        va = np.asarray(a[name], dtype=float)
        vb = np.asarray(b[name], dtype=float)
        # MATLAB stores scalars and vectors as 1 x n matrices.
        if va.size == vb.size and va.ndim <= 2 and vb.ndim <= 1:
            va, vb = va.ravel(), vb.ravel()
        if va.shape != vb.shape:
            lines.append(f"  {name}: shape peer={va.shape} python={vb.shape}")
            ok = False
            continue
        atol, rtol = spec.tol.get(name, (ATOL, RTOL))
        idx = [str(i) for i in range(va.size)]
        ok &= column_line(name, va.ravel(), vb.ravel(), atol, rtol, idx, idx, lines)
    return ok


def main() -> int:
    """Compare every file; one verdict per file."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True, choices=("matlab", "octave"))
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="report path (default build/<engine>_python_open_states_compare.txt)",
    )
    args = ap.parse_args()
    out = args.out or ROOT / f"build/{args.engine}_python_open_states_compare.txt"

    report: list[str] = []
    failed = missing = 0
    for spec in SPECS:
        is_arrays = spec.reference == "mixed"
        name = spec.name + (".mat" if is_arrays else "")
        peer = RES / f"{spec.tree}-{args.engine}" / name
        lines = [f"{spec.tree}/{name}"]
        if not peer.exists():
            lines.append(
                f"  missing {peer}; run make run-xQRM-"
                f"{'open' if spec.tree == OPEN else 'states'} ENGINE={args.engine}"
            )
            missing += 1
            ok = False
        else:
            ref = reference_file(spec)
            lines.append(f"  peer={peer.relative_to(ROOT)}")
            lines.append(f"  python={ref.relative_to(ROOT)}")
            if is_arrays:
                ok = compare_arrays(spec, peer, ref, lines)
            else:
                ok = compare_csv(spec, peer, ref, lines)
        failed += not ok
        lines.append(f"overall={'PASS' if ok else 'FAIL'}")
        report.extend(lines)
        print("\n".join(lines), flush=True)
    summary = f"summary: {len(SPECS)} files, {failed} failed ({missing} missing)"
    report.append(summary)
    print(summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(report) + "\n")
    if missing:
        return 2
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
