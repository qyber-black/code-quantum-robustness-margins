#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare KLR and time-bandwidth driver results of a peer with Python.

MATLAB or Octave tables of run_cnot_case_study, run_duration_sweep,
run_scaling_example, run_single_qubit_example, run_klr_continuation,
run_kosut_validity, run_budget_sweep, run_berberich_comparison,
run_circuit_comparison and run_klr_trajectory_bracket in
results/<tree>-<engine>/, against committed results/<tree>-python/.

Each row depends only on its controller and structure, so a peer may
run on the first N controllers ('controllers' or 'first', Makefile).
Its rows must then be the first Python rows; only those are compared.
Text: exact. Numbers: ``atol + rtol * max(|a|, |b|)``. Default
(_compare.ATOL, _compare.RTOL) covers rounding; looser tolerances
below say why. Wall times (t_*) skipped. One block per file,
overall=PASS|FAIL; report to --out. The exit status is 0 on a pass, 1 on a mismatch
and 2 if a file is missing."""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from _compare import ATOL, DENOM_FLOOR, MAX_LISTED, RTOL
from compare_open_state_tables import as_float, column_line, read_csv

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
#: The threshold of every compared table.
FT = 0.999

#: Margins refined to 1e-8 (driver MARGIN_TOL). A last-bit fidelity
#: flip moves M or M_upper by at most the bracket width.
BRACKET_RTOL = 2e-8

#: Quantities through arccos F0 (r_FS, angular absorption of 1 - F0
#: in M^K and M^K_tv, path and chord radii) scale with angle budget
#: arccos F_T - arccos F0 to first order. 1 - F0 down to 1e-15, where
#: arccos slope 1/sqrt(2 (1 - F0)) reaches 3e7. A few-ulp F0
#: difference moves arccos F0 by up to 1e-8, relative 5e-7 of the
#: budget. Such a column passes, per row, within ACOS_SLACK times
#: the relative budget change from the two engines' F0 values, plus
#: RTOL: F0 must explain the difference. Observed: rfs exactly that
#: change, KM and KMtv 0.6 to 0.9 of it.
ACOS_SLACK = 1.5

#: 1 - F0 itself: an absolute difference of a few ulps of F0.
ERR_ATOL = 1e-14

#: CNOT dephasing: Python uses verified SDP diamond norm
#: (4.0000000728, CLARABEL); peers use closed form 2n = 4, so
#: r0_gamma differs by that factor (1.8e-8). M_gamma: open margin
#: tolerance 1e-6.
DNORM_RTOL = 1e-7
OPEN_BRACKET_RTOL = 1e-6

#: Exact pi pulse: F0 = 1; propagators round it by a few units of
#: 1e-16 (peer clips F0 > 1 to 1). r_FS uses arccos F0, 3e-8 at
#: 1 - 4.4e-16, 7e-7 of budget arccos F_T. m_adv bisection starts
#: at r_FS, so midpoints inherit that offset if every decision
#: agrees. A flip would move m_adv by the step, 1e-2.
PI_PULSE_RTOL = 1e-6

#: Continuation evaluation and centre counts follow bracket
#: decisions; COUNT_ATOL covers one last-bit flip. CNOT controller 8,
#: H0, path rule: an evaluation 3e-15 from F_T was safe in Python
#: (0.99900000000000277) and unsafe in Octave (0.99899999999999622).
#: Python's safe point on the threshold has radius 5e-15, so it
#: continued from the previous centre, 2.3e-10 away, covering about
#: 60% of the gap per step down to 1e-14: 10 evaluations and 8
#: centres more. Margins agree to 1e-11. Without a flip, counts
#: differ by at most 2 (MATLAB and Octave, 150 rows).
COUNT_ATOL = 12.0

#: Adversarial minima: L-BFGS-B (qrobustness.lbfgsb, SciPy) from
#: the same seeded starts reaches the same local minima. Iterates
#: agree to rounding. Stop: relative decrease 2.2e-9 per iteration
#: (ftol), so rounding-separated paths can stop several steps
#: apart. Observed: 1e-13 on the control grid, up to 1.9e-8 on x16
#: (512 intervals). Tables quote six decimals.
ADV_ATOL = 1e-7

#: Circuit-bound tables (run_circuit_comparison). Every margin
#: scales with beta = arccos F_T - arccos F0 (average) or F0_wc
#: (worst case). Static margins solve C + s <= sin beta or
#: s + 2 asin(C / 2) <= beta. Trajectory relaxation and
#: interval-wise M^B (MB_ind_old, MB_sys_old, through 1 - F0)
#: likewise scale with the budget. r_FS, chord and box radii are
#: budget over a constant, conditioned by arccos of the fidelity
#: column their budget uses (ACOS_SLACK). MB_static_phase is the
#: eigenphase at the largest certified offset, proportional to
#: average-budget margins. Observed: at most 0.62 of the allowance
#: (budget column; 9.8e-8 relative, CNOT, MATLAB; 3.9e-8 Octave).
#: Worst-case columns agree to 1e-14.
CIRCUIT_ACOS = {
    r"budget|MB_static(_pf)?(_plus|_minus)?|MB_static_phase|MB_tv(_pf)?"
    r"|MB_(ind|sys)_old|rfs|r_chord|box_chord": "F0",
    r"budget_wc|MB_static_wc(_plus|_minus)?|MB_tv_wc|rfs_wc|r_chord_wc"
    r"|box_chord_wc": "F0_wc",
}

#: KLR trajectory bracket (run_klr_trajectory_bracket): upper end
#: over all shifts, bisection gap, attaining shift, lower measure
#: bounds (see Spec).
KLR_HI_RTOL = 2e-6
KLR_GAP_ATOL = 2e-6
KLR_SHIFT_ATOL = 1e-3
KLR_W_RTOL = 1e-8

#: Bound evaluations of three static searches. Scan steps
#: max(m0, x) / 128, m0 from sin(beta). Bisections stop on relative
#: width, so a last-bit budget move can add or drop one evaluation
#: per ray and search (six rays). Observed: equal in every row.
CIRCUIT_EVALS_ATOL = 6.0


@dataclass
class Spec:
    """How one peer result file is compared."""

    tree: str
    name: str
    key: list[str]
    tol: dict[str, tuple[float, float]] = field(default_factory=dict)
    pattern_tol: list[tuple[str, tuple[float, float]]] = field(default_factory=list)
    skip_pattern: str | None = None
    comment: bool = False
    #: column pattern -> fidelity column whose arccos conditions it
    acos: dict[str, str] = field(default_factory=dict)

    def tolerance(self, col: str) -> tuple[float, float]:
        if col in self.tol:
            return self.tol[col]
        for pat, tol in self.pattern_tol:
            if re.fullmatch(pat, col):
                return tol
        return (ATOL, RTOL)


BRACKET = (ATOL, BRACKET_RTOL)

SPECS = (
    [
        Spec(
            "cnot",
            "cnot_margins_0.999.csv",
            ["controller", "seed"],
            {
                "err": (ERR_ATOL, 0.0),
                "M_gamma": (0.0, OPEN_BRACKET_RTOL),
                "r0_gamma": (0.0, DNORM_RTOL),
                "gamma_star": (0.0, OPEN_BRACKET_RTOL),
            },
            [(r"M_.*", BRACKET)],
            acos={r"(rfs|KM|KMtv)_.*": "fid"},
        ),
        Spec(
            "cnot",
            "duration_sweep_0.999.csv",
            ["tf", "tau", "seed"],
            {"M": BRACKET},
            acos={r"rfs|KM|KMtv": "fid"},
        ),
        Spec(
            "scaling",
            "scaling4q_margins_0.999.csv",
            ["controller", "seed"],
            {
                "err": (ERR_ATOL, 0.0),
                "n_evals_iter": (COUNT_ATOL, 0.0),
                "n_steps_iter": (COUNT_ATOL, 0.0),
            },
            [(r"M_.*", BRACKET)],
            acos={r"(rfs|KM|KMtv)_.*": "fid"},
        ),
        Spec(
            "single-qubit",
            "single_qubit_0.999.csv",
            ["structure"],
            {
                "M": BRACKET,
                "M_upper": BRACKET,
                # brentq (Python, xtol 2e-12) against fzero (TolX 2e-12).
                "delta_star": (1e-11, 0.0),
                "r_fs": (0.0, PI_PULSE_RTOL),
                "m_adv": (0.0, PI_PULSE_RTOL),
            },
        ),
        Spec(
            "new-methods",
            "klr_continuation_0.999.csv",
            ["controller", "structure"],
            {},
            [
                (r"(M|Mup)_.*", BRACKET),
                (r"[nc]_.*", (COUNT_ATOL, 0.0)),
            ],
            skip_pattern=r"t_.*",
            acos={r"r_(path|chord|klr)": "F0", r"r_(path|chord|klr)_wc": "F0_wc"},
        ),
        Spec(
            "time-bandwidth-bound",
            "validity_0.999.csv",
            ["controller", "structure"],
            {},
            [(r"Fmin_.*", (ADV_ATOL, 0.0)), (r"omega_.*", (0.0, 1e-4))],
        ),
        Spec(
            "time-bandwidth-bound",
            "validity_0.999_tv.csv",
            ["controller", "structure"],
            {},
            [(r"Fmin_.*", (ADV_ATOL, 0.0)), (r"omega_.*", (0.0, 1e-4))],
        ),
        Spec(
            "time-bandwidth-bound",
            "budget_sweep_ctrl16_H1.csv",
            [],
            {},
            [(r"Fmin_.*", (ADV_ATOL, 0.0))],
            comment=True,
        ),
        # Interval-wise M^B from the stored nominal error (no arccos F0
        # of a recomputed fidelity): rounding throughout. shift_sys is
        # the arg-max of a golden-section search on a flat maximum.
        # Observed within 1.1e-11 relative, inside the rounding default.
        Spec(
            "time-bandwidth-bound",
            "berberich_comparison_0.999.csv",
            ["controller", "structure"],
        ),
    ]
    + [
        # KLR trajectory bracket (run_klr_trajectory_bracket). Lower
        # end and upper end at its shift use arccos of the absorbed
        # fidelity column (ACOS_SLACK). Upper end over all shifts:
        # largest leaf bound of a bisection that halves a leaf whose
        # bound exceeds (1 + 1e-6) times the best point value, so a
        # rounding flip moves it within that slack (KLR_HI_RTOL).
        # Attaining shift (klr_shift_hi*) lies on a flat maximum;
        # compared within KLR_SHIFT_ATOL of the shift scale. Lower
        # measure bounds: ascent that stops at a fixed sign pattern;
        # equal patterns agree to rounding (KLR_W_RTOL).
        Spec(
            "time-bandwidth-bound",
            f"klr_tv_bracket_{name}_0.999.csv",
            key,
            {"klr_gap": (KLR_GAP_ATOL, 0.0), "klr_gap_wc": (KLR_GAP_ATOL, 0.0)},
            [
                (r"KMtv(wc)?_hi", (0.0, KLR_HI_RTOL)),
                (r"klr_shift_hi(_wc)?", (KLR_SHIFT_ATOL, 0.0)),
                (r"w(avg|dev)traj(_lo)?", (0.0, KLR_W_RTOL)),
            ],
            acos={
                r"KMtv_lo|KMtv_hi_shift": "fid",
                r"KMtvwc_lo|KMtvwc_hi_shift": "fidwc",
            },
        )
        for name, key in (
            ("single_qubit", ["structure"]),
            ("cnot", ["controller", "seed", "structure"]),
            ("duration", ["tf", "tau", "seed"]),
            ("threeq", ["controller", "structure"]),
            ("scaling4q", ["controller", "seed", "structure"]),
        )
    ]
    + [
        Spec(
            "circuit-bound",
            f"circuit_{name}_0.999.csv",
            ["controller", "structure"],
            {"MB_static_n": (CIRCUIT_EVALS_ATOL, 0.0)},
            acos=dict(CIRCUIT_ACOS),
        )
        for name in ("threeq", "cnot", "scaling4q")
    ]
)


def strip_comment(path: Path) -> tuple[Path, dict[str, float]]:
    """Copy without trailing '# k=v ...' line, and those values."""
    lines = path.read_text().splitlines()
    values: dict[str, float] = {}
    keep = []
    for line in lines:
        if line.startswith("#"):
            for tok in line.lstrip("# ").split():
                k, _, v = tok.partition("=")
                values[k] = float(v)
        else:
            keep.append(line)
    out = ROOT / "build/parity-compare" / f"{path.parent.name}_{path.name}"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(keep) + "\n")
    return out, values


def acos_line(col, fa, fb, rows_a, rows_b, fcol, labels, lines) -> bool:
    """Compare an arccos-F0-conditioned column (ACOS_SLACK)."""
    a, b = np.array(fa), np.array(fb)
    Fa = np.minimum([float(r[fcol]) for r in rows_a], 1.0)
    Fb = np.minimum([float(r[fcol]) for r in rows_b], 1.0)
    budget = np.arccos(FT) - np.arccos(Fb)
    explained = np.abs(np.arccos(Fa) - np.arccos(Fb)) / budget
    rtol = RTOL + ACOS_SLACK * explained
    denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), DENOM_FLOOR)
    absd = np.abs(a - b)
    good = (a == b) | (absd <= rtol * denom)
    lines.append(
        f"  {col}: max_rel={(absd / denom).max(initial=0.0):.3e} "
        f"max_rel/allowed={(absd / denom / rtol).max(initial=0.0):.3g} "
        f"(arccos {fcol}) fail={int((~good).sum())}"
    )
    for i in np.where(~good)[0][:MAX_LISTED]:
        lines.append(f"    row {labels[i]}: peer={a[i]!r} python={b[i]!r}")
    return bool(good.all())


def compare(spec: Spec, peer: Path, ref: Path, lines: list[str]) -> bool:
    """Compare peer table with leading Python rows."""
    head_a, rows_a = read_csv(peer)
    head_b, rows_b = read_csv(ref)
    if head_a != head_b:
        lines.append(f"  columns differ: peer={head_a} python={head_b}")
        return False
    if not rows_a or len(rows_a) > len(rows_b):
        lines.append(f"  rows: peer {len(rows_a)}, python {len(rows_b)}")
        return False
    rows_b = rows_b[: len(rows_a)]
    keys_a = [
        tuple(float(r[k]) if as_float(r[k]) is not None else r[k] for k in spec.key)
        for r in rows_a
    ]
    keys_b = [
        tuple(float(r[k]) if as_float(r[k]) is not None else r[k] for k in spec.key)
        for r in rows_b
    ]
    if keys_a != keys_b:
        lines.append("  row keys differ from the leading Python rows")
        return False
    lines.append(f"  rows compared: {len(rows_a)} of {len(read_csv(ref)[1])}")
    labels = [",".join(r[k] for k in spec.key) or str(i) for i, r in enumerate(rows_a)]
    ok = True
    for col in head_a:
        if col in spec.key:
            continue
        if spec.skip_pattern and re.fullmatch(spec.skip_pattern, col):
            lines.append(f"  {col}: SKIPPED (wall time)")
            continue
        va = [r[col] for r in rows_a]
        vb = [r[col] for r in rows_b]
        # A blank cell is a value the driver did not compute (omega_* of
        # validity tables: one row of 183). NaN, so blanks in both match
        # and a blank against a number fails, and the numeric tolerance
        # still applies to the rows that have values.
        fa = [np.nan if v == "" else as_float(v) for v in va]
        fb = [np.nan if v == "" else as_float(v) for v in vb]
        if any(x is None for x in fa + fb):
            bad = [i for i, (x, y) in enumerate(zip(va, vb, strict=True)) if x != y]
            lines.append(f"  {col}: text, mismatches={len(bad)}")
            for i in bad[:MAX_LISTED]:
                lines.append(f"    row {labels[i]}: peer={va[i]!r} python={vb[i]!r}")
            ok = ok and not bad
            continue
        pat = next((p for p in spec.acos if re.fullmatch(p, col)), None)
        if pat is not None:
            ok &= acos_line(col, fa, fb, rows_a, rows_b, spec.acos[pat], labels, lines)
            continue
        atol, rtol = spec.tolerance(col)
        ok &= column_line(
            col, np.array(fa), np.array(fb), atol, rtol, labels, labels, lines
        )
    return ok


def main() -> int:
    """Compare every file; one verdict per file."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--engine", required=True, choices=("matlab", "octave"))
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="report path (default build/<engine>_python_time_bandwidth_compare.txt)",
    )
    ap.add_argument(
        "--peer-dir",
        type=Path,
        default=None,
        help="read the peer tables from this directory instead of "
        "results/<tree>-<engine>/",
    )
    ap.add_argument(
        "--peer-root",
        type=Path,
        default=None,
        help="read the peer tables from <peer-root>/<tree>-<engine>/ "
        "(a reduced run, e.g. make parity-drivers)",
    )
    ap.add_argument(
        "--python-dir",
        type=Path,
        default=None,
        help="read the Python tables from this directory instead of "
        "results/<tree>-python/ (a fresh reference run)",
    )
    ap.add_argument(
        "--files",
        nargs="+",
        default=None,
        help="compare only these file names (default: every table above)",
    )
    args = ap.parse_args()
    specs = SPECS
    if args.files:
        unknown = sorted(set(args.files) - {s.name for s in SPECS})
        if unknown:
            ap.error(f"no comparison defined for {unknown}")
        specs = [s for s in SPECS if s.name in args.files]
    out = args.out or ROOT / f"build/{args.engine}_python_time_bandwidth_compare.txt"

    report: list[str] = []
    failed = missing = 0
    for spec in specs:
        tree = (args.peer_root or RES) / f"{spec.tree}-{args.engine}"
        peer = (args.peer_dir or tree) / spec.name
        ref = (args.python_dir or RES / f"{spec.tree}-python") / spec.name
        lines = [f"{spec.tree}/{spec.name}"]
        if not peer.exists():
            lines.append(f"  missing {peer}")
            missing += 1
            ok = False
        else:
            lines.append(f"  peer={peer}")
            lines.append(f"  python={ref}")
            if spec.comment:
                pa, ca = strip_comment(peer)
                pb, cb = strip_comment(ref)
                ok = compare(spec, pa, pb, lines)
                for k in sorted(set(ca) | set(cb)):
                    a, b = ca.get(k, np.nan), cb.get(k, np.nan)
                    # The comment line holds 7 significant digits.
                    good = abs(a - b) <= 1e-6 * max(abs(a), abs(b))
                    lines.append(f"  # {k}: peer={a!r} python={b!r} ok={good}")
                    ok &= bool(good)
            else:
                ok = compare(spec, peer, ref, lines)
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
