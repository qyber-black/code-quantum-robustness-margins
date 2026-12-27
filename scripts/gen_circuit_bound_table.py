#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Table of the enclosed circuit-bound comparison (tab_circuit_bound.tex).

Inputs: results/circuit-bound-enclosed/circuit_<ensemble>_0.999.csv and
check_circuit_<ensemble>_0.999.json for certify_circuit_bound.py
ensembles (threeq, cnot, scaling4q). Expected controllers from
multiparameter-margin-enclosed/ rays e0-e2, cnot-enclosed/cnot_margins,
scaling-enclosed/scaling4q_margins.

Each entry: ratio of certified lower ends as certify_circuit_bound.py
writes it (rounded down), our quantity over arXiv:2509.08481v2,
Eq. (11), control intervals as gates. Static: continued M and
sensitivity-aware one-step radius against covered prefix MB_static.
Average: theorem as stated, squared trace fidelity at F_T^2. Worst
case: eigenphase form, worst-case budget, MB_static_wc. Trajectory:
box radii r_FS and sensitivity-aware box radius against MB_tv
(worst-case forms against MB_tv_wc). Median [min, max] per ensemble
and structure.

A ratio the certifier skipped (listed under "skipped": four-qubit
worst-case box radius) prints as -- with a footer. Any other empty
ratio stops.

The run takes many hours. Missing or incomplete input (fewer rows
than the enclosed survey, or an empty ratio) stops with ensembles
and rows named; nothing is written. --allow-partial writes a table
from rows present, marked partial, for layout checks, and refuses
results/paper-xqrm/ so it cannot be synced.

Usage: python3 scripts/gen_circuit_bound_table.py [OUTPUT] [--results DIR]
       [--allow-partial]"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

from gen_paper_xqrm_macros import _setting
from gen_paper_xqrm_tables import spread

ROOT = Path(__file__).resolve().parents[1]
CERTIFIER = "certify_circuit_bound.py"

#: Enclosed survey per ensemble: (file, key column, key -> structure, label).
SURVEYS = {
    "threeq": (
        "multiparameter-margin-enclosed/rays_0.999.csv",
        "ray",
        {"e0": "H0", "e1": "H1", "e2": "H2"},
        "3-qubit",
    ),
    "cnot": ("cnot-enclosed/cnot_margins_0.999.csv", "structure", None, "CNOT"),
    "scaling4q": (
        "scaling-enclosed/scaling4q_margins_0.999.csv",
        "structure",
        None,
        "4-qubit",
    ),
}

#: (block label, [(column, LaTeX heading)]): ratio columns of the circuit CSV.
BLOCKS = (
    (
        "static class",
        (
            ("M_over_MBs", "$M/M^{\\mathrm{B}}$"),
            ("rchord_over_MBs", "$r_{\\mathrm{sa}}/M^{\\mathrm{B}}$"),
            ("Mwc_over_MBswc", "$M_{\\mathrm{wc}}/M^{\\mathrm{B}}_{\\mathrm{wc}}$"),
            (
                "rchordwc_over_MBswc",
                "$r_{\\mathrm{sa,wc}}/M^{\\mathrm{B}}_{\\mathrm{wc}}$",
            ),
        ),
    ),
    (
        "trajectory class",
        (
            ("rfs_over_MBtv", "$r_{\\mathrm{FS}}/M^{\\mathrm{B}}_{\\mathrm{tv}}$"),
            (
                "boxchord_over_MBtv",
                "$r^{\\mathrm{box}}_{\\mathrm{sa}}/M^{\\mathrm{B}}_{\\mathrm{tv}}$",
            ),
            (
                "rfswc_over_MBtvwc",
                "$r_{\\mathrm{FS,wc}}/M^{\\mathrm{B}}_{\\mathrm{tv,wc}}$",
            ),
            (
                "boxchordwc_over_MBtvwc",
                "$r^{\\mathrm{box}}_{\\mathrm{sa,wc}}/"
                "M^{\\mathrm{B}}_{\\mathrm{tv,wc}}$",
            ),
        ),
    ),
)


def _rows(path: Path) -> list[dict]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def expected_controllers(res: Path, name: str, structures) -> dict[str, list[int]]:
    """Controllers of each structure in the enclosed survey of ``name``."""
    rel, key, names, _label = SURVEYS[name]
    path = res / rel
    if not path.exists():
        raise SystemExit(
            f"ERROR: missing enclosed survey results/{rel}; produce it with "
            "scripts/certify_surveys.py"
        )
    out = {s: [] for s in structures}
    for r in _rows(path):
        s = r[key] if names is None else names.get(r[key])
        if s in out:
            out[s].append(int(r["controller"]))
    return {s: sorted(c) for s, c in out.items()}


def load(res: Path, allow_partial: bool):
    """[(label, structure, {column: array or None}, n_found, n_expected)],
    problems, and labels of ensembles with skipped ratios.

    A column is None when the check report lists it as skipped.
    """
    ensembles = _setting(CERTIFIER, "ENSEMBLES")
    structures = _setting(CERTIFIER, "STRUCTURES")
    if set(ensembles) != set(SURVEYS):
        raise SystemExit(
            f"ERROR: {CERTIFIER} runs {ensembles}; this table knows {tuple(SURVEYS)}."
        )
    cols = [c for _b, block in BLOCKS for c, _h in block]
    groups, problems, skipped_in = [], [], []
    for name in ensembles:
        label = SURVEYS[name][3]
        expect = expected_controllers(res, name, structures[name])
        csv_path = res / "circuit-bound-enclosed" / f"circuit_{name}_0.999.csv"
        json_path = res / "circuit-bound-enclosed" / f"check_circuit_{name}_0.999.json"
        if not csv_path.exists() or not json_path.exists():
            missing = [p.name for p in (csv_path, json_path) if not p.exists()]
            problems.append(f"{name}: missing {', '.join(missing)}")
            continue
        rows = _rows(csv_path)
        report = json.loads(json_path.read_text())
        if report.get("rows") != len(rows):
            problems.append(
                f"{name}: {json_path.name} reports {report.get('rows')} rows, "
                f"{csv_path.name} has {len(rows)}"
            )
        skipped = set(report.get("skipped", {}).get("ratios", []))
        unknown = skipped - set(cols)
        if unknown:
            problems.append(f"{name}: skipped ratios not in this table {unknown}")
        filled = [k for k in cols if k not in skipped]
        if skipped & set(cols):
            skipped_in.append(label)
        by = {(r["structure"], int(r["controller"])): r for r in rows}
        for s in structures[name]:
            have = [c for c in expect[s] if (s, c) in by]
            absent = [c for c in expect[s] if (s, c) not in by]
            if absent:
                problems.append(
                    f"{name} {s}: {len(have)} of {len(expect[s])} controllers "
                    f"(first absent: {absent[0]})"
                )
            empty = [
                (c, k) for c in have for k in filled if by[(s, c)].get(k, "") == ""
            ]
            if empty:
                problems.append(
                    f"{name} {s}: empty ratios (zero circuit-bound margin?) {empty[:4]}"
                )
                have = [c for c in have if all(by[(s, c)].get(k, "") for k in filled)]
            stray = [(c, k) for c in have for k in skipped if by[(s, c)].get(k, "")]
            if stray:
                problems.append(f"{name} {s}: values in skipped ratios {stray[:4]}")
            if not have:
                continue
            data = {
                k: np.array([float(by[(s, c)][k]) for c in have])
                if k in filled
                else None
                for k in cols
            }
            groups.append((label, s, data, len(have), len(expect[s])))
    return groups, problems, skipped_in


def write(path: Path, groups, partial: bool, skipped_in=()) -> None:
    ncol = 2 + max(len(block) for _b, block in BLOCKS)
    with path.open("w") as f:
        f.write(
            "% Auto-generated by scripts/gen_circuit_bound_table.py -- do not edit\n"
        )
        f.write(
            "\\setlength{\\tabcolsep}{3.5pt}\n"
            f"\\begin{{tabular}}{{ll{'c' * (ncol - 2)}}}\n\\hline\n"
        )
        if partial:
            f.write(
                f"\\multicolumn{{{ncol}}}{{l}}{{PARTIAL: not every controller "
                "is enclosed yet} \\\\\n\\hline\n"
            )
        for b, (block, heads) in enumerate(BLOCKS):
            if b:
                f.write("\\hline\n")
            f.write(
                f"model & {block} & "
                + " & ".join(h for _c, h in heads)
                + " \\\\\n\\hline\n"
            )
            for label, s, data, n, n_exp in groups:
                lab = "drift" if s == "H0" else f"${s[0]}_{s[1:]}$"
                count = f"{n}" if n == n_exp else f"{n} of {n_exp}"
                f.write(
                    f"{label} ({count}) & {lab} & "
                    + " & ".join(
                        "--" if data[c] is None else spread(data[c], ratio=True)
                        for c, _h in heads
                    )
                    + " \\\\\n"
                )
        f.write(
            f"\\hline\n\\multicolumn{{{ncol}}}{{l}}{{certified lower ends over "
            "certified lower ends, median [min, max] over the controllers;}\\\\\n"
            f"\\multicolumn{{{ncol}}}{{l}}{{$M^{{\\mathrm{{B}}}}$: Eq.~(11) of "
            "arXiv:2509.08481v2, control intervals as gates; average case "
            "at $F_T^2$,}\\\\\n"
            f"\\multicolumn{{{ncol}}}{{l}}{{worst case: our corollary of "
            "Eq.~(59) with the worst-case budget;}\\\\\n"
            f"\\multicolumn{{{ncol}}}{{l}}{{$M^{{\\mathrm{{B}}}}_{{\\mathrm{{tv}}}}$: "
            "our trajectory relaxation of the interval-wise application.}\\\\\n"
        )
        if skipped_in:
            f.write(
                f"\\multicolumn{{{ncol}}}{{l}}{{--: worst-case box radius not "
                f"enclosed ({', '.join(skipped_in)}; cost).}}\\\\\n"
            )
        f.write("\\hline\n\\end{tabular}\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument(
        "output",
        nargs="?",
        type=Path,
        default=ROOT / "results/paper-xqrm/tables/tab_circuit_bound.tex",
    )
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument(
        "--allow-partial",
        action="store_true",
        help="write from the rows present (layout check; not under results/paper-xqrm)",
    )
    args = ap.parse_args()
    out = args.output.resolve()
    if args.allow_partial and (ROOT / "results/paper-xqrm") in out.parents:
        raise SystemExit(
            "ERROR: --allow-partial refuses to write under results/paper-xqrm/, "
            "which make sync-xQRM copies into the paper."
        )
    groups, problems, skipped_in = load(args.results, args.allow_partial)
    if problems and not args.allow_partial:
        raise SystemExit(
            "ERROR: the enclosed circuit-bound comparison is incomplete:\n  "
            + "\n  ".join(problems)
            + f"\nRun scripts/{CERTIFIER} (make run-xQRM-certify) to completion "
            "before generating tab_circuit_bound.tex; nothing was written."
        )
    if problems:
        print("WARNING: partial table:\n  " + "\n  ".join(problems), file=sys.stderr)
    if not groups:
        raise SystemExit("ERROR: no circuit-bound rows to tabulate.")
    out.parent.mkdir(parents=True, exist_ok=True)
    write(out, groups, partial=bool(problems), skipped_in=skipped_in)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
