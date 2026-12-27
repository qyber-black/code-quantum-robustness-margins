#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Compare case-study margin tables of two engines.

Reads results/lipschitz-margin-<engine>/margins_table_0.999.csv for
--a (default matlab) and --b (default python), or --a-csv/--b-csv.
Compares fid, err and M, Mm, Mp, zeta per H0, H1, H2 within
_compare tolerances. The report goes to --out (default
build/<a>_<b>_full_compare.txt), overall=PASS|FAIL. The exit status is 0 on a pass,
1 on a mismatch and 2 if a table is missing."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from _compare import ATOL, RTOL, compare_fields, load_pair, write_report

ROOT = Path(__file__).resolve().parents[1]


def table(engine: str) -> Path:
    """Margins table of an engine's driver."""
    return ROOT / f"results/lipschitz-margin-{engine}/margins_table_0.999.csv"


def main() -> int:
    """Compare the two tables and write the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", default="matlab", help="Engine under test (default: matlab)")
    ap.add_argument("--b", default="python", help="Reference engine (default: python)")
    ap.add_argument("--a-csv", type=Path, default=None, help="Override the --a table")
    ap.add_argument("--b-csv", type=Path, default=None, help="Override the --b table")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()

    a_csv = args.a_csv or table(args.a)
    b_csv = args.b_csv or table(args.b)
    out = args.out or ROOT / f"build/{args.a}_{args.b}_full_compare.txt"

    for engine, csv_path in ((args.a, a_csv), (args.b, b_csv)):
        if not csv_path.exists():
            print(
                f"Missing {csv_path}; run make run-QRM-margins ENGINE={engine}",
                file=sys.stderr,
            )
            return 2

    A, B, err = load_pair(a_csv, b_csv, args.a, args.b)
    if err is not None:
        print(err, file=sys.stderr)
        return 1

    fields = ["fid", "err"]
    for tag in ("H0", "H1", "H2"):
        fields += [f"M_{tag}", f"Mm_{tag}", f"Mp_{tag}", f"zeta_{tag}"]

    lines = [
        f"Full {A.shape[0]}-controller {args.a} vs {args.b} comparison",
        f"{args.a}={a_csv}",
        f"{args.b}={b_csv}",
        f"atol={ATOL} rtol={RTOL}",
    ]
    ok, body = compare_fields(A, B, fields, args.a, args.b)
    return write_report(out, lines + body, ok)


if __name__ == "__main__":
    raise SystemExit(main())
