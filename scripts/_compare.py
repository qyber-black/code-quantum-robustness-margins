#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared comparison logic for the cross-engine table checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np

# Same algorithm in every engine; tolerance covers rounding only.
ATOL = 1e-10
RTOL = 1e-8

# Relative-error denominator floor; smaller values count as zero.
DENOM_FLOOR = 1e-15

# Offending rows listed per failing column.
MAX_LISTED = 5


def load_pair(path_a: Path, path_b: Path, label_a: str, label_b: str):
    """Read two named-column CSVs.

    ``(A, B, None)``, or ``(None, None, message)`` if row counts differ."""
    A = np.genfromtxt(path_a, delimiter=",", names=True)
    B = np.genfromtxt(path_b, delimiter=",", names=True)
    if A.shape[0] != B.shape[0]:
        return (
            None,
            None,
            (f"Row count mismatch: {label_a}={A.shape[0]} {label_b}={B.shape[0]}"),
        )
    return A, B, None


def compare_fields(A, B, fields, label_a: str, label_b: str):
    """Compare named columns of two tables.

    ``(ok, lines)``: one summary per field, then up to ``MAX_LISTED``
    failing rows."""
    ok = True
    lines = []
    for f in fields:
        a, b = A[f], B[f]
        absd = np.abs(a - b)
        denom = np.maximum(np.maximum(np.abs(a), np.abs(b)), DENOM_FLOOR)
        close = absd <= (ATOL + RTOL * denom)
        nfail = int((~close).sum())
        lines.append(
            f"{f}: max_abs={absd.max():.6e} "
            f"max_rel={(absd / denom).max():.6e} fail={nfail}"
        )
        if nfail:
            ok = False
            for i in np.where(~close)[0][:MAX_LISTED]:
                lines.append(
                    f"  fail row {i + 1}: {label_a}={a[i]!r} {label_b}={b[i]!r}"
                )
    return ok, lines


def write_report(out: Path, lines, ok: bool) -> int:
    """Write the report to ``out``, echo it, return the exit code."""
    lines = list(lines) + [f"overall={'PASS' if ok else 'FAIL'}"]
    text = "\n".join(lines) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text, end="")
    return 0 if ok else 1
