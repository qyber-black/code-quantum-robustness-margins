# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""MATLAB and Octave scaling-evidence trees agree with Python.

``make run-xQRM-scaling-evidence ENGINE=matlab|octave`` writes
results/scaling-evidence-<engine>/. Every column except t_* wall times
(and exponents fitted to them) must match Python within the cross-engine
tolerances of scripts/_compare.py. Headers and row order must match. An
absent engine tree is skipped."""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from _compare import ATOL, RTOL  # noqa: E402

RESULTS = ROOT / "results"
FILES = ("scaling_evidence.csv", "scaling_fits.csv")


def _rows(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def mismatches(a: Path, b: Path) -> list[str]:
    """Differences between two scaling-evidence CSVs, wall times excluded."""
    ra, rb = _rows(a), _rows(b)
    if not ra or not rb or list(ra[0]) != list(rb[0]) or len(ra) != len(rb):
        return [f"{a.name}: headers or row counts differ"]
    out = []
    for i, (x, y) in enumerate(zip(ra, rb, strict=True)):
        for key in x:
            if key.startswith("t_"):
                continue
            try:
                fx, fy = float(x[key]), float(y[key])
            except ValueError:
                if x[key] != y[key]:
                    out.append(f"{a.name} row {i} {key}: {x[key]!r} vs {y[key]!r}")
                continue
            if math.isnan(fx) or math.isnan(fy):
                if math.isnan(fx) != math.isnan(fy):
                    out.append(f"{a.name} row {i} {key}: {fx} vs {fy}")
            elif abs(fx - fy) > ATOL + RTOL * max(abs(fx), abs(fy)):
                out.append(f"{a.name} row {i} {key}: {fx!r} vs {fy!r}")
    return out


@pytest.mark.parametrize("engine", ["matlab", "octave"])
def test_engine_tree_matches_python(engine):
    tree = RESULTS / f"scaling-evidence-{engine}"
    if not (tree / FILES[0]).exists():
        pytest.skip(f"no {engine} tree; make run-xQRM-scaling-evidence ENGINE={engine}")
    for name in FILES:
        ref = RESULTS / "scaling-evidence-python" / name
        assert ref.exists(), f"{ref} missing; make run-xQRM-scaling-evidence"
        bad = mismatches(tree / name, ref)
        assert not bad, "\n".join(bad[:20])


def test_comparison_catches_a_changed_value(tmp_path):
    """The comparison must fail on a changed value and ignore a wall time."""
    a = tmp_path / "a.csv"
    b = tmp_path / "b.csv"
    a.write_text("family,n,C_avg_d,t_pauli_med\nchain,2,1.5,0.1\n")
    b.write_text("family,n,C_avg_d,t_pauli_med\nchain,2,1.5,9.0\n")
    assert mismatches(a, b) == []
    b.write_text("family,n,C_avg_d,t_pauli_med\nchain,2,1.6,0.1\n")
    assert mismatches(a, b)
    b.write_text("family,n,C_avg_d,t_pauli_med\nchain,2,nan,0.1\n")
    assert mismatches(a, b)
