# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Trajectory-bracket and circuit-bound tables refuse incomplete input.

tab_trajectory_brackets (gen_paper_xqrm_tables.py) needs an enclosed
violating trajectory above every certified box radius; tab_circuit_bound
(gen_circuit_bound_table.py) needs every controller of the three ensembles.
Both tables are checked on edited or truncated copies of the committed results.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import gen_paper_xqrm_tables as tables  # noqa: E402

RES = ROOT / "results"
SURVEYS = [path for _n, _l, path, *_ in tables.TRAJECTORY_ENSEMBLES]


def _copy(tmp: Path, rel: str) -> Path:
    (tmp / rel).parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(RES / rel, tmp / rel)
    return tmp / rel


def _rewrite(path: Path, edit) -> None:
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    head = list(rows[0])
    rows = edit(rows)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=head, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


_HAVE_BRACKETS = all(
    (RES / p).exists() for p in SURVEYS + [tables.TRAJECTORY_WITNESSES]
)


@pytest.mark.skipif(not _HAVE_BRACKETS, reason="enclosed results not present")
def test_trajectory_brackets_are_complete_and_ordered(tmp_path):
    for p in SURVEYS:
        _copy(tmp_path, p)
    wit = _copy(tmp_path, tables.TRAJECTORY_WITNESSES)
    groups = tables.trajectory_brackets(tmp_path)
    assert len(groups) == 3 + 3 + 5
    for _label, _s, cases in groups:
        for lo, up in cases.values():
            assert len(lo) and (up > lo).all()

    # A witness below its certified radius contradicts the certificate.
    def lower(rows):
        rows[0]["amp_hi"] = "1e-9"
        return rows

    _rewrite(wit, lower)
    with pytest.raises(SystemExit, match="below the certified radius"):
        tables.trajectory_brackets(tmp_path)

    # A surveyed controller without a witness leaves the bracket open.
    _copy(tmp_path, tables.TRAJECTORY_WITNESSES)
    _rewrite(wit, lambda rows: rows[1:])
    with pytest.raises(SystemExit, match="no enclosed violating trajectory"):
        tables.trajectory_brackets(tmp_path)


CIRCUIT = RES / "circuit-bound-enclosed" / "circuit_threeq_0.999.csv"
SCRIPT = ROOT / "scripts" / "gen_circuit_bound_table.py"
CIRCUIT_SURVEYS = (
    "multiparameter-margin-enclosed/rays_0.999.csv",
    "cnot-enclosed/cnot_margins_0.999.csv",
    "scaling-enclosed/scaling4q_margins_0.999.csv",
)


def _run(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *map(str, args)],
        capture_output=True,
        text=True,
        cwd=ROOT,
    )


def _synthetic_complete(tmp: Path) -> None:
    """Every expected controller, each a copy of one real enclosed row."""
    import gen_circuit_bound_table as gct
    from gen_paper_xqrm_macros import _setting

    with CIRCUIT.open(newline="") as f:
        template = next(csv.DictReader(f))
    structures = _setting(gct.CERTIFIER, "STRUCTURES")
    out = tmp / "circuit-bound-enclosed"
    out.mkdir(parents=True, exist_ok=True)
    for name in structures:
        expect = gct.expected_controllers(tmp, name, structures[name])
        rows = [
            {**template, "controller": str(c), "structure": s}
            for s in structures[name]
            for c in expect[s]
        ]
        with (out / f"circuit_{name}_0.999.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(template), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        (out / f"check_circuit_{name}_0.999.json").write_text(
            json.dumps({"ensemble": name, "rows": len(rows)})
        )


@pytest.mark.skipif(
    not CIRCUIT.exists() or not all((RES / p).exists() for p in CIRCUIT_SURVEYS),
    reason="no enclosed circuit-bound rows",
)
def test_circuit_table_needs_every_controller(tmp_path):
    for p in CIRCUIT_SURVEYS:
        _copy(tmp_path, p)
    _copy(tmp_path, "circuit-bound-enclosed/circuit_threeq_0.999.csv")
    _copy(tmp_path, "circuit-bound-enclosed/check_circuit_threeq_0.999.json")
    out = tmp_path / "tab_circuit_bound.tex"
    # Partial or missing ensembles: a clear error and no table.
    r = _run(out, "--results", tmp_path)
    assert r.returncode != 0
    assert "incomplete" in r.stderr and "cnot: missing" in r.stderr
    assert not out.exists()
    # A partial table only on request, marked, and never under
    # results/paper-xqrm.
    r = _run(out, "--results", tmp_path, "--allow-partial")
    assert r.returncode == 0, r.stderr
    assert "PARTIAL" in out.read_text()
    r = _run(
        ROOT / "results/paper-xqrm/tables/tab_circuit_bound.tex",
        "--results",
        tmp_path,
        "--allow-partial",
    )
    assert r.returncode != 0 and "refuses" in r.stderr
    # Every controller present: a complete table.
    _synthetic_complete(tmp_path)
    out.unlink()
    r = _run(out, "--results", tmp_path)
    assert r.returncode == 0, r.stderr
    text = out.read_text()
    assert "PARTIAL" not in text
    assert re.search(r"\(\d+ of \d+\)", text) is None
    assert all(f"{label} (" in text for label in ("3-qubit", "CNOT", "4-qubit"))


def _blank_four_qubit_wc(tmp: Path, report_skip: bool) -> None:
    """Empty the four-qubit worst-case box ratio, declared skipped or not."""
    out = tmp / "circuit-bound-enclosed"
    path = out / "circuit_scaling4q_0.999.csv"
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["boxchordwc_over_MBtvwc"] = ""
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    report = {"ensemble": "scaling4q", "rows": len(rows)}
    if report_skip:
        report["skipped"] = {
            "parts": ["wc"],
            "columns": ["box_chord_wc_lo"],
            "ratios": ["boxchordwc_over_MBtvwc"],
        }
    (out / "check_circuit_scaling4q_0.999.json").write_text(json.dumps(report))


@pytest.mark.skipif(
    not CIRCUIT.exists() or not all((RES / p).exists() for p in CIRCUIT_SURVEYS),
    reason="no enclosed circuit-bound rows",
)
def test_circuit_table_skipped_ratio(tmp_path):
    """A ratio the certifier skipped on purpose prints as --; others stop."""
    for p in CIRCUIT_SURVEYS:
        _copy(tmp_path, p)
    _synthetic_complete(tmp_path)
    out = tmp_path / "tab_circuit_bound.tex"
    # Empty but not declared skipped: an error and no table.
    _blank_four_qubit_wc(tmp_path, report_skip=False)
    r = _run(out, "--results", tmp_path)
    assert r.returncode != 0 and "empty ratios" in r.stderr
    assert not out.exists()
    # Declared skipped in the check report: -- on the four-qubit rows only.
    _blank_four_qubit_wc(tmp_path, report_skip=True)
    r = _run(out, "--results", tmp_path)
    assert r.returncode == 0, r.stderr
    text = out.read_text()
    four = [ln for ln in text.splitlines() if ln.startswith("4-qubit (")]
    other = [ln for ln in text.splitlines() if ln.startswith(("3-qubit (", "CNOT ("))]
    assert four and all(
        ln.rstrip(" \\").endswith("& --") for ln in four[len(four) // 2 :]
    )
    assert not any("& --" in ln for ln in other)
    assert "not enclosed (4-qubit; cost)" in text
