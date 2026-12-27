# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Paper data-dependent sentences hold, and their checks can fail.

scripts/text_claims.py guards sentences that state results in words; sync
stops when one no longer holds. These tests run the checks on committed
results and on a copy edited to contradict two of them. The copy holds
exactly the files that the claims declare as inputs.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

import text_claims  # noqa: E402

RES = ROOT / "results"


def _needed() -> list[str]:
    return text_claims.claim_inputs()


def _have_all() -> bool:
    return all((RES / p).exists() for p in _needed())


@pytest.mark.skipif(not _have_all(), reason="results not present")
def test_committed_results_support_the_text():
    failed = [(c.sentence, why) for c, why in text_claims.check_claims(RES) if why]
    assert not failed, failed


@pytest.mark.skipif(not _have_all(), reason="results not present")
def test_checks_detect_contradicting_data(tmp_path):
    for p in _needed():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RES / p, tmp_path / p)
    # Claims the committed data already contradict (reported by the test
    # above) are not what this test is about.
    before = {c.check.__name__ for c, why in text_claims.check_claims(tmp_path) if why}
    # Swap the NOT-pulse rows: the orderings of the text are then reversed.
    tab = tmp_path / "paper-xqrm/tables/tab_not_reversal.tex"
    lines = tab.read_text().splitlines()
    i = next(k for k, s in enumerate(lines) if s.startswith("Constant"))
    j = next(k for k, s in enumerate(lines) if s.startswith("Sensitivity-cancelled"))
    a, b = lines[i].split("&", 1), lines[j].split("&", 1)
    lines[i], lines[j] = a[0] + "&" + b[1], b[0] + "&" + a[1]
    tab.write_text("\n".join(lines) + "\n")
    # Make one TFIM radius exceed its margin.
    tf = tmp_path / "state-examples-enclosed/tfim_preparation_0.999.csv"
    rows = tf.read_text().splitlines()
    head = rows[0].split(",")
    cells = rows[1].split(",")
    cells[head.index("r_integrated_hi")] = "10"
    rows[1] = ",".join(cells)
    tf.write_text("\n".join(rows) + "\n")
    failed = {c.check.__name__ for c, why in text_claims.check_claims(tmp_path) if why}
    assert failed - before == {"_not_pulse", "_tfim_below_margins"}
    with pytest.raises(SystemExit):
        text_claims.require_claims(tmp_path)


@pytest.mark.skipif(not _have_all(), reason="results not present")
def test_wall_time_claim_checks_the_order_only(tmp_path):
    """The wall-time range is a macro. Only the order is stated in words."""
    import csv

    for p in (text_claims.NEW_METHODS, text_claims.KLR_CONTINUATION):
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RES / p, tmp_path / p)
    path = tmp_path / text_claims.KLR_CONTINUATION
    with path.open(newline="") as fh:
        rows = list(csv.DictReader(fh))
    for ratio, holds in ((100.0, True), (0.5, False)):
        for r in rows:
            r["t_chord"] = str(ratio * float(r["t_path"]))
            r["t_chord_wc"] = str(ratio * float(r["t_path_wc"]))
        with path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, rows[0].keys())
            w.writeheader()
            w.writerows(rows)
        assert (text_claims._new_methods(tmp_path) is None) is holds


@pytest.mark.skipif(not _have_all(), reason="results not present")
def test_drift_row_must_stay_unresolved(tmp_path):
    """The Introduction counts the four-qubit drift row among the unresolved
    rows. If KLR became certifiably larger on every drift controller, the
    sentence would be wrong while the macros still updated."""
    for p in _needed():
        (tmp_path / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(RES / p, tmp_path / p)
    assert text_claims._klr_rows(tmp_path) is None
    path = tmp_path / text_claims.KLR_KOSUT["4-qubit"]
    rows = path.read_text().splitlines()
    head = rows[0].split(",")
    col, st = head.index("rfswc_over_KMtvwc_hi"), head.index("structure")
    for k in range(1, len(rows)):
        cells = rows[k].split(",")
        if cells[st] == "H0":
            cells[col] = "0.5"
            rows[k] = ",".join(cells)
    path.write_text("\n".join(rows) + "\n")
    why = text_claims._klr_rows(tmp_path)
    assert why is not None and "KLR certifiably larger" in why
