# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""A reproduction reruns every driver that writes into the trees it compares.

`compare_trees` walks every CSV in a committed tree and demands that the
recomputation produced it, so a tree is reproduced whole. Result trees are
named after the method, not the paper, so one tree can hold outputs that both
papers publish. A driver missing from a paper list makes that reproduction
fail on a file nothing it ran could have written. The failure is invisible
until the full reproduction runs, which takes hours, so agreement is
asserted here."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))

from _paper import DRIVERS  # noqa: E402
from check_reproducible import PAPERS  # noqa: E402


def _tree_csvs(tree: str):
    """Committed CSV names in one result tree."""
    return {f.name for f in (ROOT / "results" / tree).glob("*.csv")}


def test_papers_are_declared():
    """Guard against the specification table being read as an empty table."""
    assert set(PAPERS) == {"qrm", "xqrm"}


def test_every_tree_csv_has_a_driver_the_paper_reruns():
    """Every file a reproduction will demand is one it is able to produce."""
    gaps = {}
    for paper, spec in PAPERS.items():
        listed = {script for script, _tree in spec["drivers"]}
        for tree in spec["trees"]:
            for name in sorted(_tree_csvs(tree)):
                driver = DRIVERS.get(name)
                if driver is None or driver not in listed:
                    gaps.setdefault(paper, []).append((name, driver or "unmapped"))
    assert not gaps, (
        "a reproduction would demand files no driver it reruns produces: "
        f"{gaps}. Add the driver to that paper's list in check_reproducible, "
        "or record the file in _paper.DRIVERS."
    )


def test_multi_invocation_drivers_run_every_invocation():
    """A driver with several recorded invocations must receive them all.

    Without `driver_runs` the recomputation runs a driver once with no
    flags. A driver whose outputs differ by flag then silently produces
    one of them.
    """
    for paper, spec in PAPERS.items():
        assert "driver_runs" in spec, (
            f"{paper} has no driver_runs, so a multi-invocation driver would "
            "run once and its other outputs would be reported missing"
        )


def test_interval_stage_writes_only_under_the_scratch_tree(tmp_path):
    """Every interval step names its outputs under the scratch tree.

    A step whose script has no --results and no explicit scratch path would
    write into results/, the reference it is compared against."""
    from check_reproducible import certify_steps

    for script, args, _flint in certify_steps(tmp_path, 4):
        assert (ROOT / "scripts" / script).exists(), script
        assert "--results" in args or any(str(tmp_path) in a for a in args), (
            f"{script} {args}: no output under the scratch tree"
        )
        assert not any(str(ROOT / "results") in a for a in args), (script, args)
        if "--results" in args:
            assert args[args.index("--results") + 1] == str(tmp_path)


def test_interval_scripts_accept_results():
    """The scripts this repository's reproduction points at a scratch tree
    declare --results (xqrm_certify_tables.py is checked at run time)."""
    for script in (
        "certify_surveys.py",
        "certify_witnesses.py",
        "certify_new_methods.py",
        "certify_circuit_bound.py",
        "search_cnot_wc_witnesses.py",
        "check_witnesses_highprec.py",
    ):
        assert '"--results"' in (ROOT / "scripts" / script).read_text(), script


def test_json_comparison_is_exact_except_timings():
    """Exact mode rejects a last-bit change; tolerant mode accepts it; the
    seconds field is never compared."""
    from check_reproducible import _json_diff

    a = {"x": [1.0, "s"], "seconds": 3.0}
    b = {"x": [1.0 + 2e-16, "s"], "seconds": 9.0}
    assert _json_diff(a, a | {"seconds": 1.0}, "$", True, 0, 0) is None
    assert _json_diff(a, b, "$", True, 0, 0) is not None
    assert _json_diff(a, b, "$", False, 1e-9, 1e-12) is None
    assert _json_diff(a, {"x": [1.0, "t"]}, "$", False, 1e-9, 1e-12) is not None
    nan = float("nan")
    assert _json_diff([nan], [nan], "$", True, 0, 0) is None
    assert _json_diff([nan], [1.0], "$", True, 0, 0) is not None


def test_robust_run_writes_the_replay_evidence():
    """The CSV and the Arb replay input come from one production run."""
    from _invocations import DRIVER_RUNS

    assert "--evidence" in DRIVER_RUNS["run_robust_vs_nominal.py"][0]
    assert DRIVER_RUNS["run_robust_vs_nominal.py"][0][-1] == "--evidence", (
        "a bare --evidence must come last, or it would take the next flag as a path"
    )
