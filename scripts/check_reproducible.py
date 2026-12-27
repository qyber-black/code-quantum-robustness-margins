#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Check that a paper's results can be reproduced.

The script reruns drivers into a scratch tree (--scratch, default
build/repro/<paper>) with _invocations flags and SERIAL_BLAS_ENV, then:

1. compares committed CSVs in the paper's results/ trees with
   recomputed copies (numeric to --rtol/--atol, text exactly,
   VOLATILE_COLUMNS skipped; missing recomputed files reported);
2. xqrm: regenerates tables, figures and macros from results/ into
   <scratch>/artefacts, seeded from results/paper-xqrm (that tree also
   holds the interval-stage tables), and checks that every cited
   generated macro, table and figure exists;
3. xqrm: compares the regenerated artefacts with results/paper-xqrm
   and with the copies in the paper repository;
4. xqrm: reruns the interval (Arb) stage of make run-xQRM-certify on
   the recomputed floating tree. CERTIFY_STEPS, each with
   --results <scratch>, in dependency order: CNOT replays, worst-case
   candidates and replay, mpmath witness check, chord and NOT-pulse
   comparisons, enclosed surveys, adversarial witnesses, new methods,
   enclosed tables. Enclosed files and replay reports: exact (text,
   JSON). VOLATILE_COLUMNS timing skipped. Floating cnot_evidence
   JSONs: --rtol/--atol. Needs python-flint (`verified` extra).
   Without it, or without --results, the step is reported missing
   and never run against results/. --skip-certify omits it.

Read-only: writes the scratch tree and leaves results/ and the paper
repositories unchanged. Prints mismatches and missing files; exits 1
if any appear.

Usage: python3 scripts/check_reproducible.py --paper xqrm [--rtol 1e-9]
                                             [--skip-recompute] [--skip-certify]"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

from _invocations import DRIVER_RUNS, SERIAL_BLAS_ENV

ROOT = Path(__file__).resolve().parents[1]

# Default adversarial-sweep workers (capped at 32). --jobs, from
# Makefile JOBS, overrides it. Seeds depend on the job, not order.
DEFAULT_JOBS = str(min(32, os.cpu_count() or 4))


def _with_jobs(table, jobs):
    """DRIVER_RUNS with --jobs added where accepted."""
    out = {k: [list(run) for run in runs] for k, runs in table.items()}
    for script in (
        "run_circuit_comparison.py",
        "run_kosut_validity.py",
        "run_fs_validity.py",
        "run_bracket_audit.py",
        "run_klr_continuation.py",
        "run_adversarial_witnesses.py",
        "run_klr_trajectory_bracket.py",
    ):
        runs = out.setdefault(script, [[]])
        for run in runs:
            run += ["--jobs", str(jobs)]
    return out


# Per-paper manifest: drivers, result trees, trees to compare, artefacts.
PAPERS = {
    "xqrm": {
        "paper_root": ROOT / ".." / "paper-xQRM",
        # Also run the interval stage (CERTIFY_STEPS) and compare it.
        "certify": True,
        "artefact_script": "gen_paper_xqrm_{}.py",
        "artefact_dir": "paper-xqrm",
        # Argument lists per driver (_invocations, with --jobs).
        "driver_runs": _with_jobs(DRIVER_RUNS, DEFAULT_JOBS),
        "trees": [
            "multiparameter-margin-python",
            "time-bandwidth-bound-python",
            "single-qubit-python",
            "cnot-python",
            "scaling-python",
            "lindblad-margin-python",
            "verification-python",
            "state-examples-python",
            "algorithm-tests-python",
            "bracket-audit-python",
            "new-methods-python",
            "circuit-bound-python",
            "scaling-evidence-python",
            # Also compared exactly with ENCLOSED_TREES in the
            # interval stage.
            "adversarial-witnesses-python",
        ],
        "drivers": [
            ("run_multiparameter_case_study.py", "multiparameter-margin-python"),
            ("run_joint_gauge.py", "multiparameter-margin-python"),
            ("run_slice_scan.py", "multiparameter-margin-python"),
            ("run_time_bandwidth_bound_comparison.py", "time-bandwidth-bound-python"),
            ("run_kosut_validity.py", "time-bandwidth-bound-python"),
            ("run_fs_validity.py", "time-bandwidth-bound-python"),
            ("run_budget_sweep.py", "time-bandwidth-bound-python"),
            ("run_berberich_comparison.py", "time-bandwidth-bound-python"),
            ("run_klr_trajectory_bracket.py", "time-bandwidth-bound-python"),
            ("run_single_qubit_example.py", "single-qubit-python"),
            ("run_cnot_case_study.py", "cnot-python"),
            ("run_robust_vs_nominal.py", "cnot-python"),
            ("run_duration_sweep.py", "cnot-python"),
            ("run_scaling_example.py", "scaling-python"),
            ("run_open_system_case_study.py", "lindblad-margin-python"),
            ("run_open_amplitude_damping.py", "lindblad-margin-python"),
            ("run_open_threshold_sweep.py", "lindblad-margin-python"),
            ("run_mixed_example.py", "lindblad-margin-python"),
            ("run_dnorm_certificates.py", "lindblad-margin-python"),
            ("run_theorem_verification.py", "verification-python"),
            ("run_state_examples.py", "state-examples-python"),
            ("run_algorithm_tests.py", "algorithm-tests-python"),
            ("run_bracket_audit.py", "bracket-audit-python"),
            ("run_new_methods_example.py", "new-methods-python"),
            ("run_circuit_comparison.py", "circuit-bound-python"),
            ("run_klr_continuation.py", "new-methods-python"),
            ("run_scaling_evidence.py", "scaling-evidence-python"),
            ("run_adversarial_witnesses.py", "adversarial-witnesses-python"),
        ],
    },
    "qrm": {
        "paper_root": ROOT / ".." / "paper-QRM",
        "artefact_script": None,  # paper 1 carries figures only
        "artefact_dir": None,
        "driver_runs": _with_jobs(DRIVER_RUNS, DEFAULT_JOBS),
        "trees": ["lipschitz-margin-python", "time-bandwidth-bound-python"],
        # Trees are compared whole, so every writer of a listed tree
        # must be listed, including xQRM-only drivers.
        "drivers": [
            ("run_lipschitz_margin_case_study.py", "lipschitz-margin-python"),
            ("run_time_bandwidth_bound_comparison.py", "time-bandwidth-bound-python"),
            ("run_berberich_comparison.py", "time-bandwidth-bound-python"),
            ("run_klr_trajectory_bracket.py", "time-bandwidth-bound-python"),
            ("run_budget_sweep.py", "time-bandwidth-bound-python"),
            ("run_fs_validity.py", "time-bandwidth-bound-python"),
            ("run_kosut_validity.py", "time-bandwidth-bound-python"),
        ],
    },
}


class Report:
    def __init__(self):
        self.checked = 0
        self.failures = []
        self.missing = []

    def fail(self, what, detail):
        self.failures.append((what, detail))

    def miss(self, what):
        self.missing.append(what)

    def ok(self):
        return not self.failures and not self.missing


#: Timing columns of run_bracket_audit.py and "seconds" of enclosure
#: scripts (CSV columns and JSON keys): the only exempt fields.
VOLATILE_COLUMNS = frozenset(
    {
        "t_preproc_med",
        "t_preproc_iqr",
        "t_eval_med",
        "t_eval_iqr",
        "t_dir_med",
        "t_dir_iqr",
        "seconds",
        # Wall times of run_klr_continuation.py.
        "t_path",
        "t_chord",
        "t_klr",
        "t_path_wc",
        "t_chord_wc",
        "t_klr_wc",
        # Wall times of run_scaling_evidence.py (scaling_evidence.csv) and
        # the exponents fitted to them (scaling_fits.csv).
        "t_pauli_med",
        "t_pauli_iqr",
        "t_gram_dense_med",
        "t_gram_dense_iqr",
        "t_hs_dense_med",
        "t_hs_dense_iqr",
        "t_joint_dense_med",
        "t_joint_dense_iqr",
        "t_chord_med",
        "t_chord_iqr",
        "t_chord_wc_med",
        "t_chord_wc_iqr",
        "t_exponent",
    }
)

#: Trees written only by CERTIFY_STEPS; every file compared exactly.
ENCLOSED_TREES = (
    "adversarial-witnesses-python",
    "adversarial-witnesses-enclosed",
    "circuit-bound-enclosed",
    "cnot-enclosed",
    "lindblad-margin-enclosed",
    "multiparameter-margin-enclosed",
    "new-methods-enclosed",
    "scaling-enclosed",
    "single-qubit-enclosed",
    "state-examples-enclosed",
)

#: Replay files under cnot-python: (name, exact). Floating
#: run_robust_vs_nominal.py writes the evidence; a floating search
#: writes worst-case candidates. Both: --rtol/--atol. Arb reports
#: and the mpmath check: exact. A report records the input SHA-256,
#: so it matches only if recomputed evidence is bit-identical.
REPLAY_FILES = (
    ("cnot_evidence_0.999.json", False),
    ("cnot_evidence_wc_0.999.json", False),
    ("verified_cnot_0.999.json", True),
    ("verified_cnot_wc_0.999.json", True),
    ("witness_highprec_0.999.json", True),
)

#: Interval-stage artefacts outside the trees:
#: (scratch path, committed copy relative to ROOT).
CERTIFY_ARTEFACTS = (
    (
        "paper-xqrm/tables/tab_chord_comparison.tex",
        "results/paper-xqrm/tables/tab_chord_comparison.tex",
    ),
    (
        "paper-xqrm/tables/tab_chord_comparison_wc.tex",
        "results/paper-xqrm/tables/tab_chord_comparison_wc.tex",
    ),
    (
        "paper-xqrm/tables/tab_not_reversal.tex",
        "results/paper-xqrm/tables/tab_not_reversal.tex",
    ),
    (
        "paper-xqrm/tables/tab_circuit_bound.tex",
        "results/paper-xqrm/tables/tab_circuit_bound.tex",
    ),
)


def certify_steps(res: Path, jobs: int) -> list[tuple[str, list[str], bool]]:
    """Interval stage of make run-xQRM-certify, on tree ``res``.

    (script, arguments, needs python-flint), Makefile order. Each
    step reads earlier outputs. Keep aligned with run-xQRM-certify.
    """
    cn = res / "cnot-python"
    evidence = cn / "cnot_evidence_0.999.json"
    tables = res / "paper-xqrm" / "tables"
    w = ["--workers", str(jobs)]
    r = ["--results", str(res)]
    return [
        (
            "verify_xqrm_replay.py",
            [str(evidence), str(cn / "verified_cnot_0.999.json")],
            True,
        ),
        ("search_cnot_wc_witnesses.py", r + w, False),
        (
            "verify_xqrm_replay.py",
            [
                str(evidence),
                str(cn / "verified_cnot_wc_0.999.json"),
                "--worst-case",
                str(cn / "cnot_evidence_wc_0.999.json"),
            ],
            True,
        ),
        ("check_witnesses_highprec.py", r, False),
        (
            "gen_chord_comparison.py",
            [
                str(tables / "tab_chord_comparison.tex"),
                "--worst-case",
                str(tables / "tab_chord_comparison_wc.tex"),
            ],
            True,
        ),
        (
            "gen_not_pulse_comparison.py",
            [str(tables / "tab_not_reversal.tex")],
            True,
        ),
        ("certify_surveys.py", ["dump-duration"] + r, False),
        (
            "certify_surveys.py",
            ["singlequbit", "states", "cnot", "duration", "threeq", "open"]
            + ["scaling"]
            + w
            + r,
            True,
        ),
        ("certify_witnesses.py", ["search"] + w + r, False),
        ("certify_witnesses.py", ["enclose"] + w + r, True),
        ("certify_witnesses.py", ["enclose-trajectories"] + w + r, True),
        ("certify_new_methods.py", w + r, True),
        ("xqrm_certify_tables.py", ["kosut"] + w + r, True),
        # The upper ends of M^K_tv, from the kosut files just written.
        ("certify_klr_upper.py", w + r, True),
        ("xqrm_certify_tables.py", ["tfim"] + w + r, True),
        ("xqrm_certify_tables.py", ["tables"] + w + r, True),
        ("xqrm_certify_tables.py", ["tables", "sweep"] + w + r, True),
        ("xqrm_certify_tables.py", ["open", "cnot"] + w + r, True),
        ("xqrm_certify_tables.py", ["open", "threeq"] + w + r, True),
        ("certify_circuit_bound.py", w + r, True),
        (
            "gen_circuit_bound_table.py",
            [str(tables / "tab_circuit_bound.tex")] + r,
            False,
        ),
    ]


def compare_csv(a: Path, b: Path, rtol: float, atol: float, rep: Report):
    """Numeric comparison of two CSVs with identical headers.

    Omits ``VOLATILE_COLUMNS``; the rest must agree to the tolerance.
    """
    ra = list(csv.reader(a.open()))
    rb = list(csv.reader(b.open()))
    skip = {j for j, name in enumerate(ra[0] if ra else []) if name in VOLATILE_COLUMNS}
    if len(ra) != len(rb):
        rep.fail(a.name, f"row count {len(ra)} vs {len(rb)}")
        return
    for i, (rowa, rowb) in enumerate(zip(ra, rb, strict=True)):
        if len(rowa) != len(rowb):
            rep.fail(a.name, f"row {i}: column count differs")
            return
        for j, (x, y) in enumerate(zip(rowa, rowb, strict=True)):
            if j in skip or x == y:
                continue
            try:
                fx, fy = float(x), float(y)
            except ValueError:
                rep.fail(a.name, f"row {i} col {j}: {x!r} vs {y!r}")
                return
            if math.isnan(fx) or math.isnan(fy):
                if math.isnan(fx) != math.isnan(fy):
                    rep.fail(a.name, f"row {i} col {j}: {fx!r} vs {fy!r}")
                    return
                continue
            if abs(fx - fy) > atol + rtol * max(abs(fx), abs(fy)):
                rep.fail(
                    a.name,
                    f"row {i} col {j}: {fx!r} vs {fy!r} "
                    f"(rel {abs(fx - fy) / max(abs(fx), abs(fy), 1e-300):.2e})",
                )
                return


def compare_trees(new: Path, old: Path, rtol: float, atol: float, rep: Report):
    """Compare every CSV under ``old`` with the same path under ``new``."""
    for f in sorted(old.rglob("*")):
        if not f.is_file() or f.suffix not in (".csv",):
            continue
        rel = f.relative_to(old)
        g = new / rel
        if not g.exists():
            rep.miss(f"recomputed {rel} (driver did not produce it)")
            continue
        rep.checked += 1
        compare_csv(g, f, rtol, atol, rep)


def compare_csv_exact(a: Path, b: Path, rep: Report):
    """Cell-by-cell text comparison; VOLATILE_COLUMNS skipped."""
    ra = list(csv.reader(a.open()))
    rb = list(csv.reader(b.open()))
    if (ra[:1] or [[]]) != (rb[:1] or [[]]):
        rep.fail(b.name, "header differs")
        return
    skip = {j for j, name in enumerate(ra[0] if ra else []) if name in VOLATILE_COLUMNS}
    if len(ra) != len(rb):
        rep.fail(b.name, f"row count {len(ra)} vs {len(rb)}")
        return
    for i, (rowa, rowb) in enumerate(zip(ra, rb, strict=True)):
        if len(rowa) != len(rowb):
            rep.fail(b.name, f"row {i}: column count differs")
            return
        for j, (x, y) in enumerate(zip(rowa, rowb, strict=True)):
            if j not in skip and x != y:
                rep.fail(b.name, f"row {i} col {j}: {x!r} vs {y!r}")
                return


def _json_diff(x, y, path, exact, rtol, atol):
    """First difference between two parsed JSON values, or None.

    Skips VOLATILE_COLUMNS. Numbers exact, or to rtol/atol if
    ``exact`` is false. Everything else exact.
    """
    if isinstance(x, dict) and isinstance(y, dict):
        kx = set(x) - VOLATILE_COLUMNS
        ky = set(y) - VOLATILE_COLUMNS
        if kx != ky:
            return f"{path}: keys {sorted(kx ^ ky)} differ"
        for k in sorted(kx):
            d = _json_diff(x[k], y[k], f"{path}.{k}", exact, rtol, atol)
            if d:
                return d
        return None
    if isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            return f"{path}: length {len(x)} vs {len(y)}"
        for i, (u, v) in enumerate(zip(x, y, strict=True)):
            d = _json_diff(u, v, f"{path}[{i}]", exact, rtol, atol)
            if d:
                return d
        return None
    num = (int, float)
    # json.loads reads NaN as float("nan"), which never equals itself.
    if (
        isinstance(x, float)
        and isinstance(y, float)
        and math.isnan(x)
        and math.isnan(y)
    ):
        return None
    if (
        not exact
        and isinstance(x, num)
        and isinstance(y, num)
        and not isinstance(x, bool)
        and not isinstance(y, bool)
    ):
        if abs(x - y) <= atol + rtol * max(abs(x), abs(y)):
            return None
        return f"{path}: {x!r} vs {y!r}"
    if type(x) is not type(y) or x != y:
        return f"{path}: {x!r} vs {y!r}"
    return None


def compare_json(a: Path, b: Path, rep: Report, exact=True, rtol=0.0, atol=0.0):
    """Compare recomputed JSON ``a`` with committed ``b``."""
    d = _json_diff(
        json.loads(a.read_text()), json.loads(b.read_text()), "$", exact, rtol, atol
    )
    if d:
        rep.fail(b.name, d)


def compare_enclosed(new: Path, old: Path, rep: Report):
    """Compare committed enclosed-tree files with recomputed copies.

    CSV and JSON exact (timing skipped); anything else byte for byte."""
    for f in sorted(old.rglob("*")):
        if not f.is_file():
            continue
        rel = f.relative_to(old)
        g = new / rel
        if not g.exists():
            rep.miss(f"recomputed {old.name}/{rel} (interval stage did not produce it)")
            continue
        rep.checked += 1
        if f.suffix == ".csv":
            compare_csv_exact(g, f, rep)
        elif f.suffix == ".json":
            compare_json(g, f, rep)
        elif f.read_bytes() != g.read_bytes():
            rep.fail(f"{old.name}/{rel}", "bytes differ")


def has_flint(python: str) -> bool:
    """Whether ``python`` imports python-flint (`verified` extra)."""
    if python == sys.executable:
        return importlib.util.find_spec("flint") is not None
    r = subprocess.run([python, "-c", "import flint"], capture_output=True)
    return r.returncode == 0


def run_certify(scratch: Path, jobs: int, rep: Report) -> None:
    """Run CERTIFY_STEPS on the scratch tree."""
    flint = has_flint(sys.executable)
    (scratch / "paper-xqrm" / "tables").mkdir(parents=True, exist_ok=True)
    checked_results = {}
    for script, args, needs_flint in certify_steps(scratch, jobs):
        path = ROOT / "scripts" / script
        if needs_flint and not flint:
            rep.miss(
                f"{script} {' '.join(a for a in args if not a.startswith('/'))}: "
                "needs python-flint (install the `verified` extra)"
            )
            continue
        if "--results" in args:
            if script not in checked_results:
                checked_results[script] = supports(path, "--results")
            if not checked_results[script]:
                rep.miss(
                    f"{script} has no --results; cannot recompute without "
                    "overwriting results/"
                )
                continue
        if run([sys.executable, str(path)] + args) != 0:
            rep.fail(script, f"exited non-zero ({' '.join(args)})")


def compare_certify(scratch: Path, rtol: float, atol: float, rep: Report) -> None:
    """Compare interval-stage outputs with the committed ones."""
    for tree in ENCLOSED_TREES:
        old = ROOT / "results" / tree
        if old.exists():
            compare_enclosed(scratch / tree, old, rep)
    for name, exact in REPLAY_FILES:
        old = ROOT / "results" / "cnot-python" / name
        new = scratch / "cnot-python" / name
        if not old.exists():
            continue
        if not new.exists():
            rep.miss(f"recomputed cnot-python/{name}")
            continue
        rep.checked += 1
        compare_json(new, old, rep, exact=exact, rtol=rtol, atol=atol)
    for new, old in CERTIFY_ARTEFACTS:
        compare_text(scratch / new, ROOT / old, rep, "interval artefact differs")


def compare_text(a: Path, b: Path, rep: Report, what: str):
    if not a.exists():
        rep.miss(f"{what}: {a}")
        return
    if not b.exists():
        rep.miss(f"{what}: {b}")
        return
    rep.checked += 1
    if a.read_text() != b.read_text():
        rep.fail(what, f"{a.name} differs from {b.name}")


def check_paper_contract(paper: Path, art: Path, rep: Report):
    """Check paper and supplement references to generated artefacts.

    The archive may include analyses the final text omits. Macros in
    included tables count as paper references.
    """
    sources = [paper / "main.tex", paper / "supplement.tex"]
    source = "\n".join(path.read_text() for path in sources if path.exists())
    input_pattern = r"\\input\{tables/([^}]+)\}"
    tables_used = set(re.findall(input_pattern, source))
    for name in sorted(tables_used):
        generated = art / "tables" / f"{name}.tex"
        if generated.exists():
            source += "\n" + generated.read_text()
        else:
            rep.fail("missing generated table", name)

    macros = (art / "macros.tex").read_text()
    defined = set(re.findall(r"\\xqdef\{(xq\w+)\}", macros))
    used = set(re.findall(r"\\(xq\w+)", source)) - {"xqdef"}
    for name in sorted(used - defined):
        rep.fail("undefined generated macro", name)

    graphic_pattern = r"\\includegraphics(?:\[[^\]]*\])?\{figures/([^}]+)\}"
    for name in sorted(set(re.findall(graphic_pattern, source))):
        if not (art / "figures" / f"{name}.pdf").exists():
            rep.fail("missing generated figure", name)


def run(cmd, cwd=None):
    """Run ``cmd`` with SERIAL_BLAS_ENV, as the Makefile; return code."""
    env = {**os.environ, **SERIAL_BLAS_ENV}
    print("  $", " ".join(str(c) for c in cmd), flush=True)
    r = subprocess.run(cmd, cwd=cwd, env=env)
    return r.returncode


def supports(script: Path, flag: str) -> bool:
    """Whether a driver accepts an option."""
    try:
        out = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True,
            text=True,
            timeout=120,
        )
    except (subprocess.SubprocessError, OSError):
        return False
    return flag in (out.stdout + out.stderr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--paper", choices=sorted(PAPERS), required=True)
    ap.add_argument("--rtol", type=float, default=1e-9)
    ap.add_argument("--atol", type=float, default=1e-12)
    ap.add_argument("--scratch", type=Path, default=ROOT / "build" / "repro")
    ap.add_argument(
        "--skip-recompute",
        action="store_true",
        help="compare an existing scratch tree (debugging)",
    )
    ap.add_argument(
        "--first", type=int, default=None, help="limit ensembles, for a fast smoke run"
    )
    ap.add_argument(
        "--skip-certify",
        action="store_true",
        help="leave out the interval (Arb) stage and its comparisons",
    )
    ap.add_argument(
        "--jobs",
        type=int,
        default=int(DEFAULT_JOBS),
        help="workers for the adversarial sweeps (default: %(default)s). "
        "Wall clock only: the seeds depend on the job, not on the order, "
        "so any setting gives byte-identical CSVs.",
    )
    args = ap.parse_args()

    spec = dict(PAPERS[args.paper], driver_runs=_with_jobs(DRIVER_RUNS, args.jobs))
    scratch = args.scratch / args.paper
    rep = Report()
    env_py = sys.executable

    if not args.skip_recompute:
        if scratch.exists():
            shutil.rmtree(scratch)
        scratch.mkdir(parents=True)
        for script, tree in spec["drivers"]:
            path = ROOT / "scripts" / script
            # Without --out a driver would overwrite results/, so it
            # is reported missing.
            if not supports(path, "--out"):
                rep.miss(
                    f"{script} has no --out; cannot recompute without "
                    f"overwriting results/ (add --out to that driver)"
                )
                continue
            out = scratch / tree
            out.mkdir(parents=True, exist_ok=True)
            for extra in spec.get("driver_runs", {}).get(script, [[]]):
                cmd = [env_py, str(path), "--out", str(out)] + list(extra)
                if args.first is not None and supports(path, "--first"):
                    cmd += ["--first", str(args.first)]
                if run(cmd) != 0:
                    rep.fail(script, f"driver exited non-zero ({' '.join(extra)})")

    # 1. recomputed results set against the committed ones
    for tree in spec["trees"]:
        compare_trees(
            scratch / tree, ROOT / "results" / tree, args.rtol, args.atol, rep
        )

    # 4. the interval stage on the recomputed tree (xqrm), then its outputs
    # against the committed ones
    # --first leaves floating trees partial. The interval stage
    # encloses every reported controller, so it is left out.
    certify = (
        spec.get("certify", False) and not args.skip_certify and args.first is None
    )
    if certify and not args.skip_recompute:
        run_certify(scratch, args.jobs, rep)
    if certify:
        compare_certify(scratch, args.rtol, args.atol, rep)

    # 2 and 3. artefacts, for papers that include generated ones
    if spec["artefact_script"]:
        committed = ROOT / "results" / spec["artefact_dir"]
        # Regenerated from results/ into the scratch tree, leaving
        # results/ unchanged. The seed copy supplies the interval-stage
        # tables, which none of the generators below writes.
        art = scratch / "artefacts" / spec["artefact_dir"]
        if art.exists():
            shutil.rmtree(art)
        if committed.exists():
            shutil.copytree(committed, art)
        art.mkdir(parents=True, exist_ok=True)
        # Figures are regenerated: byte-reproducible when pinned, so
        # a stale committed copy is caught here.
        for kind in ("tables", "macros", "figures"):
            script = ROOT / "scripts" / spec["artefact_script"].format(kind)
            if not script.exists():
                continue
            if run([env_py, str(script), "--out", str(art)]) != 0:
                rep.fail(script.name, "artefact generator exited non-zero")
        # Regenerate both tables so a stale copy in the seed cannot pass.
        exporter = ROOT / "scripts" / "export_xqrm_replay.py"
        if spec["artefact_dir"] == "paper-xqrm":
            for suffix, label in (
                ("", "tab:reversal-verified"),
                ("_wc", "tab:reversal-verified-wc"),
            ):
                report = (
                    ROOT
                    / "results"
                    / "cnot-python"
                    / f"verified_cnot{suffix}_0.999.json"
                )
                table = art / "tables" / f"tab_verified_reversals{suffix}.tex"
                if (
                    run(
                        [
                            env_py,
                            str(exporter),
                            str(report),
                            "--tex",
                            str(table),
                            "--label",
                            label,
                        ]
                    )
                    != 0
                ):
                    rep.fail(exporter.name, f"table export failed for {report.name}")
        paper = spec["paper_root"]
        check_paper_contract(paper, art, rep)
        # Regenerated against stored: a stale results/<artefact_dir>
        # means make sync was left unrun after the results changed.
        for f in sorted(p for p in art.rglob("*") if p.is_file()):
            rel = f.relative_to(art)
            g = committed / rel
            if not g.exists():
                rep.miss(f"results/{spec['artefact_dir']}/{rel} not stored")
                continue
            rep.checked += 1
            if f.read_bytes() != g.read_bytes():
                rep.fail(f"results/{spec['artefact_dir']} out of date", str(rel))
        if (art / "tables").exists() and (paper / "tables").exists():
            for t in sorted((art / "tables").glob("*.tex")):
                compare_text(
                    t, paper / "tables" / t.name, rep, "paper table out of date"
                )
        # Figures are byte-reproducible (no CreationDate); exact compare.
        if (art / "figures").exists() and (paper / "figures").exists():
            for f in sorted((art / "figures").glob("*.pdf")):
                g = paper / "figures" / f.name
                if not g.exists():
                    rep.miss(f"paper figure missing: {f.name}")
                    continue
                rep.checked += 1
                if f.read_bytes() != g.read_bytes():
                    rep.fail("paper figure out of date", f.name)
        if (art / "macros.tex").exists():
            compare_text(
                art / "macros.tex",
                paper / "macros.tex",
                rep,
                "paper macros out of date",
            )

    print()
    print(f"reproduction check: paper={args.paper}  comparisons={rep.checked}")
    for w in rep.missing:
        print(f"  MISSING  {w}")
    for w, d in rep.failures:
        print(f"  MISMATCH {w}: {d}")
    if rep.ok():
        print("OK: recomputed results and paper artefacts agree")
        return
    print(f"FAILED: {len(rep.failures)} mismatches, {len(rep.missing)} missing")
    sys.exit(1)


if __name__ == "__main__":
    main()
