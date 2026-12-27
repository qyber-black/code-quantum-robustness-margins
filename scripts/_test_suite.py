#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run every test stage for one engine and print one tally.

The Make targets are test-lint, test-unit, test-synth, test-parity, each
with ENGINE set regardless of earlier stages. Streamed output, then
status, time and counts. The process exits nonzero if any stage failed."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: Stages in order. A stage with nothing to do says so and exits.
STAGES = ("test-lint", "test-unit", "test-synth", "test-parity")

#: pytest summary line, e.g. "2 failed, 241 passed, 1 skipped in 12.3s".
PYTEST_COUNT = re.compile(r"(\d+) (passed|failed|skipped|error|xfailed|xpassed)")

#: Only a line ending in pytest's run time is a pytest tally. A
#: comparison's "summary: 17 files, 3 failed (0 missing)" counts files,
#: and its failures are already counted through overall=FAIL.
PYTEST_LINE = re.compile(r"^.* in [0-9.]+s\b.*$", re.M)

#: The MATLAB/Octave suite tally from run_all_tests.
MATLAB_COUNT = re.compile(r"(\d+) passed, (\d+) failed of (\d+) tests")

#: One cross-engine table comparison.
COMPARISON = re.compile(r"^overall=(PASS|FAIL)$", re.M)


def counts_from(text: str) -> dict:
    """Test counts a stage reported, from any runner.

    outcome -> count. Empty if no counts, which differs from zero.
    """
    out: dict[str, int] = {}
    # MATLAB tally also matches pytest; strip it before that scan.
    for m in MATLAB_COUNT.finditer(text):
        out["passed"] = out.get("passed", 0) + int(m.group(1))
        out["failed"] = out.get("failed", 0) + int(m.group(2))
    text = MATLAB_COUNT.sub("", text)
    for line in PYTEST_LINE.findall(text):
        for n, kind in PYTEST_COUNT.findall(line):
            out[kind] = out.get(kind, 0) + int(n)
    comparisons = COMPARISON.findall(text)
    if comparisons:
        out["passed"] = out.get("passed", 0) + comparisons.count("PASS")
        out["failed"] = out.get("failed", 0) + comparisons.count("FAIL")
    return out


def run_stage(name: str, engine: str) -> tuple[int, dict, float]:
    """Run one stage, streaming output; return code, counts, seconds."""
    print(f"\n########## make {name} ENGINE={engine}", flush=True)
    started = time.perf_counter()
    chunks = []
    proc = subprocess.Popen(
        ["make", name, f"ENGINE={engine}"],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        chunks.append(line)
        sys.stdout.write(line)
        sys.stdout.flush()
    code = proc.wait()
    return code, counts_from("".join(chunks)), time.perf_counter() - started


def format_counts(counts: dict) -> str:
    """One-line stage counts, in a fixed order."""
    if not counts:
        return "-"
    order = ("passed", "failed", "error", "skipped", "xfailed", "xpassed")
    return ", ".join(f"{counts[k]} {k}" for k in order if counts.get(k))


def main() -> int:
    """Run the stages and print the tally."""
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--engine", default="python", choices=("python", "matlab", "octave")
    )
    ap.add_argument(
        "--stage",
        action="append",
        choices=STAGES,
        help="run only this stage (repeatable); default is all of them",
    )
    args = ap.parse_args()
    stages = tuple(args.stage) if args.stage else STAGES

    results = []
    for name in stages:
        code, counts, secs = run_stage(name, args.engine)
        results.append((name, code, counts, secs))

    total: dict[str, int] = {}
    for _, _, counts, _ in results:
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v

    width = max(len(n) for n in stages)
    print(f"\n{'=' * (width + 46)}")
    print(f"Test summary  ENGINE={args.engine}")
    print(f"{'=' * (width + 46)}")
    for name, code, counts, secs in results:
        status = "ok" if code == 0 else f"FAILED ({code})"
        print(f"  {name:<{width}}  {status:<14} {secs:7.1f}s  {format_counts(counts)}")
    print(f"{'-' * (width + 46)}")
    failed_stages = [n for n, c, _, _ in results if c != 0]
    print(
        f"  {'TOTAL':<{width}}  {'':<14} {sum(r[3] for r in results):7.1f}s  "
        f"{format_counts(total) if total else '-'}"
    )
    if failed_stages:
        print(
            f"\n{len(failed_stages)} of {len(results)} stages FAILED: "
            f"{', '.join(failed_stages)}"
        )
        return 1
    print(f"\nall {len(results)} stages ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
