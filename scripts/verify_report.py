#!/usr/bin/env python3
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Write the report of a make verify run and print its summary.

`make verify` (or `verify-QRM`, `verify-xQRM`) runs each step. It stores
step output in <dir>/logs/<step>.log and writes
"<exit status> <start> <end>" (Unix seconds) to
<dir>/logs/<step>.status, then calls this script. The script writes
one Markdown report, <dir>/<scope>.md. A reader can then see what
was checked, on which code and results, and with which outcome:

  - the code commit and its uncommitted changes, the paper-repository
    commits, and a SHA-256 digest of the results/ tree that was checked;
  - the machine, Python and package versions, ENGINE and JOBS;
  - per step: what it checks, PASS or FAIL, duration, the result lines
    of its log, and every line that reports a problem;
  - the parts verify leaves out, and how to repeat the run.

It prints one line per step and the report path. Exit 1 if any step
failed or left no status.

--digest prints the results/ digest alone, for comparing a checkout
with a report.

Usage: python3 scripts/verify_report.py --scope verify --dir build/verify
                                       [--jobs N] [--engine E] STEP...
       python3 scripts/verify_report.py --digest
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

#: What each step checks, and the files it checks against.
STEPS = {
    "verify-QRM-reproduce": (
        "Reruns every QRM driver into build/repro/qrm and compares those "
        "results numerically with the stored results/ trees."
    ),
    "verify-QRM-consistency": (
        "Checks every number of the QRM manuscript against "
        "results/lipschitz-margin-python, with spot recomputations."
    ),
    "verify-xQRM-reproduce": (
        "Reruns every xQRM driver and the interval (Arb) stage into "
        "build/repro/xqrm and compares them with the stored results/ "
        "trees; regenerates the paper tables, figures and macros from "
        "results/ into the scratch tree and compares them with "
        "results/paper-xqrm and the paper repository; checks that every "
        "cited table, figure and macro exists."
    ),
    "verify-xQRM-theorems": (
        "Checks that every certified inequality holds on the stored "
        "ensemble (results/verification-python/verification_0.999.csv)."
    ),
    "verify-xQRM-synth": (
        "Synthesises a fresh controller ensemble in build/synth-check and "
        "runs the same theorem checks on that ensemble."
    ),
    "verify-xQRM-replay": (
        "Replays the CNOT evidence in Arb, recomputes the chord and "
        "NOT-pulse tables and the mpmath witness check, and compares each "
        "artefact byte for byte with the stored reports and tables."
    ),
}

#: Log lines that state a result.
RESULT = re.compile(
    r"^\s*(OK\b|FAILED:|reproduction check:|=== VERDICT|verification: \d+ checks"
    r"|\d+ checks \(\d+ probes\)|Verified \d+ of|\d+ CNOT and \d+ NOT"
    r"|checked \d+ data-dependent claims)"
)
#: Log lines that report a problem.
PROBLEM = re.compile(
    r"MISMATCH|MISSING|\bFAIL\b|FAILED|ERROR|Error \d|Traceback|\bdiffer\b"
    r"|No such file|\*\*\*"
)
#: The line that summarises a step, tried in this order.
VERDICT = re.compile(
    r"^\s*(OK:|FAILED:|=== VERDICT|verification: \d+ checks|\d+ checks \(\d+ probes\))"
)

#: Paper repositories, as check_reproducible and make sync find them.
PAPERS = {
    "paper-QRM": ROOT.parent / "paper-QRM",
    "paper-xQRM": ROOT.parent / "paper-xQRM",
}

PACKAGES = ("numpy", "scipy", "mpmath", "python-flint", "matplotlib", "qrobustness")


def git(repo: Path, *args: str) -> str:
    """Output of git in ``repo``, or '' when it fails."""
    try:
        r = subprocess.run(
            ["git", "-C", str(repo), *args], capture_output=True, text=True, check=True
        )
    except (subprocess.CalledProcessError, OSError):
        return ""
    return r.stdout.strip()


def results_digest() -> tuple[str, int]:
    """SHA-256 over the results/ files git sees (tracked and untracked,
    excluding ignored files): the sorted lines '<file sha256>  <path>'."""
    listing = git(ROOT, "ls-files", "-co", "--exclude-standard", "--", "results")
    lines = []
    for rel in sorted(set(listing.splitlines())):
        path = ROOT / rel
        if path.is_file():
            lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {rel}\n")
    return hashlib.sha256("".join(lines).encode()).hexdigest(), len(lines)


def repo_lines(name: str, repo: Path) -> list[str]:
    """Commit and uncommitted state of one repository."""
    head = git(repo, "rev-parse", "HEAD")
    if not head:
        return [f"- {name}: not found at {repo}"]
    status = [line for line in git(repo, "status", "--porcelain").splitlines() if line]
    out = [f"- {name}: commit {head}" + (" (clean)" if not status else "")]
    # Changed results are numerous and covered by the digest, so count them.
    results = [line for line in status if line[3:].startswith("results/")]
    other = [line for line in status if line not in results]
    if other:
        where = " outside results/" if results else ""
        out.append(f"  - uncommitted{where}: {len(other)} paths:")
        out += [f"    - `{line}`" for line in other[:60]]
        if len(other) > 60:
            out.append(f"    - ... and {len(other) - 60} more")
    if results:
        out.append(
            f"  - uncommitted in results/: {len(results)} paths (see the digest below)"
        )
    return out


def package_versions() -> str:
    found = []
    for name in PACKAGES:
        try:
            found.append(f"{name} {importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            found.append(f"{name} (not installed)")
    return ", ".join(found)


def minutes(seconds: int) -> str:
    return f"{seconds // 60}m{seconds % 60:02d}s"


def read_step(logs: Path, step: str) -> dict:
    """Status, duration, and the result and problem lines of one step."""
    log = logs / f"{step}.log"
    status = logs / f"{step}.status"
    info = {"step": step, "log": log, "rc": None, "seconds": 0}
    if status.exists():
        rc, start, end = status.read_text().split()
        info.update(rc=int(rc), seconds=int(end) - int(start))
    text = log.read_text(errors="replace").splitlines() if log.exists() else []
    seen: set[str] = set()
    results, problems = [], []
    for line in text:
        line = line.rstrip()
        if line in seen:
            continue
        if RESULT.search(line):
            results.append(line.strip())
            seen.add(line)
        elif PROBLEM.search(line):
            problems.append(line.strip())
            seen.add(line)
    verdicts = [line for line in results if VERDICT.search(line)]
    if info["rc"] is None:
        summary = "no status: the step did not finish"
    elif verdicts:
        summary = verdicts[-1]
    elif info["rc"] == 0:
        summary = "all checks passed" if text else "no output"
    else:
        summary = problems[0] if problems else f"exit status {info['rc']}"
    info.update(results=results, problems=problems, summary=summary, lines=len(text))
    return info


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("steps", nargs="*")
    ap.add_argument("--scope", default="verify")
    ap.add_argument("--dir", type=Path, default=ROOT / "build" / "verify")
    ap.add_argument("--jobs", default="")
    ap.add_argument("--engine", default="python")
    ap.add_argument("--digest", action="store_true", help="print the results digest")
    args = ap.parse_args()

    digest, n_files = results_digest()
    if args.digest:
        print(f"{digest}  results/ ({n_files} files)")
        return 0

    logs = args.dir / "logs"
    steps = [read_step(logs, s) for s in args.steps]
    failed = [s for s in steps if s["rc"] != 0]
    verdict = "PASS" if not failed else "FAIL"
    report = args.dir / f"{args.scope}.md"

    def rel(path: Path) -> str:
        try:
            return str(path.relative_to(ROOT))
        except ValueError:
            return str(path)

    when = time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime())
    out = [
        f"# make {args.scope}: {verdict}",
        "",
        f"{len(steps) - len(failed)} of {len(steps)} steps passed. Written {when} "
        f"by `scripts/verify_report.py`.",
        "",
        "make verify reads results/ and recomputes into build/, then "
        "compares. A PASS means the stored results below match what the "
        "code below reproduces. Verify leaves the files it checks unchanged.",
        "",
        "## Code and results checked",
        "",
        *repo_lines("code", ROOT),
        *[line for name, path in PAPERS.items() for line in repo_lines(name, path)],
        f"- results/: SHA-256 digest `{digest}` over {n_files} files "
        "(`python3 scripts/verify_report.py --digest` recomputes it for a checkout)",
        "",
        "## Environment",
        "",
        f"- platform: {platform.platform()}, {platform.machine()}, "
        f"{os.cpu_count()} logical CPUs",
        f"- Python {platform.python_version()}: {package_versions()}",
        f"- ENGINE={args.engine} JOBS={args.jobs or 'default'}",
        "",
        "## Steps",
        "",
        "| Step | Result | Time | Summary |",
        "| :--- | :--- | ---: | :--- |",
    ]
    for s in steps:
        result = "PASS" if s["rc"] == 0 else "FAIL"
        summary = s["summary"].replace("|", "\\|")
        out.append(f"| {s['step']} | {result} | {minutes(s['seconds'])} | {summary} |")
    for s in steps:
        out += [
            "",
            f"### {s['step']}: {'PASS' if s['rc'] == 0 else 'FAIL'}",
            "",
            STEPS.get(s["step"], "(no description)"),
            "",
            f"Exit status {s['rc'] if s['rc'] is not None else 'none'}, "
            f"{minutes(s['seconds'])}; full log `{rel(s['log'])}` "
            f"({s['lines']} line{'' if s['lines'] == 1 else 's'}).",
        ]
        if s["results"]:
            out += ["", "Result lines:", "", "```", *s["results"][:60], "```"]
        if s["problems"]:
            shown = s["problems"][:80]
            out += [
                "",
                f"Problem lines ({len(s['problems'])}):",
                "",
                "```",
                *shown,
                "```",
            ]
            if len(s["problems"]) > len(shown):
                out.append(
                    f"... and {len(s['problems']) - len(shown)} more in the log."
                )
    out += [
        "",
        "## Not covered",
        "",
        "- The MATLAB and Octave implementations: `make test-parity` compares "
        "their results with the Python results.",
        "- The unit tests and lint: `make test`.",
        "",
        "## Repeating this run",
        "",
        "```",
        "git clone https://github.com/qyber-black/code-quantum-robustness-margins"
        " code-robustness-margins",
        "git clone <paper repositories> paper-QRM paper-xQRM   # next to it",
        "cd code-robustness-margins",
        "git checkout " + (git(ROOT, "rev-parse", "HEAD") or "<commit>"),
        "make install",
        "python3 scripts/verify_report.py --digest   # compare with the digest above",
        f"make {args.scope}" + (f" JOBS={args.jobs}" if args.jobs else ""),
        "```",
        "",
    ]
    args.dir.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(out))

    width = max((len(s["step"]) for s in steps), default=0)
    print()
    print(
        f"make {args.scope}: {verdict}, {len(steps) - len(failed)} of {len(steps)} steps passed"
    )
    for s in steps:
        result = "PASS" if s["rc"] == 0 else "FAIL"
        print(
            f"  {result}  {s['step']:{width}s}  {minutes(s['seconds']):>8s}  {s['summary']}"
        )
    print(f"Details: {rel(report)} (logs in {rel(logs)})")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
