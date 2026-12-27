# Tests and verification

> SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>\
> SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>\
> SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>\
> SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>\
> SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>\
>
> SPDX-License-Identifier: AGPL-3.0-or-later

## `make test`

This target runs every stage for every engine. `ENGINE=...` restricts the run to one
engine. Each stage runs even if an earlier stage failed. Each engine ends
with a tally.

| stage | what it runs |
| :--- | :--- |
| `test-lint` | `lint`: ruff on `python/` and `scripts/`, miss_hit on `matlab/` |
| `test-unit` | `python/tests` (pytest) or `matlab/tests/run_all_tests` (MATLAB, Octave) |
| `test-synth` | synthesis smoke on a few unseen controllers, written to `build/` |
| `test-parity` | for MATLAB and Octave: the engine's committed result tables against Python's, then `parity-drivers` (reduced peer runs against the committed Python tables); a no-op for Python |

The MATLAB/Octave state and open-state tests read the parity fixture
`matlab/tests/fixtures/states_parity.json`, written by
`scripts/gen_states_parity.py`; `python/tests/test_states_parity.py` checks
that the committed fixture is current.

`test-parity` also runs `scripts/compare_open_state_tables.py`, which
compares every table the open-system and state-example peers write
(`results/lindblad-margin-<engine>/`, `results/state-examples-<engine>/`)
with Python, file by file, on the full problems. Text columns must agree
exactly; numbers within 1e-10 absolute plus 1e-8 relative, except brackets
refined to the margin tolerance (1e-6 relative), evaluation counts (3), the
finite-difference preparation speed (1e-9 plus 1e-8 relative) and the
solver-free diamond-norm bound, whose subgradient descent follows a
different eigenbasis in each engine (1e-7 relative). The SDP columns of
`closed_limit.csv` are skipped, and the solver-free and closed-form runs of
`run_dnorm_certificates.py` and `run_mixed_example.py` stand in for the
committed SDP ones; the script states why for each column.

`test-parity` also runs `scripts/compare_time_bandwidth_tables.py` on the
time-bandwidth driver peers. A peer tree may hold the first N controllers;
those rows are compared with the first rows of the Python table. Text
columns and statuses must agree exactly. Numbers must agree within 1e-10
absolute plus 1e-8 relative, with the exceptions named in the script.
Columns that pass through arccos F0 pass when the difference is explained
by the engines' own F0 values. The CNOT dephasing constant
uses the verified SDP diamond norm in Python and the closed form 4 in the
peers (`r0_gamma` 1e-7, `M_gamma` and `gamma_star` 1e-6 relative), and the
single-qubit `r_fs` and `m_adv` inherit F0 = 1 up to rounding (1e-6
relative). The adversarial minima of the validity attacks and the budget
sweep (`timevarying.adversarial_fidelity`, NumPy's seeded starts, SciPy's
L-BFGS-B and its peer `qrobustness.lbfgsb`) agree to 1e-7 absolute (both stop
on a relative decrease of 2.2e-9, not at the minimum; observed up to 2e-8), and
`violated` exactly. The circuit-bound tables condition every margin and
radius in the same way on the arccos of the fidelity its budget uses
(`F0`, or `F0_wc` for the worst-case columns): the static and trajectory
margins of Eq. (11), the interval-wise M^B and the comparator radii all
scale with their budget. The largest difference is 0.62 of what this
allows (the budget itself, 9.8e-8 relative on the CNOT ensemble in MATLAB,
3.9e-8 in Octave; the worst-case columns agree to 1e-14). `MB_static_n`
may differ by 6 evaluations (one per ray of the three static searches,
whose steps and stopping widths follow the budget); it was equal in every
row in both engines. The Berberich comparison reads the stored nominal
error and agrees to rounding (the searched shift to 1.1e-11 relative). Wall times (`t_*`) are skipped. The committed peer
trees hold the full CNOT, duration-sweep, single-qubit and budget-sweep
tables, the four-qubit table for all 10 controllers (Octave, 40 minutes)
and the first 2 (MATLAB, 40 minutes each under load), and the KLR
continuation and both validity attacks for the first controller (about an
hour each in Octave; `make run-xQRM-cnot` and `run-xQRM-kosut` run the full
problems; MATLAB and Octave run them in JOBS processes). They also hold the full
Berberich comparison (under a minute) and the full circuit-bound tables of all three
ensembles, each run as 5 processes on a loaded machine: about 18 minutes
in MATLAB and 40 in Octave (a four-qubit controller takes about 6
minutes in MATLAB and 9.5 in Octave, 10 in Python).

A part that fails runs again, up to `PEER_TRIES` times (default 3), and
the merge runs only once every part has finished. MATLAB calls go
through `scripts/matlab_batch.sh`, which judges a run by a marker the
statements write at the end, not by MATLAB's exit status: MATLAB R2026a
can abort or hang in its own services before or after the statements.
Each MATLAB part logs to `build/peer-parts-matlab/<driver>/part<k>.try<t>.log`.

The KLR trajectory bracket (`run_klr_trajectory_bracket`, written to
`time-bandwidth-bound-<engine>/klr_tv_bracket_<ens>_0.999.csv`) is compared
by the same script. Its upper end maximises a lower bound over sign
patterns, so it is defined to be reproducible rather than optimal: the
pieces per interval follow from the data (`kosut.trajectory_piece_count`:
16 doubled until the largest Bohr phase per piece is at most 0.125 rad, not
a convergence test on the value, which flipped between engines at 32 and
64 pieces), the start vectors are deterministic (eigenvectors and a
golden-ratio sequence, no random numbers), and the ascent stops at a fixed
sign pattern. Its choices are made tie-proof with one relative tolerance
`TRAJ_TIE = 1e-9`: an extreme eigenvalue's eigenspace includes every
eigenvalue within it, and its vector is the projection of a fixed reference
vector (`_extreme_vectors`; the eigensolvers return different bases of a
degenerate space, which sent the engines to different local maxima on the
three-qubit H1 structure, whose top eigenvalue has multiplicity 4); a piece
average within it of the shift takes the sign +1; deviation norms within it
count as equal. The lower end and the upper end at its shift go through
arccos F0 (as above); the upper end over all shifts passes within 2e-6
relative (the bisection halves a cell whose bound exceeds 1 + 1e-6 times
the best point value), `klr_gap` within 2e-6, the maximising shift within
1e-3 absolute, and the lower bounds on the measures within 1e-8 relative.
On the first two controllers of each ensemble (`build/parity-klr-<engine>`,
MATLAB and Octave) the lower bounds on the measures agreed to 3e-14
relative, the upper ends over all shifts to 2e-8 (the few-ulp difference
of F0 through arccos), `klr_gap` to 5e-5 of itself (below 2e-6 absolute),
and the lower end to 0.45 of its arccos allowance; the full peer tables
are written by `make run-xQRM-kosut ENGINE=matlab|octave`. The certified upper ends are enclosed by
`scripts/certify_klr_upper.py` (below), which reuses the floating vectors,
signs and bisection cells and encloses every bound in ball arithmetic.

It ends with `make parity-drivers`: reduced runs of the peers of
`run_multiparameter_case_study`, `run_joint_gauge`, `run_slice_scan`,
`run_algorithm_tests`, `run_bracket_audit`, `run_theorem_verification`,
`run_fs_validity`, `run_new_methods_example` and `run_robust_vs_nominal`,
written under `build/parity-drivers-<engine>/` and compared with the
committed Python tables by `scripts/compare_driver_tables.py` (about half an
hour in Octave), then `run_berberich_comparison` in full (a minute) and
`run_circuit_comparison` on the first two controllers of the three-qubit
and CNOT ensembles (a four-qubit controller takes 6 to 10 minutes), and
`run_klr_trajectory_bracket` on the first two controllers of every ensemble,
compared by `scripts/compare_time_bandwidth_tables.py --files`. The slow drivers run on their first controllers (two
synthesised controllers per family for `run_robust_vs_nominal`); every row
depends only on its own controller, seed and settings, so a reduced run is
row for row a prefix of the full one and is compared with those Python rows.
The joint gauge, slice scan and ray checks run in full; the crosstalk table
and the r_FS attacks (structure H0) run on the first controllers. The random
draws come from `qrobustness.nprandom`, NumPy's `default_rng` stream bit for
bit, and the searches from `qrobustness.lbfgsb`, a port of SciPy's L-BFGS-B
that follows the same iterates to rounding, so the peers reach the same
adversarial minima and synthesise the same converged (nominal) controllers.
Robust GRAPE stops at its iteration limit on a path that rounding steers
(Python alone moves by O(1) when its start moves by 1e-15), so the parity
run of `run_robust_vs_nominal` certifies the controllers of the committed
evidence file (its `controls` option). Tolerances: rounding
(1e-10 absolute plus 1e-8 relative) by default; margins and witnesses
refined to the 1e-8 bracket (1e-8 relative) and their evaluation counts (3);
adversarial minima to 5e-9 (an L-BFGS-B run that stops an iteration earlier
or later moves by up to its relative stopping tolerance 2.2e-9); the angle
budgets of the CNOT controllers, whose nominal error near 1e-12 amplifies a
last-bit fidelity difference about 7e5 times (1e-7 relative); the `tol`
column of the verification table, itself a rounding allowance (1e-13); the
`tv_slope` slack, a central difference with step 1e-6 that turns the
fidelity differences of MATLAB's expm and BLAS (about 1e-14) into slope
differences of up to about 5e-9 (1e-8). The
bracket audit's wall-clock columns and `environment.json` describe the
engine and machine and are not compared.

## `make verify`

`make verify` checks stored results from a finished `make run`.
It leaves `results/` and the paper repositories unchanged: it
recomputes into `build/`, compares, and stops on a missing result
instead of computing that result. Run `make run` first, and
`make sync` when you need the paper copies, so a pass means the
stored results and paper artefacts match what the code reproduces.

`make verify`, `make verify-QRM` and `make verify-xQRM` run every part
below, display its output, and keep that output in
`build/verify/logs/<part>.log`. They then write one report,
`build/verify/<target>.md`, print one line per part with the report
path, and fail if any part failed. The report lets you check the
work from the code alone. It records:

- the code commit, any uncommitted changes, and the paper-repository
  commits;
- a SHA-256 digest of the `results/` tree that was checked
  (`python3 scripts/verify_report.py --digest` recomputes it for a checkout);
- the machine, Python and package versions, `ENGINE` and `JOBS`;
- for each part, what it checks, the result, the duration, the result
  lines of its log, and every line that reports a problem;
- the parts verify leaves out, and the commands that repeat the run.

A single part, for example `make verify-xQRM-theorems`, runs with no
report.

| part | what it checks |
| :--- | :--- |
| `verify-PAPER-reproduce` | recomputes every result of the paper into a separate tree and compares it numerically with the committed tree; regenerates the paper tables, macros, figures and the verified-reversal table from `results/` into that tree and compares them with `results/paper-xqrm` and the paper copies; every table, figure and macro the paper cites must be generated (unused generated macros are allowed) |
| `verify-xQRM-replay` | the Arb replay of the CNOT evidence, the chord and NOT-pulse tables, and the independent mpmath recomputation of every enclosed witness; the `verified` extra is installed by `make install` |
| `verify-QRM-consistency` | every number of the QRM manuscript against the results tree (report under `build/verify_paper_<results-id>.md`) |
| `verify-xQRM-theorems` | the certified inequalities over the shipped ensemble, as stored by `make run-xQRM-verification` (`scripts/run_theorem_verification.py`) |
| `verify-xQRM-synth` | the same checks on a freshly synthesised ensemble |

`verify-xQRM-reproduce` (`scripts/check_reproducible.py --paper xqrm`)
covers the interval stage as well. After the floating drivers have
written the scratch tree (`build/repro/xqrm`), it runs the scripts of
`run-xQRM-certify` on that tree, each with `--results <scratch>` and in
the same order: the CNOT replay (average and worst case, from the
evidence that `run_robust_vs_nominal.py --adversary --evidence` wrote
with the CSV), the mpmath witness check, the chord and NOT-pulse
comparisons, the enclosed surveys, the adversarial witnesses (the stored
searches and the ensemble trajectory witnesses), the new
methods, `xqrm_certify_tables.py` and the circuit-bound comparison
(`certify_circuit_bound.py`) with its table (`gen_circuit_bound_table.py`).
It then compares every committed
file of the `*-enclosed` trees and `adversarial-witnesses-python`, the
replay reports and the comparison tables
with the recomputed copies, exactly; only the timing fields (`seconds`)
are skipped, and the floating evidence and worst-case candidates are
compared to the numerical tolerance. A replay report records the
SHA-256 of its evidence, so it matches only if the evidence was
recomputed bit for bit. The stage needs python-flint in the repository
venv; without it, or when a script lacks `--results`, the step is
reported missing rather than run against `results/`. It takes as long as
`run-xQRM-certify` (hours); `--skip-certify` leaves it out, and a
`--first` smoke run omits it.

## Theorem checks (`qrobustness.verify`)

Each check evaluates a certified inequality as a slack. The slack is the
certified quantity minus its bound, and it is non-negative when the
inequality holds. The check fails only when the slack is negative by more
than a tolerance. The tolerance comes from the computation. Fidelities are
evaluated by two propagator routes, a per-interval eigendecomposition and
`expm`, and their discrepancy plus the unitarity defect set the tolerance.
Where a certificate stops on a band (eta), that band is the tolerance.
Probes sit where a certificate is most likely to fail: on the certified
boundary, on sign-modulated and sparse trajectories, under sub-interval
refinement, and under multi-start adversaries.

| check | inequality |
| :--- | :--- |
| `check_metric_triangle` | arccos F is a metric (triangle inequality) |
| `check_absorption` | angular nominal-error absorption implies F >= F_T on the target |
| `check_constant_margin` | F(mu) >= F_T on a dense grid of [-M, M] |
| `check_polytope` | F >= F_T in the certified cross-polytope |
| `check_lipschitz_pairs` | trajectory Lipschitz bound on pairs inside the safe set |
| `check_tv_slope` | trajectory slope bound along homotopies |
| `check_fs_angle` | theta(U_S, U(delta)) <= m s on refined trajectories |
| `check_trajectory_certificate` | adversaries at r_0, r_FS, M^{K,tri}_tv cannot break F >= F_T |

Each check returns a `CheckReport` (number of probes, minimum slack, tolerance,
the probe that attained the minimum), so a failure can be reproduced in
isolation. A failure is a theorem violation, an implementation error or an
under-estimated tolerance; reproduce the arg-min probe before changing a
tolerance.

## MATLAB and Octave coverage

| module | peer | test |
| :--- | :--- | :--- |
| `core` (incl. `iterative_margin`), `optimize`, `plotting` | `+qrobustness` | `test_*` core tests, `test_evaluation_band.m`; parity on the QRM tables |
| `kosut` | `+qrobustness/+kosut` | `test_kosut_bound.m`; parity on the Kosut tables |
| `lengthspace` | `+qrobustness/+lengthspace` | `test_lengthspace.m` |
| `multiparam` | `+qrobustness/+multiparam` | `test_multiparam.m` |
| `timevarying` (certificates) | `+qrobustness/+timevarying` | `test_timevarying.m` |
| `lindblad` | `+qrobustness/+lindblad` | `test_lindblad.m` |
| `berberich` (incl. the full circuit bound) | `+qrobustness/+berberich` | `test_berberich.m` (parity values from Python; conditional and exact idle) |
| Berberich and circuit-bound drivers (`run_berberich_comparison`, `run_circuit_comparison`) | `matlab/examples/` peers of the same names (`part`/`merge_from` for the circuit bound) | parity on the full tables (`compare_time_bandwidth_tables.py`); reduced reruns in `parity-drivers` |
| `kosut.gram_model`, `dual_model`; `lindblad.frechet_derivative`, `choi_roundtrip_exact`, `relaxation_time`, `dephasing_time`, `coherence_time`, `rates_from_times`, `open_structure_constants`, `make_open_fidelity_fn`, `diamond_norm_free`; `multiparam.make_multiparam_fidelity_fn`; `optimize.pack_controls`, `unpack_controls`; `timevarying.tv_bracket`; `plotting.save_fig` | the same packages (`+qrobustness` for `optimize` and `plotting`) | `test_peer_functions.m` and `python/tests/test_peer_functions_reference.py`, shared values |
| `states`, `openstates` | `+qrobustness/+states`, `+openstates` | `test_states.m`, `test_openstates.m` (parity fixture) |
| sensitivity-aware bounds, input-specific gauge, preparation chains (in `lengthspace`, `timevarying`, `multiparam`, `lindblad`, `states`) | the same packages | `test_sensitivity_and_input.m` and its Python peer, with shared reference values |
| time-bandwidth drivers (`run_cnot_case_study`, `run_duration_sweep`, `run_scaling_example`, `run_single_qubit_example`, `run_klr_continuation`, `run_kosut_validity`, `run_budget_sweep`, `run_klr_trajectory_bracket`) | `matlab/examples/` peers of the same names (frozen ensembles; synthesis is Python only) | parity on the tables, the first N controllers where a run takes hours (`compare_time_bandwidth_tables.py`) |
| open-system and state drivers (`run_open_system_case_study`, `run_open_amplitude_damping`, `run_open_threshold_sweep`, `run_mixed_example`, `run_dnorm_certificates`, `run_state_examples`) | `matlab/examples/` peers of the same names | parity on the full tables (`compare_open_state_tables.py`) |
| `adversary` (deterministic trajectory witnesses) | `+qrobustness/+adversary` | `test_adversary.m` and its Python peer, with shared reference values; `make test-parity` compares the ensemble runs (`compare_adversarial_witnesses.py`: same decisions, values to 1e-8, waveform entries to 1e-6 of the amplitude, evaluation counts to 2%) |
| random-start adversarial search (`timevarying.adversarial_fidelity`, `adversarial_upper_bound`, `tv_fidelity_and_gradient`, `toggling_frame_integral`) | `+qrobustness/+timevarying`, on `qrobustness.lbfgsb` and `qrobustness.nprandom` | parity on `tv_bracket`, `fs_validity`, the verification table and `robust_vs_nominal` (`parity-drivers`) |
| `numpy.random.default_rng` (PCG64, SeedSequence, ziggurat normals, Lemire integers, `choice`) | `+qrobustness/+nprandom` | `test_nprandom.m` and `python/tests/test_nprandom_reference.py`, the same values bit for bit |
| SciPy's L-BFGS-B | `qrobustness.lbfgsb` | through the parity of the searches above |
| `synthesis` | `+qrobustness/+synthesis` | `test_synthesis.m` and its Python peer, with shared reference values; parity on `robust_vs_nominal` |
| `verify` | `+qrobustness/+verify` | `test_verify.m` and `python/tests/test_verify_reference.py`, shared values; parity on the verification table |
| `multiparam.sphere_directions` | `+qrobustness/+multiparam` | bit for bit (NumPy's stream) |
| multiparameter, algorithm, verification and CNOT-pair drivers (`run_multiparameter_case_study`, `run_joint_gauge`, `run_slice_scan`, `run_algorithm_tests`, `run_bracket_audit`, `run_theorem_verification`, `run_fs_validity`, `run_new_methods_example`, `run_robust_vs_nominal`) | `matlab/examples/` peers of the same names | `parity-drivers` (`compare_driver_tables.py`) |

`lindblad.diamond_norm` in MATLAB/Octave is the solver-free upper bound
(Python `diamond_norm_free`, also available under that name); Python's SDP
`diamond_norm` has no peer, so `open_structure_constants` uses the
solver-free bound in the peers and agrees with Python to the gaps of the
two verified bounds, not to rounding.

## Claims stated in the paper text

Tables, figures and macros follow the data on every `make sync-xQRM`;
sentences that state a result in words do not. `scripts/text_claims.py`
lists each such sentence of the xQRM paper with a check against the results
tree (orderings of margins, which channel loses most in the worst case, that
certified radii stay below continued margins, and so on).
`gen_paper_xqrm_macros.py` runs the checks, so sync stops and quotes the
contradicted sentences instead of publishing tables the prose
contradicts. `python scripts/text_claims.py` prints every claim and whether
it holds; `python/tests/test_text_claims.py` checks that the committed
results support them and that the checks fail on contradicting data (on a
copy of the files each claim declares as its `inputs`). When a sentence in
the paper changes, change its entry in the list. Numbers in such sentences
are macros; a claim checks the words (orderings, "all", "most",
"close"), and states its reading of a vague word in its docstring.
`python/tests/test_paper_bracket_tables.py` checks that the trajectory-
bracket and circuit-bound tables refuse incomplete or unordered input.
