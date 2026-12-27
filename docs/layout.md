# Repository layout and results files

## Tree

| Path | Contents |
| :--- | :--- |
| `python/src/qrobustness/` | Python package (reference implementation) |
| `matlab/+qrobustness/` | MATLAB/Octave peer package; `matlab/examples/` drivers, `matlab/tests/` unit tests |
| `python/tests/` | Python unit tests |
| `scripts/` | experiment drivers (`run_*.py`), paper-artefact generators (`gen_paper_xqrm_*.py`), reproduction and consistency checks |
| `data/controllers/<id>/` | frozen inputs: problem definition and controller CSV (see each README) |
| `results/<method>-<engine>/` | committed results, one tree per method and engine |
| `results/<method>-enclosed/` | interval (Arb) enclosures of the reported margins, average case and worst case over input states (`make run-xQRM-certify`, compared by `make verify-xQRM`) |
| `results/adversarial-witnesses-python/`, `results/adversarial-witnesses-enclosed/` | stored adversarial trajectories and their Arb-enclosed violations (`scripts/certify_witnesses.py`); `trajectory_witnesses_<FT>.*`, the ensemble witnesses (upper ends of M_tv) of `run_adversarial_witnesses` (`make run-xQRM-witnesses`; peers write `adversarial-witnesses-matlab`, `-octave`) |
| `results/circuit-bound-python/`, `results/circuit-bound-enclosed/` | the full circuit bound of Berberich et al. against the paper's radii on the three ensembles, floating and enclosed |
| `results/new-methods-python/` | the sensitivity-aware, worst-case and input-specific certificates on the CNOT ensemble, and `klr_continuation_<FT>.csv`, the static continuation with the KLR, path and sensitivity-aware radii, average and worst case (`M_*`, `Mup_*`, `n_*` evaluations, `c_*` centres, `status_*`, wall time `t_*`; floating point) |
| `results/scaling-evidence-<engine>/` | gauge cost against the number of qubits, from Pauli coefficients and from dense matrices (`run_scaling_evidence`, `make run-xQRM-scaling-evidence`) |
| `results/paper-xqrm/` | generated xQRM tables, figures and macros, copied to the paper by `make sync-xQRM` |
| `results/synth-*/` | regenerable synthesised controller sets (not committed) |
| `build/` | scratch (smoke tests, scratch reproduction); not committed |

Result trees take their names from the method. The paper-specific build lives in
the `PAPER_*` / `XPAPER_*` block of the `Makefile`. `scripts/_paper.py`
records which driver writes each results file. Driver flags are defined in
`scripts/_invocations.py`.

## Papers and publication

The papers are sibling repositories. By default they are `../paper-QRM`
(QRM) and `../paper-xQRM` (xQRM), the defaults of `PAPER_ROOT` in `sync-QRM` and `sync-xQRM`, relative to
this repository. `make sync-QRM` copies the QRM figures. `make sync-xQRM`
regenerates the xQRM tables, figures and macros from `results/` and copies
them. Only the Python trees are published. The MATLAB and Octave trees are
compared with them in the parity stage of `make test`. `make verify`
reports a paper whose copies differ from the generated artefacts. It leaves
the paper unchanged.

## Results files (Python trees; columns by group)

`<FT>` is the threshold, `0.999` throughout. Margins use units of the
perturbation parameter (relative errors for multiplicative structures).

**`lipschitz-margin-*` (QRM; also MATLAB and Octave)**

- `margins_table_<FT>.csv`: per controller `fid`, `err` (eps_0), and per
  structure `H0`, `H1`, `H2`: `M_*`, `Mm_*`, `Mp_*` (margin and the two
  rays), `zeta_*` (sensitivity).
- `focal_tests_<FT>.csv`: rank statistics of M_j against \|zeta_j\| (Spearman,
  Kendall, Holm-corrected p).
- `correlations_<FT>.tex`, `H*_all.png`, `robustness_margins_*.png`: QRM
  table and figures. Consistency reports go under `build/`.

**`time-bandwidth-bound-*` (Kosut comparison; also MATLAB and Octave)**

- `kosut_comparison_<FT>.csv` (additive absorption),
  `..._angular.csv` (angular absorption, the default),
  `..._angular_tv.csv` (trajectory class): per structure `M_*`, `KM_*`
  (M^K or M^{K,tri}_tv), `ratio_*`, `KTOb_*` (T Omega_bnd), `Kflb_*` (F_lb),
  `wunc_*`, `wavg_*`, `wdev_*`.
- `validity_<FT>.csv`, `validity_<FT>_tv.csv`, `validity_witness_<FT>.csv`
  (xQRM): `KM`, the attacked margin m (M^K, or M^K_tv for `_tv`, as the
  xQRM tables report it: nominal error 1 - F0, angular absorption,
  margin-maximising scalar shift, smallest trajectory bound), the
  adversarial minimum fidelity at budgets m and 1.05 m on the control grid
  and its x4, x16 refinements (`Fmin_*`), `violated`, and the measures
  `omega_*` of a violating trajectory on the shifted structure.
- `fs_validity_<FT>.csv`: the same attack at r_FS (`speed` = s).
- `budget_sweep_ctrl16_H1.csv` (xQRM): minimum fidelity against budget m;
  the comment line holds r_0, r_FS and the M^K_tv, M^K of the validity
  files.
- `berberich_comparison_<FT>.csv` (xQRM): the interval-wise specialisation
  at the margin-maximising scalar shift (`berberich.best_shift_margin`, as
  the enclosure): `MB_ind` (M^B_tv), `MB_sys` (M^B), `gamma_*`,
  `magnus_ok`, `Fmin_attack`, and the shift of `MB_sys`, `shift_sys`,
  `family_sys`. The Kosut values of record are in the enclosed
  `kosut_*` tables; the full circuit bound is in `circuit-bound-*`.
- `kosut_vs_lipschitz_*.png`: comparison figures.
- `klr_tv_bracket_<ens>_<FT>.csv` (xQRM, `run_klr_trajectory_bracket.py`,
  `<ens>` in `single_qubit`, `cnot`, `duration`, `threeq`, `scaling4q`):
  both ends of M^K_tv per controller and structure (`kosut.
  trajectory_margin_brackets`), for the trace amplitude (`fid`) and the
  worst-case amplitude (`fidwc`): `KMtv_lo` (the lower end, as in the other
  drivers), `KMtv_hi` (the upper end over every constant shift of both
  families), `KMtv_hi_shift` (the upper end at the lower end's shift),
  `klr_shift`, `klr_family`, `klr_shift_hi`, `klr_family_hi`, `klr_gap`
  (the slack of the supremum search), the same with `wc`; `wavgtraj`,
  `wdevtraj` (the upper bounds behind `KMtv_lo`), `wavgtraj_lo`,
  `wdevtraj_lo` (the lower bounds of the ascent's sign pattern at that
  shift), `pieces`. Floating point; the certified upper ends are in the
  enclosed `klr_tv_upper_*` files.

**`circuit-bound-python`** (`run_circuit_comparison.py`): `circuit_<ensemble>_<FT>.csv`,
`<ensemble>` one of `threeq`, `cnot`, `scaling4q`; per controller and
structure the nominal `F0`, `F0_wc`, budgets `budget`, `budget_wc`; the
full circuit bound (Berberich et al. Eq. (11), intervals as gates) for
constant offsets `MB_static` (theorem as stated, average budget),
`MB_static_pf` (eigenphase form from the proof, average budget),
`MB_static_wc` (eigenphase form, worst-case budget), each with `_plus`,
`_minus`; `MB_static_n` (bound evaluations), `MB_static_phase`; the
trajectory relaxation `MB_tv`, `MB_tv_pf`, `MB_tv_wc`, its unit Gram and
triangle bounds `tv_agram`, `tv_atri`; the interval-wise `MB_ind_old`,
`MB_sys_old`; and the comparators `rfs`, `r_chord`, `box_chord`, `rfs_wc`,
`r_chord_wc`, `box_chord_wc`.

**`klr_tv_upper_<survey>_0.999.csv`** in `cnot-enclosed` (`cnot`,
`duration`), `multiparameter-margin-enclosed` (`threeq`), `scaling-enclosed`
(`scaling4q`) and `single-qubit-enclosed` (`single_qubit`)
(`certify_klr_upper.py`): the certified upper end of M^K_tv next to the
enclosed lower end of the `kosut_*` file. Per row `KMtv_lo` (copied),
`KMtvup_hi` (enclosed upper end over every constant shift of both families,
from enclosed lower bounds on the measures and the upper end `F_hi` of the
nominal fidelity), `KMtvup_float` (the floating value), `KMtvup_shift_hi`
(at the lower end's shift), `wavgtrajsup_lo`, `wdevtrajsup_lo` (enclosed
lower bounds on the trajectory measures there), `pieces`, `leaves`, the
same for the worst-case amplitude (`KMtvwc_lo`, `KMtvwcup_hi`, ...), and
the ratios `rfs_over_KMtvup_lo`, `rfswc_over_KMtvwcup_lo` (r_FS over the
upper end: certified lower ends of the fair ratio) beside the copied
`rfs_over_KMtv_lo`, `rfswc_over_KMtvwc_lo` (over the lower end).
`check_klr_tv_upper_<survey>_0.999.json`: per structure the bracket width
`KMtvup_hi / KMtv_lo`, both ratios (median, range, count above 1) and the
floating value over the enclosed upper end.

**`circuit-bound-enclosed`** (`certify_circuit_bound.py`):
`circuit_<ensemble>_0.999.csv` with the enclosed `F_lo`, `Fwc_lo`,
`budget_lo`, `budget_wc_lo`; `MB_static{,_pf,_wc}_lo` (certified prefix of
both rays), `_hi` (an enclosed failure; empty if none was proved),
`_plus_lo`, `_minus_lo`, `_status` (`stopped` when the cover reached its
resolution, `capped` at the evaluation cap); `MB_static_n`;
`MB_tv{,_pf,_wc}_lo`, `tv_agram_hi`, `tv_atri_hi`, `MB_ind_old_lo`; the
sensitivity-aware static radii `r_chord_lo`, `r_chord_wc_lo` with their
coefficients `chord_{path,a,b}{,_wc}_hi`; the trajectory-box radii
`box_chord_lo` (Choi form) and `box_chord_wc_lo` (worst case) with
`box_{path,A,B}{,_wc}_hi`; copied from the enclosed surveys `M_lo`,
`Mwc_lo`, `rfs_lo`, `rfs_hi`, `rfswc_lo`, `rfswc_hi`; ratios of certified
lower ends (`M_over_MBs`, `rfs_over_MBs`, `rchord_over_MBs`,
`rfs_over_MBtv`, `boxchord_over_MBtv`, the same against the `pf` margins,
`Mwc_over_MBswc`, `rfswc_over_MBswc`, `rchordwc_over_MBswc`,
`rfswc_over_MBtvwc`, `boxchordwc_over_MBtvwc`, `MBtv_over_MBindold`);
`seconds`. `check_circuit_<ensemble>_0.999.json`: enclosed against
floating, static bracket widths, per structure the median, minimum,
maximum and the controllers below 1 of every ratio, and `skipped`: the
parts not run, their columns and the ratios they feed. By default the
four-qubit worst-case box part is not run (its pairwise spectral norms
did not finish in eight hours per row), so `box_{path,A,B}_wc_hi`,
`box_chord_wc_lo` and `boxchordwc_over_MBtvwc` are empty in
`circuit_scaling4q_0.999.csv`; `--all-parts` runs it.

**`multiparameter-margin-python`**

- `multiparam_<FT>.csv` (Lipschitz step) and `..._angular.csv` (angular
  step): `L_H*`, polytope radii `poly_r_H*`, inradii, `r0_*`, and per
  direction (`+e0` ... `diagppp`) `M_*`, `Mupper_*`, `nev_*` (evaluations,
  both rays of the direction); the angular run also has `rang_*`, the
  one-step angular radius at the nominal point.
- `joint_gauge_<FT>.csv`: diagonal and inradius gains of the joint and
  angular gauges over the cross-polytope, trajectory box gains.
- `tv_bracket_<FT>.csv`: per controller and structure `r0`, `r_fs`,
  `M_const`, `M_const_upper`, `m_adv`, `F_at_adv`, `adv_violated`, the
  constancy-gap interval `gap_lower`, `gap_upper` (bounds on M_const -
  M_tv), and `n_adversary_evals` (fidelity evaluations of the adversarial
  searches).
- `slice_ctrl1_<FT>.npz`: fidelity scan of a two-parameter slice.

**`single-qubit-python`**: `single_qubit_<FT>.csv`: per structure `M`,
`M_upper`, analytic `delta_star`, `r0`, `r_fs`, `m_adv`, `KM`, `KM_tv`
(margin-maximising scalar shift, smallest trajectory bound), `KM_tv_tri`
(triangle bound at the `KM_tv` shift), `wavgtraj_dual_lo`, `wavgtraj_dual`
(the qubit dual-grid bracket), `klr_shift`, `klr_shift_tv` (the shifts).

**`cnot-python`**

- `cnot_margins_<FT>.csv`: per structure `M_*`, `r0_*`, `rfs_*`, `KM_*`,
  `KMtv_*` (Kosut margins at the margin-maximising scalar shift of the
  structure, smallest trajectory bound; the shifts in `KMshift_*`,
  `KMtvshift_*`; likewise in `duration_sweep` and `scaling4q_margins`); inradii;
  dephasing `M_gamma`, `r0_gamma`, `gamma_star`.
- `duration_sweep_<FT>.csv`: the same against `tf`.
- `robust_vs_nominal_<FT>.csv`: per controller `kind` (nominal/robust),
  `seed`, angle budget `budget`, pulse areas `area_X*`, per structure `M_*`,
  `Mupper_*`, `rfs_*`, adversarial `madv_*` with re-evaluated fidelity
  `madvF_*`, toggling-frame integral norms `cancel_*`, `inradius_gauge`.

**`scaling-python`**: `scaling4q_margins_<FT>.csv`: as `cnot_margins` for
five structures, with evaluation and step counts.

**`lindblad-margin-python`**

- `open_margins_<FT>.csv` (dephasing), `open_amp_<FT>.csv` (amplitude
  damping and the joint diagonal), `open_coherent_<FT>.csv` (coherent
  structure through the open-system constant): F^pro_0, constants `L_*`,
  margins, one-step radii, bisected reference `*_star` (a safe endpoint of
  the final bracket), ratios, evaluations.
- `open_threshold_sweep.csv`, `open_threshold_cohort.csv`: ratios against
  F_T and the controllers eligible at each threshold.
- `mixed_ctrl1.npz`: mixed coherent-dissipative region data.
- `dnorm_certificates.csv`: per generator the solver optimum `raw`, the
  verified `certified` value, `gap`, `rel_inflation`, `feas_shift`, solver
  status and name, and for the closed-form families the deviation from 2n.

**`lindblad-margin-matlab`, `lindblad-margin-octave`** (peers, `make
run-xQRM-open ENGINE=matlab|octave`): the same files, columns and row
order, with three differences that follow from there being no SDP solver
in MATLAB or Octave. `mixed_ctrl1.mat` (MATLAB v7, the same variables as
the `.npz`) uses the closed-form diamond norms, as
`run_mixed_example.py --dnorm closed` does; `dnorm_certificates.csv` holds
the verified solver-free bound (status and solver `solver_free`), as
`run_dnorm_certificates.py --solver free` does. `make test-parity` compares
these two with those Python runs (written to `build/parity-python/`) and
the other files with the committed Python tree
(`scripts/compare_open_state_tables.py`).

**`verification-python`**: `verification_<FT>.csv`: per check `n` probes,
`min_slack`, `tol`, `passed`, `max_fraction_of_bound`.

**`state-examples-python`** (xQRM state preparation and storage)

- `ghz_detuning_<FT>.csv`: per n, state and Choi speeds of the hold, the
  one-step state radius and its analytic crossing, the fidelity there, the
  gate radius and gate crossing, and the margin with detuning during
  preparation and hold (`M_all`, `M_upper_all`, `n_evals_all`).
- `tfim_preparation_<FT>.csv`: for the Ising ground-state example in the main text, per chain length `L` and nominal field `h0`, the
  parity of the ground state, the gap and the half-spread of dH in its
  parity sector (`gap`, `spread`, used) and over the whole space
  (`gap_global`, `spread_global`), C_prep by finite differences,
  sigma/gamma, half-spread/gamma, the one-step and integrated radii, and per
  direction the margin, evaluations and resolved crossing (the continuation
  keeps the global gap and spread). The range quoted in the paper compares the sector gap with the global gap using the enclosures in `results/state-examples-enclosed/tfim_preparation_0.999.csv`.
- `ghz_dephasing_<FT>.csv`: D/2, one-step radius, margin, analytic crossing.
- `state_variance_<FT>.csv`: integrated sigma_t against C^st and the Choi
  speed per controller, structure and initial state.
- `closed_limit.csv`: exact spread, verified closed form, SDP and
  solver-free diamond norms of the chain structures.

**Peers of the time-bandwidth drivers** (`make run-xQRM-cnot`,
`run-xQRM-scaling`, `run-xQRM-single-qubit`, `run-xQRM-kosut` with
`ENGINE=matlab|octave`): `cnot-<engine>/cnot_margins_<FT>.csv`,
`duration_sweep_<FT>.csv`, `scaling-<engine>/scaling4q_margins_<FT>.csv`,
`single-qubit-<engine>/single_qubit_<FT>.csv`,
`new-methods-<engine>/klr_continuation_<FT>.csv` and, beside the QRM
`kosut_comparison` files, `time-bandwidth-bound-<engine>/validity_<FT>[_tv].csv`,
`validity_witness_<FT>.csv`, `budget_sweep_ctrl16_H1.csv` and
`berberich_comparison_<FT>.csv`, and `circuit-bound-<engine>/circuit_<ensemble>_<FT>.csv`
(`run_circuit_comparison`): the columns
and row order of the Python files. A tree may hold the first N controllers
only (the peers' `controllers` or `first` option); `make test-parity`
compares those rows (`scripts/compare_time_bandwidth_tables.py`).

**Peers of the multiparameter, algorithm, verification and CNOT-pair
drivers** (`make run-xQRM-multiparam`, `run-xQRM-algorithm`,
`run-xQRM-verification`, `run-xQRM-kosut`, `run-xQRM-cnot` with
`ENGINE=matlab|octave`): `multiparameter-margin-<engine>/` (`multiparam_<FT>.csv`,
`multiparam_<FT>_angular.csv`, `tv_bracket_<FT>.csv`, `joint_gauge_<FT>.csv`,
`slice_ctrl1_<FT>.npz`), `algorithm-tests-<engine>/`,
`bracket-audit-<engine>/`, `verification-<engine>/`,
`time-bandwidth-bound-<engine>/fs_validity_<FT>.csv`,
`new-methods-<engine>/` (`new_methods_<FT>.csv`, `input_gauge_<FT>.csv`) and
`cnot-<engine>/robust_vs_nominal_<FT>.csv` with `cnot_evidence_<FT>.json`:
the same files, columns and row order as the Python files. The bracket
audit's `t_*` columns and `environment.json` describe the peer's engine
and machine. `make test-parity` reruns reduced versions under
`build/parity-drivers-<engine>/` and compares them with the Python rows
(`scripts/compare_driver_tables.py`).

**`state-examples-matlab`, `state-examples-octave`** (peers, `make
run-xQRM-states ENGINE=matlab|octave`): the same five files, columns and
row order; in `closed_limit.csv` the SDP columns `sdp_raw` and
`sdp_certified` are empty and `sdp_solver` is `none`.

**`algorithm-tests-python`**

- `crosstalk_<FT>.csv`: per controller and coupling `kappa`, the Gram
  correlation, radii and gains of the joint and angular gauges along the
  cancelling diagonal, the smallest fidelity on the certified boundaries,
  and the iterated diagonal margin.
- `rays_<FT>.csv`: per test ray the first unsafe point, `M`, `M_upper`,
  `reason`, `n_unresolved`, `n_evals`, and checks `prefix_ok`,
  `witness_ok`.

**`bracket-audit-python`**

- `brackets_<FT>.csv`: per controller, direction (the fourteen of
  `multiparam`), rule (`angular`, or the scalar `precursor` on the coordinate
  directions) and evaluation band: `M`, `M_upper`, `rel_width`,
  `reason`, `n_unresolved`, `n_evals` (the `+` ray).
- `timing_<FT>.csv`, `environment.json`: wall-clock medians and
  interquartile ranges (`t_*`) of preprocessing, one fidelity evaluation and
  one directional run (both rays), and the machine and library versions.
  The `t_*` columns are the only ones the reproduction check does not
  compare. On a desktop with other processes the medians agree to about 10%
  between runs, but the largest interquartile range does not: over ten runs
  on an idle CPU it ranged from 0.7% to 9.6%. Run the audit alone on a quiet
  machine before quoting it.

**`scaling-evidence-python`** (and `-matlab`, `-octave` from the peer
driver `matlab/examples/run_scaling_evidence.m`; compared with Python by
`python/tests/test_scaling_evidence_parity.py`)

- `scaling_evidence.csv`: per family (`chain`, `leakage`) and qubit count
  `n`, the counted work of `paulisum.interval_grams` (`lookups`,
  `products`, `stored_pauli`) with its closed form, leading-order dense
  sizes and costs (`dense_entries`, `ops_*_dense`), the Pauli-route values
  (`C_avg_d`, `alpha_cs`, `sep_avg_d`, `sep_wc_d`, `n_exact`), and, up to
  the dense caps, the agreement with the dense library (`*_relerr`,
  `s_bound_ratio`), the joint half-spread `C_wc_d_dense` and the chord
  coefficients. All values are gauge costs given the budget; the budget
  needs F(U_0) or F_wc(U_0), which is not computed.
- `scaling_fits.csv`: fitted exponents of the counts (`exponent`, power law
  in n) and of the wall times (`t_exponent`; power law for the Pauli route,
  base-2 exponent in n for the dense parts).
- `scaling_evidence_environment.json`: the machine, engine and thread
  settings. The `t_*` columns and `t_exponent` are wall times, specific to
  that machine, and the only ones the reproduction check does not compare;
  the operation counts are the evidence that transfers between machines.

**`adversarial-witnesses-python`** (and `-matlab`, `-octave` from the
peer driver `matlab/examples/run_adversarial_witnesses.m`; compared with
Python by `scripts/compare_adversarial_witnesses.py` in `make test-parity`)

- `trajectory_witnesses_<FT>.csv`: one row per ensemble (`threeq`, 61
  controllers, H0 H1 H2; `cnot`, 50, H0 X1 X2; `fourq`, 10, H0 X1..X4),
  controller, structure and `case` (`avg` trace amplitude, `wc` worst case
  over inputs): `steps` (control intervals times the 4 sub-steps of the
  search grid), `F0` nominal value, `found`, `m_adv` = max_k abs(delta_k)
  of the witness and `F_adv` its value (NaN if none was found), `m_ray`
  the best fixed-ray crossing before descent, `m_const` the constant
  waveform crossing, `start` the start that gave the witness, `levels` and
  `evaluations` of the search, `seconds` (wall time, not compared).
- `trajectory_witnesses_<FT>.json`: the settings and, per row, the
  waveform `delta` and, in the worst case, the state (`psi_re`, `psi_im`).

**`adversarial-witnesses-enclosed/trajectory_witnesses_<FT>.csv`**
(`certify_witnesses.py enclose-trajectories`): per row the enclosed value
at the witness (`F_lo`, `F_hi`: trace amplitude, or the overlap at the
stored state in the worst case) and F_wc (`Fwc_lo`, `Fwc_hi`), `violated`
(`F_hi` < F_T), `amp_hi` (the exact max_k abs(delta_k) rounded up: an
upper end of M_tv for that case when `violated`), `float_gap`,
`precision`. `check_trajectory_witnesses_<FT>.json` gives per ensemble,
structure and case the counts and the median, min and max of `amp_hi`.

**`paper-xqrm`**: `tables/*.tex`, `figures/*.pdf`, `macros.tex`.
`gen_paper_xqrm_tables.py` writes the tables from the result trees,
including `tab_trajectory_brackets.tex` (per ensemble and structure the
certified box radius `rfs_lo`/`rfswc_lo` of the enclosed survey against
`amp_hi` of the enclosed trajectory witness, trace amplitude and worst
case); `gen_circuit_bound_table.py` writes `tab_circuit_bound.tex` from
`circuit-bound-enclosed` in `make run-xQRM-certify`, and stops with the
missing rows named until every controller of the three ensembles is
enclosed; a ratio listed as skipped in the check report prints as `--`
with a footer line. Chord and NOT-pulse tables come from their own scripts in the
same stage.

## Synthesis output (`results/synth-*`)

`problem9.mat` (problem copy), `controllers.csv` (same schema as the
frozen set), `meta.json` (seed, number of runs, method, error statistics).

## Regression reference

The committed `results/` trees are the reference. A regeneration that
changes a number appears in `git status`. `make verify` recomputes into a
separate tree and compares the numbers. Generated figures are
byte-deterministic. The SDP solver is named
(`lindblad.DEFAULT_SDP_SOLVER`), so the open-system numbers do not follow
whichever solver happens to be installed. The environment is pinned in
`python/requirements-repro.txt`. `make install` installs that pin.
`PINS=` installs current releases instead.

Sources and documentation are ASCII. Mathematics is written in LaTeX-like
notation.
