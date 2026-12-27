# Quantum Robustness Margins

> SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>\
> SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>\
> SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>\
> SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>\
> SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
>
> SPDX-License-Identifier: AGPL-3.0-or-later

This repository analyses how calibration errors, time-dependent perturbations and dissipation affect the fidelity of quantum control at a specified time. You can test a unitary transformation over input states, or specify a target state for preparation, transfer or storage. The synthesis routines generate ensembles of piecewise-constant gate controls.

The repository holds the code and numerical results for two papers.

- **QRM** -- *Fidelity-Based Robustness Margins for Quantum Control*, [arXiv:2608.03698](https://arxiv.org/abs/2608.03698). The scalar-perturbation margin: the gate-fidelity sensitivity bound, the Lipschitz constant it induces, and Algorithm 1.
- **xQRM** -- *Certified Robustness Regions for Quantum Control*. The paper derives joint tolerances for constant offsets, bounded fluctuations and decay rates. Examples include ground-state preparation in an Ising chain and reversals in the ranking of NOT and CNOT pulses.

`PAPER` selects between them throughout the build: `make run-QRM`, `make verify-xQRM`, and so on.

**Scope:** The gate ensemble studies use the frozen controller sets under `data/controllers/`. Synthesis writes new ensembles to `results/synth-*` and leaves `data/controllers/` unchanged. The papers hold the theory, the experiments and the results. This repository documents the code ([docs/api.md](docs/api.md)), the results files ([docs/layout.md](docs/layout.md)) and the tests ([docs/verification.md](docs/verification.md)).

**Provenance of the controllers:** Results under `results/` come from this code. The controller ensemble in `data/controllers/` is frozen from earlier optimisation runs. `optimize_controller` repeats that synthesis workflow; it need not reproduce the original algorithm, parameters, or constraints. Both engines use L-BFGS-B from the same seeded start. A converged run gives the same controller in either engine. A run stopped at its iteration limit is reproducible only in the pinned environment. A new synthesis gives a different ensemble of the same kind.

## Features

- Gate propagator and normalised gate fidelity
- Lipschitz constant L_{\hat{H}} from the paper's sensitivity bound
- Differential sensitivity \zeta, with the segment derivative in exact closed form (Gauss-Legendre quadrature selectable via `method='quadrature'`)
- Iterative one-dimensional robustness margin (Algorithm 1 default; selectable solvers)
- MATLAB and Python APIs for the same certificate layers, with matching
  paper-style plots (see below for what the peer leaves out)
- Paper case-study reproduction via `make run-QRM-margins` in any engine
- Joint static regions, trajectory certificates and Lindblad and signed-rate bounds (xQRM)
- State preparation and storage under field errors and dephasing. Run
  `make run-xQRM-states` for the Ising and GHZ examples. Set `ENGINE=matlab`
  or `ENGINE=octave` for the matching implementations.
- Comparison bounds: the Kosut-Lidar-Rabitz time-bandwidth bound (arXiv:2507.01215) and the Berberich et al. gate-level bound, specialised to the structured model
- Fidelity-maximising controller synthesis (GRAPE + quasi-Newton), smoke-tested
  by `make test-synth`; run `scripts/run_synthesize_controllers.py` (or its
  MATLAB peer) directly to generate a full ensemble. Synthesis is a separate
  experiment: the gate comparisons use the frozen ensembles.

## Requirements

- **Python** 3.10+ with NumPy, SciPy, pytest; matplotlib for plots (`qrobustness[plot]`). Reference implementation, and the source of the manuscript figures.
- **MATLAB** R2020b+ (peer; required by `make test-parity ENGINE=matlab`). No toolbox is required: synthesis and the adversarial searches use the in-package L-BFGS-B port.
- **Octave** 7+ (peer: any target with `ENGINE=octave`). No Octave Forge packages are required: the optimiser (`qrobustness.lbfgsb`), the random streams and the rank statistics are in-package.
- Git LFS for large `.mat` / `.png` artefacts
- The open-system certificates run with NumPy and SciPy (solver-free diamond norm); the SDP diamond norm `lindblad.diamond_norm` additionally needs `cvxpy` (`qrobustness[open]`), with the solver named by `lindblad.DEFAULT_SDP_SOLVER`.
- `make install` installs the pinned set in [`python/requirements-repro.txt`](python/requirements-repro.txt), the environment used for the published results. Pass `PINS=` to build against current releases instead.

## Quick start

### Python

```bash
cd python
pip install -e ".[dev]"
pytest
```

### MATLAB

```matlab
addpath('matlab');
help qrobustness.iterative_margin
```

```bash
make test ENGINE=matlab
```

## Reproduce paper results

Inputs: [`data/controllers/problem9_tf15_K32_quasi-newton/`](data/controllers/problem9_tf15_K32_quasi-newton/)

```bash
make install              # the environment, from the pinned set
make test                 # lint, then unit tests, synthesis smoke and parity
                          # against Python for every engine (ENGINE=... for one);
                          # every stage runs, then one tally per engine
make run                  # every experiment of both papers (run-PAPER for one)
make verify               # check stored results: recompute into build/,
                          # compare, then the falsifiable property checks;
                          # read-only; writes build/verify/verify.md
                          # (verify-PAPER for one paper)
make sync-PAPER           # copy the generated artefacts into the paper repo
make sync                 # both papers
make clean                # build/; distclean also the environment,
                          # maintainer-clean also every generated result
```

`ENGINE` selects the implementation for `run` and `test`. The default is
`python`, the reference: `make run-xQRM-multiparam ENGINE=octave`.
`verify` and `sync` run in Python only. A `run` or `test` target with no
implementation for the engine you chose fails. It does not fall back to
Python, so a pass means that engine did the work.
Add `-EXPNAME` to `run-` or `-ID` to `verify-` for one part.
`make help` lists those names. Every target runs all of its parts.

The paper repositories must be sibling directories; pass `PAPER_ROOT` with
`sync-QRM` or `sync-xQRM` to override the location of that paper. Python is the reference
implementation. MATLAB and Octave are peers, held to it by cross-engine
comparisons against each other's committed result tables. `make help` lists
the `run` and `verify` part names and the cleanup targets.

The peer implements every public library function and every experiment
driver, including the Berberich and circuit-bound comparisons. Adversarial
search, GRAPE synthesis, and the certificate harness use `qrobustness.nprandom`
and `qrobustness.lbfgsb`. Robust GRAPE stops at its iteration limit on a
rounding-dependent path, so `run_robust_vs_nominal` parity certifies the
controllers in the committed evidence file. Nominal controllers are
reproduced. Interval enclosures and the SDP diamond norm remain Python-only.

## Documentation

| Document | Covers |
|----------|--------|
| [docs/api.md](docs/api.md) | Modules and functions, inputs and outputs, result fields and statuses, accuracy classes, and the paper symbols they correspond to |
| [docs/layout.md](docs/layout.md) | Repository and results trees, every results file and its columns, publication to the papers |
| [docs/verification.md](docs/verification.md) | What `make test` and `make verify` check, the theorem checks, and MATLAB/Octave coverage |

## Repository layout

```text
matlab/+qrobustness/     MATLAB toolbox
matlab/examples/         Paper case-study / synthesis drivers
matlab/tests/            MATLAB unit + consistency tests
python/src/qrobustness/  Python package (+ plotting)
python/tests/            pytest suite
data/controllers/        Frozen paper controller set
results/lipschitz-margin-matlab/    Lipschitz-margin results (MATLAB)
results/lipschitz-margin-python/    Lipschitz-margin results (Python)
results/lipschitz-margin-octave/    Lipschitz-margin results (Octave)
results/synth-*/         Regenerable synthesis (+ optional margins; local)
results/time-bandwidth-bound-*/ Kosut et al. and Berberich et al. comparisons
results/*-python/        xQRM results (see docs/layout.md)
results/lindblad-margin-{matlab,octave}/, results/state-examples-{matlab,octave}/
                         Open-system and state-example peers (compared, not published)
results/circuit-bound-{matlab,octave}/  Circuit-bound peers (compared, not published)
results/paper-xqrm/      Generated xQRM tables, figures, macros
build/                   Scratch (gitignored)
CITATION.cff             Citation metadata (GitHub "Cite this repository")
.zenodo.json             Zenodo deposition metadata (applied on release)
CHANGELOG.md             Release history
docs/                    API, layout and results files, verification
scripts/                 Reproduction / compare / verify / bench
```

## Releases

Development is on [qyber.black](https://qyber.black/spinnet/code-quantum-robustness-margins).
A mirror of the repository is on
[GitHub](https://github.com/qyber-black/code-quantum-robustness-margins).
Tagged releases are archived on Zenodo, which mints a DOI for each release from
[`.zenodo.json`](.zenodo.json). [`CHANGELOG.md`](CHANGELOG.md) holds the release history.

Release checklist:

1. Finish `make run` and `make sync`, then pass `make verify` (both papers
   recomputed and compared, then the property checks; the report is
   `build/verify/verify.md`) and `make test`.
2. Version agrees across `CITATION.cff`, `.zenodo.json`,
   `python/pyproject.toml`, `python/src/qrobustness/__init__.py` and
   the paper repository's `refs.bib`; `CHANGELOG.md` has an entry with
   the release date.
3. `reuse lint` is clean and `cffconvert --validate` passes (both run in CI).
4. Tag the release; the GitHub mirror triggers the Zenodo deposition.

## Citation

If you use this code, cite the software and the accompanying preprint.

**Software**

F. C. Langbein, S. P. O'Neil, S. Schirmer, C. A. Weidner, E. A. Jonckheere.
**Fidelity-Based Quantum Robustness Margins**. Version 1.1.0. Software, 2026.
<https://qyber.black/spinnet/code-quantum-robustness-margins>
(GitHub mirror: <https://github.com/qyber-black/code-quantum-robustness-margins>)

```bibtex
@software{langbein2026qrobustness,
  title   = {Fidelity-Based Quantum Robustness Margins},
  author  = {Langbein, F. C. and O'Neil, S. P. and Schirmer, S.
             and Weidner, C. A. and Jonckheere, E. A.},
  version = {1.1.0},
  year    = {2026},
  url     = {https://qyber.black/spinnet/code-quantum-robustness-margins},
}
```

**Paper (QRM)**

S. P. O'Neil, F. C. Langbein, C. A. Weidner, E. A. Jonckheere, and S. Schirmer.
**Fidelity-Based Robustness Margins for Quantum Control**.
Preprint, 2026. [arXiv:2608.03698](https://arxiv.org/abs/2608.03698)

```bibtex
@misc{oneil2026fidelity_margins,
  title         = {Fidelity-Based Robustness Margins for Quantum Control},
  author        = {O'Neil, S. P. and Langbein, F. C. and Weidner, C. A.
                   and Jonckheere, E. A. and Schirmer, S.},
  year          = {2026},
  eprint        = {2608.03698},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  url           = {https://arxiv.org/abs/2608.03698},
}
```

**Paper (xQRM)**

*Certified Robustness Regions for Quantum Control*.

[`CITATION.cff`](CITATION.cff) holds the machine-readable entries, which GitHub
also renders as "Cite this repository", and [`.zenodo.json`](.zenodo.json)
is the file Zenodo reads when it deposits a release.

## License

[AGPL-3.0-or-later](LICENSES/AGPL-3.0-or-later.txt). This repository is [REUSE](https://reuse.software/) compliant (`reuse lint`).

Some MATLAB/Octave files copy or translate third-party code so that the
peers draw NumPy's random numbers and follow SciPy's optimiser. They
keep the original notices under [BSD-3-Clause](LICENSES/BSD-3-Clause.txt)
and [MIT](LICENSES/MIT.txt) beside AGPL-3.0-or-later. Each file's SPDX
header names the holders:

- `+qrobustness/+nprandom/ziggurat_tables.m` (NumPy's tables, copied bit for
  bit) and `standard_normal.m`: NumPy Developers (BSD-3-Clause) and Julia
  contributors (MIT), from whom NumPy's ziggurat derives.
- `+qrobustness/+nprandom/pcg_step.m`, `next_uint64.m`, `next_uint64_batch.m`,
  `next_uint32.m`: Melissa O'Neill's PCG64 (MIT); `default_rng.m` also
  SeedSequence from `numpy.random` (Kevin Sheppard; NCSA or BSD-3-Clause,
  used under BSD-3-Clause).
- `+qrobustness/+nprandom/random.m`, `uniform.m`, `integers.m`,
  `bounded_uint32.m`, `choice.m`: NumPy's distributions library (NumPy
  Developers; BSD-3-Clause) and the `Generator` methods of `numpy.random`
  (Kevin Sheppard; BSD-3-Clause), and for `random.m` also the PCG64 double
  conversion (Melissa O'Neill; MIT), as each file's header lists.
- `+qrobustness/lbfgsb.m`: L-BFGS-B 3.0 (Zhu, Byrd, Nocedal, Morales;
  BSD-3-Clause), SciPy (BSD-3-Clause) and SciPy's L-BFGS-B wrapper
  (David M. Cooke; MIT).
