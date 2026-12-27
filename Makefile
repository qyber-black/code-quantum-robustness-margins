# Quantum robustness margins -- reproduction and tests
#
# Python is the reference. MATLAB and Octave peers are compared with its
# committed result tables.

ROOT := $(abspath $(dir $(lastword $(MAKEFILE_LIST))))
MATLAB ?= matlab
OCTAVE ?= octave
# Implementation used by paper and test targets.
ENGINE ?= python
ENGINES := python matlab octave

# Adversarial-sweep workers, capped at 32. Seeds depend on the job, not
# execution order, so JOBS does not change results.
NPROC := $(shell nproc 2>/dev/null || echo 4)
JOBS ?= $(shell n=$(NPROC); test $$n -gt 32 && echo 32 || echo $$n)

ifeq ($(filter $(ENGINE),$(ENGINES)),)
$(error ENGINE must be one of $(ENGINES), got '$(ENGINE)')
endif

PYTHON := $(ROOT)/.venv/bin/python
# A venv console script stores its creation path and breaks if the checkout
# moves. Invoking the module does not.
PIP := $(PYTHON) -m pip
PYTEST := $(PYTHON) -m pytest
VENV := $(ROOT)/.venv
BUILD := $(ROOT)/build

# SERIAL_BLAS and per-driver flags (FLAGS_*, MFLAGS_*), generated from
# scripts/_invocations.py and shared with check_reproducible.
DRIVER_FLAGS := $(BUILD)/driver-flags.mk
ifeq ($(MAKECMDGOALS),)
include $(DRIVER_FLAGS)
else ifneq ($(filter-out verify-xQRM-replay,$(MAKECMDGOALS)),)
include $(DRIVER_FLAGS)
endif

# Analyses are named after the method, not a paper. Only the Python tree
# is published (sync-PAPER). MATLAB and Octave trees are compared peers.
LIPSCHITZ_PYTHON := $(ROOT)/results/lipschitz-margin-python
TBBOUND_MATLAB := $(ROOT)/results/time-bandwidth-bound-matlab
TBBOUND_PYTHON := $(ROOT)/results/time-bandwidth-bound-python
TBBOUND_OCTAVE := $(ROOT)/results/time-bandwidth-bound-octave
SYNTH_MATLAB := $(ROOT)/results/synth-matlab
SYNTH_PYTHON := $(ROOT)/results/synth-python
SYNTH_OCTAVE := $(ROOT)/results/synth-octave

# --- Paper-specific layer -----------------------------------------------
# Paper analyses and sibling repositories. Paths are relative, so no
# machine is named. Each sync-PAPER target defaults PAPER_ROOT to
# ../paper-QRM or ../paper-xQRM; pass PAPER_ROOT if the path differs.
PAPER_ID := lcss2026
PAPER_FIGURES = $(PAPER_ROOT)/figures
PAPER_ANALYSIS := lipschitz-margin

# xQRM tables, figures and macros: generated into results/paper-xqrm/
# and copied into the paper repository.
XPAPER_ID := xqrm
XPAPER_OUT := $(ROOT)/results/paper-xqrm
REPLAY_PYTHON ?= $(PYTHON)
REPLAY_INPUT := $(ROOT)/results/cnot-python/cnot_evidence_0.999.json
REPLAY_REPORT := $(ROOT)/results/cnot-python/verified_cnot_0.999.json
WITNESS_REPORT := $(ROOT)/results/cnot-python/witness_highprec_0.999.json
# ------------------------------------------------------------------------

# Fail with a usable message if a paper repo is not checked out beside
# this one, rather than a stray `cp` error.
define require_paper
	@test -d "$(1)" || { \
	  echo "ERROR: paper repository not found at $(1)"; \
	  echo "       check it out next to this repository, or pass $(2)=/path/to/paper"; \
	  exit 1; }
endef


# Fail if ENGINE has no implementation; Python is never substituted.
# One shell statement, so it can sit inside a recipe `if`.
define no_peer
{ echo "ERROR: $(1) has no $(ENGINE) implementation."; \
  echo "       Python is the reference; it is not substituted for ENGINE=$(ENGINE)."; \
  exit 2; }
endef

# --- What a result depends on -------------------------------------------
# A stored result depends on its driver, library and controller ensemble.
# A comment-only library edit also recomputes; touch outputs or use make -o.
LIB := $(wildcard $(ROOT)/python/src/qrobustness/*.py)
DATA_3Q := $(wildcard $(ROOT)/data/controllers/problem9_tf15_K32_quasi-newton/*)
DATA_CNOT := $(wildcard $(ROOT)/data/controllers/cnot_tf4_K20_lbfgs/*)
DATA_4Q := $(wildcard $(ROOT)/data/controllers/chain4q_tf24_K96_lbfgs/*)
DEP_3Q := $(LIB) $(DATA_3Q)

R := $(ROOT)/results
MP := $(R)/multiparameter-margin-python
TB := $(R)/time-bandwidth-bound-python
SQ := $(R)/single-qubit-python
CN := $(R)/cnot-python
SC := $(R)/scaling-python
LB := $(R)/lindblad-margin-python
LM := $(R)/lipschitz-margin-python
VF := $(R)/verification-python
SE := $(R)/state-examples-python
AT := $(R)/algorithm-tests-python
BA := $(R)/bracket-audit-python
NM := $(R)/new-methods-python
CB := $(R)/circuit-bound-python
SEV := $(R)/scaling-evidence-python

# Per-experiment file sets, used by the run-* targets.
FILES_qrm_margins := $(LM)/margins_table_0.999.csv $(LM)/focal_tests_0.999.csv \
	$(LM)/correlations_0.999.tex \
	$(LM)/H0_all.png $(LM)/H1_all.png $(LM)/H2_all.png \
	$(LM)/robustness_margins_fid_err.png \
	$(LM)/robustness_margins_sensitivity.png
FILES_qrm_time_bandwidth := $(TB)/kosut_comparison_0.999_angular.csv \
	$(TB)/kosut_comparison_0.999.csv $(TB)/kosut_comparison_0.999_angular_tv.csv
FILES_multiparam := $(MP)/multiparam_0.999.csv $(MP)/multiparam_0.999_angular.csv \
	$(MP)/tv_bracket_0.999.csv $(MP)/joint_gauge_0.999.csv $(MP)/slice_ctrl1_0.999.npz
FILES_kosut := $(TB)/kosut_comparison_0.999_angular.csv $(TB)/validity_0.999.csv \
	$(TB)/validity_witness_0.999.csv $(TB)/fs_validity_0.999.csv \
	$(TB)/budget_sweep_ctrl16_H1.csv $(TB)/berberich_comparison_0.999.csv \
	$(TB)/kosut_comparison_0.999.csv $(TB)/kosut_comparison_0.999_angular_tv.csv \
	$(TB)/validity_0.999_tv.csv
FILES_circuit := $(CB)/circuit_threeq_0.999.csv $(CB)/circuit_cnot_0.999.csv \
	$(CB)/circuit_scaling4q_0.999.csv
# Both ends of the KLR trajectory radius on every comparison ensemble.
FILES_klr_bracket := $(TB)/klr_tv_bracket_single_qubit_0.999.csv \
	$(TB)/klr_tv_bracket_cnot_0.999.csv $(TB)/klr_tv_bracket_duration_0.999.csv \
	$(TB)/klr_tv_bracket_threeq_0.999.csv $(TB)/klr_tv_bracket_scaling4q_0.999.csv
FILES_single_qubit := $(SQ)/single_qubit_0.999.csv
FILES_cnot := $(CN)/cnot_margins_0.999.csv $(CN)/robust_vs_nominal_0.999.csv \
	$(CN)/duration_sweep_0.999.csv $(NM)/new_methods_0.999.csv \
	$(NM)/klr_continuation_0.999.csv
FILES_scaling := $(SC)/scaling4q_margins_0.999.csv
FILES_open := $(LB)/open_margins_0.999.csv $(LB)/open_coherent_0.999.csv \
	$(LB)/open_amp_0.999.csv \
	$(LB)/open_threshold_sweep.csv $(LB)/open_threshold_cohort.csv \
	$(LB)/mixed_ctrl1.npz \
	$(LB)/dnorm_certificates.csv
FILES_verification := $(VF)/verification_0.999.csv
FILES_states := $(SE)/ghz_detuning_0.999.csv $(SE)/tfim_preparation_0.999.csv \
	$(SE)/ghz_dephasing_0.999.csv $(SE)/closed_limit.csv \
	$(SE)/state_variance_0.999.csv
FILES_algorithm := $(AT)/crosstalk_0.999.csv $(AT)/rays_0.999.csv \
	$(BA)/brackets_0.999.csv $(BA)/timing_0.999.csv $(BA)/environment.json
FILES_scaling_evidence := $(SEV)/scaling_evidence.csv $(SEV)/scaling_fits.csv \
	$(SEV)/scaling_evidence_environment.json
# Adversarial trajectory witnesses (upper ends of M_tv) of three ensembles.
# AWP is defined with the enclosure trees below.
FILES_witnesses = $(AWP)/trajectory_witnesses_0.999.csv \
	$(AWP)/trajectory_witnesses_0.999.json

# Interval (Arb) enclosures of reported results, average and worst case
# over inputs, from the floating results above. They also depend on the
# enclosure modules, their script and the library.
CE := $(R)/cnot-enclosed
LE := $(R)/lindblad-margin-enclosed
ME := $(R)/multiparameter-margin-enclosed
NE := $(R)/new-methods-enclosed
CBE := $(R)/circuit-bound-enclosed
SCE := $(R)/scaling-enclosed
SQE := $(R)/single-qubit-enclosed
SEE := $(R)/state-examples-enclosed
AWP := $(R)/adversarial-witnesses-python
AWE := $(R)/adversarial-witnesses-enclosed
ENC := $(LIB) $(ROOT)/scripts/xqrm_enclosures.py $(ROOT)/scripts/xqrm_certify.py
ENC_SURVEYS := $(ENC) $(ROOT)/scripts/certify_surveys.py
ENC_TABLES := $(ENC_SURVEYS) $(ROOT)/scripts/xqrm_certify_tables.py
FILES_certify_replay := $(CN)/verified_cnot_0.999.json \
	$(CN)/cnot_evidence_wc_0.999.json $(CN)/verified_cnot_wc_0.999.json \
	$(CN)/witness_highprec_0.999.json \
	$(R)/paper-xqrm/tables/tab_chord_comparison.tex \
	$(R)/paper-xqrm/tables/tab_chord_comparison_wc.tex \
	$(R)/paper-xqrm/tables/tab_not_reversal.tex
FILES_certify_surveys := $(CE)/duration_sweep_controllers.json \
	$(SQE)/single_qubit_0.999.csv $(SEE)/ghz_detuning_0.999.csv \
	$(CE)/cnot_margins_0.999.csv $(CE)/duration_sweep_0.999.csv \
	$(ME)/rays_0.999.csv $(LE)/open_rates_0.999.csv \
	$(SCE)/scaling4q_margins_0.999.csv
# The certified upper ends of M^K_tv, from the enclosed lower ends and margins.
FILES_klr_upper := $(CE)/klr_tv_upper_cnot_0.999.csv \
	$(CE)/klr_tv_upper_duration_0.999.csv $(ME)/klr_tv_upper_threeq_0.999.csv \
	$(SCE)/klr_tv_upper_scaling4q_0.999.csv $(SQE)/klr_tv_upper_single_qubit_0.999.csv
FILES_certify_tables := $(AWE)/witnesses_0.999.csv \
	$(AWE)/trajectory_witnesses_0.999.csv $(NE)/new_methods_0.999.csv \
	$(CE)/kosut_cnot_0.999.csv $(SEE)/tfim_preparation_0.999.csv \
	$(ME)/multiparam_gauge_0.999.csv \
	$(CE)/cnot_dephasing_worst_0.999.csv $(LE)/open_rates_worst_0.999.csv \
	$(CBE)/circuit_threeq_0.999.csv \
	$(R)/paper-xqrm/tables/tab_circuit_bound.tex $(FILES_klr_upper)
FILES_certify := $(FILES_certify_replay) $(FILES_certify_surveys) \
	$(FILES_certify_tables)

XRUN = PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts
# MATLAB ignores serial-BLAS variables (OMP/MKL threads), so it is limited
# here to one computational thread, like the Python drivers.
# scripts/matlab_batch.sh returns once the statements are done, even if
# MATLAB then crashes or hangs on exit (see there).
MRUN = MATLAB='$(MATLAB)' $(ROOT)/scripts/matlab_batch.sh "maxNumCompThreads(1); addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/examples');
ORUN = $(OCTAVE) --no-gui --eval "addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/examples');

.PHONY: help install test lint lint-python lint-matlab \
	test-lint test-unit test-parity test-synth parity-drivers \
	run run-QRM run-QRM-margins run-QRM-time-bandwidth \
	run-xQRM run-xQRM-multiparam run-xQRM-kosut run-xQRM-single-qubit \
	run-xQRM-cnot run-xQRM-scaling run-xQRM-open run-xQRM-states \
	run-xQRM-algorithm run-xQRM-verification run-xQRM-certify \
	run-xQRM-scaling-evidence run-xQRM-witnesses \
	verify verify-QRM verify-QRM-reproduce verify-QRM-consistency \
	verify-xQRM verify-xQRM-reproduce verify-xQRM-theorems verify-xQRM-synth verify-xQRM-replay \
	sync sync-QRM sync-xQRM \
	clean distclean maintainer-clean

help:
	@echo "Quantum robustness margins."
	@echo ""
	@echo "  make install            Set up the environment (.venv; see PINS)"
	@echo "  make test               Every test: lint, then the unit suite, synthesis"
	@echo "                          smoke and parity against Python for every engine;"
	@echo "                          each stage runs whatever the ones before it did"
	@echo "  make run                Run every experiment of both papers"
	@echo "  make verify             Check stored results from a finished make run:"
	@echo "                          recompute into build/, compare, and check the"
	@echo "                          falsifiable properties. Read-only; writes one"
	@echo "                          report, build/verify/verify.md"
	@echo "  make sync-PAPER         Copy one paper's generated tables, figures and"
	@echo "                          macros into its repository; make sync does both"
	@echo "  make clean | distclean | maintainer-clean"
	@echo ""
	@echo "The parts each of these runs, PAPER = QRM | xQRM:"
	@echo "  test-lint test-unit test-synth test-parity   the stages of test"
	@echo "  lint                    lint-python (ruff) and lint-matlab (miss_hit)"
	@echo "  test-TESTNAME           one file of python/tests or matlab/tests"
	@echo "  run-PAPER, run-PAPER-EXPNAME"
	@echo "    QRM:   margins time-bandwidth"
	@echo "    xQRM:  multiparam kosut single-qubit cnot scaling open states"
	@echo "           algorithm verification scaling-evidence witnesses"
	@echo "           certify (interval enclosures, last; Python only;"
	@echo "           skipped for the peers)"
	@echo "  verify-PAPER, verify-PAPER-ID"
	@echo "    QRM:   reproduce consistency"
	@echo "    xQRM:  reproduce theorems synth replay (replay: the Arb replays and"
	@echo "           comparison tables recomputed and compared byte for byte)"
	@echo "  sync-PAPER copies into PAPER_ROOT (default ../paper-QRM or ../paper-xQRM)"
	@echo ""
	@echo "ENGINE=python (the reference) | matlab | octave selects the"
	@echo "implementation of run and its parts, and restricts test to that engine."
	@echo "A target with no implementation for the chosen ENGINE fails; it never"
	@echo "falls back to Python. The peers skip certify. verify and"
	@echo "sync run in Python only: test-parity compares the peers, and"
	@echo "those peer results are not published."
	@echo ""
	@echo "JOBS=$(JOBS) worker processes for the long drivers (adversarial"
	@echo "sweeps, validity attacks, continuation, circuit bound, bracket audit)"
	@echo "in every engine; MATLAB starts that many -batch sessions. Seeds"
	@echo "depend on the job and stay independent of execution order, so serial"
	@echo "and parallel runs agree byte for byte. CERTIFY_WORKERS=$(CERTIFY_WORKERS)"
	@echo "processes run the Python enclosures."
	@echo ""
	@echo "Results are stored files with prerequisites, so run recomputes only"
	@echo "what is missing or older than its driver, the library or the input"
	@echo "ensemble. maintainer-clean removes every generated result, so the next"
	@echo "run starts from nothing; the frozen ensembles in data/ are kept."

install: $(VENV)/bin/python $(VENV)/.extras

# Pinned set used for the published results; other versions move the
# open-system results. PINS= installs unpinned.
PINS ?= -r $(ROOT)/python/requirements-repro.txt

$(VENV)/bin/python:
	python3 -m venv $(VENV)
	$(PIP) install -U pip
	$(PIP) install $(PINS)
	$(PIP) install -e "$(ROOT)/python/[dev]"

# Plotting and verified (python-flint, mpmath) extras, stamped so parallel
# recipes do not run pip concurrently. The verified extra puts interval
# enclosures in run and verify.
$(VENV)/.extras: $(VENV)/bin/python $(ROOT)/python/pyproject.toml
	$(PIP) install -q -e "$(ROOT)/python/[plot,verified]"
	@touch $@

clean:
	rm -rf $(BUILD)

distclean: clean
	rm -rf $(VENV)

# Removes results/ (rebuilt by make run). After a rebuild, `git status`
# shows changed results. data/ (the inputs) is kept.
maintainer-clean: distclean
	rm -rf $(R)

$(DRIVER_FLAGS): $(ROOT)/scripts/_invocations.py $(ROOT)/scripts/_drivers.py | install
	@mkdir -p $(dir $@)
	@PYTHONPATH=$(ROOT)/python/src $(PYTHON) $< --make > $@.tmp && mv $@.tmp $@

# --- Tests ---------------------------------------------------------------

# ruff on Python and miss_hit on MATLAB, as in CI. Neither needs an engine
# or a MATLAB licence.
lint: lint-python lint-matlab

lint-python: install
	$(VENV)/bin/ruff check $(ROOT)/python/ $(ROOT)/scripts/
	$(VENV)/bin/ruff format --check $(ROOT)/python/ $(ROOT)/scripts/

# miss_hit on matlab/, configured by matlab/miss_hit.cfg.
lint-matlab: install
	$(VENV)/bin/mh_lint $(ROOT)/matlab/
	$(VENV)/bin/mh_metric $(ROOT)/matlab/
	$(VENV)/bin/mh_style $(ROOT)/matlab/

# Every test: lint, unit suite, synthesis smoke and parity against Python,
# for every engine (or only ENGINE). scripts/_test_suite.py runs every
# stage regardless of failures and tallies each engine.
TEST_ENGINES := $(if $(filter command line environment,$(origin ENGINE)),$(ENGINE),$(ENGINES))

test: install
	@rc=0; for e in $(TEST_ENGINES); do \
	  $(PYTHON) $(ROOT)/scripts/_test_suite.py --engine $$e || rc=1; \
	done; exit $$rc

# Stages, individually runnable. test-lint is all of `make lint` for any ENGINE.
test-lint: lint

test-unit: install
	@if test "$(ENGINE)" = python; then $(PYTEST) -q $(ROOT)/python/tests; \
	elif test "$(ENGINE)" = matlab; then \
	  $(MATLAB) -batch "addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/tests'); run_all_tests"; \
	else \
	  $(OCTAVE) --no-gui --eval "addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/tests'); run_all_tests"; \
	fi

# Compares ENGINE committed tables with Python (the reference); no-op for
# ENGINE=python. Also runs the Python consistency test of live Python
# against the peer committed margins table.
test-parity: install
	@if test "$(ENGINE)" = python; then \
	  echo "test-parity: ENGINE=python is the reference; nothing to compare."; \
	  echo "  Use ENGINE=matlab or ENGINE=octave to check an engine against it."; \
	else \
	  set -e; \
	  $(PYTEST) -q $(ROOT)/python/tests/test_consistency.py; \
	  if test "$(ENGINE)" = matlab; then \
	    $(MATLAB) -batch "addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/tests'); test_consistency_matlab"; \
	  else \
	    $(OCTAVE) --no-gui --eval "addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/tests'); test_consistency_matlab"; \
	  fi; \
	  $(PYTHON) $(ROOT)/scripts/compare_margins_full.py --a $(ENGINE) --b python; \
	  PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/compare_time_bandwidth_bound.py \
	    --a $(ROOT)/results/time-bandwidth-bound-$(ENGINE)/kosut_comparison_0.999.csv \
	    --b $(TBBOUND_PYTHON)/kosut_comparison_0.999.csv \
	    --label-a $(ENGINE) --label-b python; \
	  PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/compare_time_bandwidth_bound.py \
	    --a $(ROOT)/results/time-bandwidth-bound-$(ENGINE)/kosut_comparison_0.999_angular.csv \
	    --b $(TBBOUND_PYTHON)/kosut_comparison_0.999_angular.csv \
	    --label-a $(ENGINE) --label-b python; \
	  PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/compare_time_bandwidth_bound.py \
	    --a $(ROOT)/results/time-bandwidth-bound-$(ENGINE)/kosut_comparison_0.999_angular_tv.csv \
	    --b $(TBBOUND_PYTHON)/kosut_comparison_0.999_angular_tv.csv \
	    --label-a $(ENGINE) --label-b python; \
	  PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/compare_open_state_tables.py \
	    --engine $(ENGINE); \
	  $(PYTHON) $(ROOT)/scripts/compare_adversarial_witnesses.py --engine $(ENGINE); \
	  $(PYTHON) $(ROOT)/scripts/compare_time_bandwidth_tables.py --engine $(ENGINE); \
	  $(MAKE) --no-print-directory parity-drivers; \
	fi

# Part of test-parity: reduced multiparameter, algorithm, verification,
# r_FS validity, new-methods and robust-versus-nominal peer runs under
# build/, compared with committed Python tables by
# scripts/compare_driver_tables.py. Berberich (full, a minute) and the
# circuit bound (first two threeq and CNOT controllers; a four-qubit
# controller takes 6 to 10 minutes) use
# scripts/compare_time_bandwidth_tables.py. A reduced run (first
# controllers, or two synthesised controllers per family) is a row-for-row
# prefix of the full computation, compared with matching Python rows.
# Joint gauge, slice scan and ray checks run in full. The
# robust-versus-nominal peer certifies committed-evidence controllers
# ('controls'). Robust GRAPE stops at its iteration limit on a
# rounding-steered path, so only nominal controllers are reproducible.
# About half an hour in Octave. Full peer runs (run-xQRM-* ENGINE=octave)
# take hours.
PARITY_DRIVERS = $(BUILD)/parity-drivers-$(ENGINE)
parity-drivers: install
	@if test "$(ENGINE)" = python; then \
	  echo "parity-drivers: ENGINE=python is the reference; nothing to compare."; exit 0; fi; \
	set -e; d=$(PARITY_DRIVERS); e=$(ENGINE); \
	peer() { if test "$$e" = matlab; then $(SERIAL_BLAS) $(MRUN) $$1"; \
	  else $(SERIAL_BLAS) $(ORUN) $$1;"; fi; }; \
	peer "run_multiparameter_case_study('out','$$d/multiparameter-margin-$$e','controllers',2,'adversary',2)"; \
	peer "run_multiparameter_case_study('out','$$d/multiparameter-margin-$$e','controllers',2,'step','angular')"; \
	peer "run_joint_gauge('out','$$d/multiparameter-margin-$$e')"; \
	peer "run_slice_scan('out','$$d/multiparameter-margin-$$e')"; \
	peer "run_algorithm_tests('out','$$d/algorithm-tests-$$e','controllers',2)"; \
	peer "run_bracket_audit('out','$$d/bracket-audit-$$e','first',1)"; \
	peer "run_theorem_verification('out','$$d/verification-$$e','first',2)"; \
	peer "run_fs_validity('out','$$d/time-bandwidth-bound-$$e','first',1,'structures',{'H0'})"; \
	peer "run_new_methods_example('out','$$d/new-methods-$$e','controllers',2,'input_controllers',2)"; \
	peer "run_robust_vs_nominal('out','$$d/cnot-$$e','n_each',2,'adversary',true,'evidence',true,'controls','$(CN)/cnot_evidence_0.999.json')"; \
	peer "run_berberich_comparison('out','$$d/time-bandwidth-bound-$$e')"; \
	peer "run_circuit_comparison('out','$$d/circuit-bound-$$e','controllers',2,'ensembles',{'threeq','cnot'})"; \
	peer "run_klr_trajectory_bracket('out','$$d/time-bandwidth-bound-$$e','limit',2)"; \
	$(PYTHON) $(ROOT)/scripts/compare_driver_tables.py --engine $$e --peer-root $$d; \
	$(PYTHON) $(ROOT)/scripts/compare_time_bandwidth_tables.py --engine $$e --peer-root $$d \
	  --out $(BUILD)/$${e}_python_parity_drivers_tb_compare.txt \
	  --files berberich_comparison_0.999.csv circuit_threeq_0.999.csv circuit_cnot_0.999.csv \
	  klr_tv_bracket_single_qubit_0.999.csv klr_tv_bracket_cnot_0.999.csv \
	  klr_tv_bracket_duration_0.999.csv klr_tv_bracket_threeq_0.999.csv \
	  klr_tv_bracket_scaling4q_0.999.csv

# Smoke test of controller synthesis; writes only to build/.
test-synth: install
	@if test "$(ENGINE)" = python; then \
	  PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/run_synthesize_controllers.py \
	    --n-opt 2 --maxiter 30 --out $(BUILD)/synth-smoke-python; \
	elif test "$(ENGINE)" = matlab; then \
	  $(MATLAB) -batch "addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/examples'); run_synthesize_controllers('n_opt',2,'maxiter',30,'out','$(BUILD)/synth-smoke-matlab')"; \
	else \
	  $(OCTAVE) --no-gui --eval "addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/examples'); run_synthesize_controllers('n_opt',2,'maxiter',30,'out','$(BUILD)/synth-smoke-octave');"; \
	fi

# One test file, test_<TESTNAME> for ENGINE; a missing file is an error.
test-%: install
	@if test "$(ENGINE)" = python; then \
	  f=$(ROOT)/python/tests/test_$*.py; \
	  test -f $$f || { echo "ERROR: no python test named '$*' ($$f)"; exit 2; }; \
	  $(PYTEST) -q $$f; \
	else \
	  f=$(ROOT)/matlab/tests/test_$*.m; \
	  test -f $$f || { echo "ERROR: no $(ENGINE) test named '$*' ($$f)"; exit 2; }; \
	  if test "$(ENGINE)" = matlab; then \
	    $(MATLAB) -batch "addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/tests'); test_$*"; \
	  else \
	    $(OCTAVE) --no-gui --eval "addpath('$(ROOT)/matlab'); addpath('$(ROOT)/matlab/tests'); test_$*"; \
	  fi; \
	fi

# --- Stored results: what makes each file -------------------------------
# File rules: `make run` recomputes only missing or out-of-date files.
# Grouped targets (&:) where one driver writes several files.

$(MP)/multiparam_0.999.csv $(MP)/tv_bracket_0.999.csv &: \
		$(ROOT)/scripts/run_multiparameter_case_study.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_multiparameter_case_study.py \
		$(FLAGS_run_multiparameter_case_study)

$(MP)/multiparam_0.999_angular.csv: \
		$(ROOT)/scripts/run_multiparameter_case_study.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_multiparameter_case_study.py \
		$(FLAGS_run_multiparameter_case_study_1)

$(MP)/joint_gauge_0.999.csv: $(ROOT)/scripts/run_joint_gauge.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_joint_gauge.py

# Reads the Lipschitz-stepped table.
$(MP)/slice_ctrl1_0.999.npz: $(ROOT)/scripts/run_slice_scan.py \
		$(MP)/multiparam_0.999.csv $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_slice_scan.py

# One run writes all eight files (tables, correlations, five figures).
# Not pinned to one BLAS thread: committed results were unpinned, and
# pinning changes their last bits.
$(FILES_qrm_margins) &: \
		$(ROOT)/scripts/run_lipschitz_margin_case_study.py $(DEP_3Q) | install
	$(XRUN)/run_lipschitz_margin_case_study.py \
		$(FLAGS_run_lipschitz_margin_case_study)

$(TB)/kosut_comparison_0.999_angular.csv $(TB)/kosut_comparison_0.999.csv \
$(TB)/kosut_comparison_0.999_angular_tv.csv &: \
		$(ROOT)/scripts/run_time_bandwidth_bound_comparison.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_time_bandwidth_bound_comparison.py \
		$(FLAGS_run_time_bandwidth_bound_comparison)
	$(SERIAL_BLAS) $(XRUN)/run_time_bandwidth_bound_comparison.py \
		$(FLAGS_run_time_bandwidth_bound_comparison_1)
	$(SERIAL_BLAS) $(XRUN)/run_time_bandwidth_bound_comparison.py \
		$(FLAGS_run_time_bandwidth_bound_comparison_2)

$(TB)/validity_0.999.csv $(TB)/validity_witness_0.999.csv \
$(TB)/validity_0.999_tv.csv &: \
		$(ROOT)/scripts/run_kosut_validity.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_kosut_validity.py $(FLAGS_run_kosut_validity) \
		--jobs $(JOBS)
	$(SERIAL_BLAS) $(XRUN)/run_kosut_validity.py $(FLAGS_run_kosut_validity_1) \
		--jobs $(JOBS)

$(TB)/fs_validity_0.999.csv: $(ROOT)/scripts/run_fs_validity.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_fs_validity.py --jobs $(JOBS)

$(TB)/budget_sweep_ctrl16_H1.csv: $(ROOT)/scripts/run_budget_sweep.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_budget_sweep.py

$(TB)/berberich_comparison_0.999.csv: \
		$(ROOT)/scripts/run_berberich_comparison.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_berberich_comparison.py

# One driver writes KLR trajectory brackets of all five ensembles.
# Duration-sweep controllers come from the enclosure tree.
$(FILES_klr_bracket) &: $(ROOT)/scripts/run_klr_trajectory_bracket.py $(DEP_3Q) \
		$(DATA_CNOT) $(DATA_4Q) $(R)/cnot-enclosed/duration_sweep_controllers.json | install
	$(SERIAL_BLAS) $(XRUN)/run_klr_trajectory_bracket.py --jobs $(JOBS)

# One driver writes the three circuit-bound files (all three ensembles).
$(CB)/circuit_threeq_0.999.csv $(CB)/circuit_cnot_0.999.csv \
$(CB)/circuit_scaling4q_0.999.csv &: $(ROOT)/scripts/run_circuit_comparison.py \
		$(LIB) $(DATA_3Q) $(DATA_CNOT) $(DATA_4Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_circuit_comparison.py --jobs $(JOBS)

$(SQ)/single_qubit_0.999.csv: $(ROOT)/scripts/run_single_qubit_example.py $(LIB) | install
	$(SERIAL_BLAS) $(XRUN)/run_single_qubit_example.py

# Algorithm tests and bracket accuracy/cost audit. Audit timing columns
# vary between runs; check_reproducible exempts only them.
$(AT)/crosstalk_0.999.csv $(AT)/rays_0.999.csv &: \
		$(ROOT)/scripts/run_algorithm_tests.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_algorithm_tests.py

$(BA)/brackets_0.999.csv $(BA)/timing_0.999.csv $(BA)/environment.json &: \
		$(ROOT)/scripts/run_bracket_audit.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_bracket_audit.py --jobs $(JOBS)

# One driver writes all five state-example files.
$(FILES_states) &: $(ROOT)/scripts/run_state_examples.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_state_examples.py

$(CN)/cnot_margins_0.999.csv: $(ROOT)/scripts/run_cnot_case_study.py \
		$(LIB) $(DATA_CNOT) | install
	$(SERIAL_BLAS) $(XRUN)/run_cnot_case_study.py

$(CN)/robust_vs_nominal_0.999.csv $(CN)/cnot_evidence_0.999.json &: \
		$(ROOT)/scripts/run_robust_vs_nominal.py \
		$(LIB) $(DATA_CNOT) | install
	$(SERIAL_BLAS) $(XRUN)/run_robust_vs_nominal.py $(FLAGS_run_robust_vs_nominal)

$(CN)/duration_sweep_0.999.csv: $(ROOT)/scripts/run_duration_sweep.py \
		$(LIB) $(DATA_CNOT) | install
	$(SERIAL_BLAS) $(XRUN)/run_duration_sweep.py

# One driver writes both new-method files.
$(NM)/new_methods_0.999.csv $(NM)/input_gauge_0.999.csv &: \
		$(ROOT)/scripts/run_new_methods_example.py $(LIB) $(DATA_CNOT) | install
	$(SERIAL_BLAS) $(XRUN)/run_new_methods_example.py

# Static continuation with the KLR radius against the paper rules.
# Wall-time columns vary between runs; check_reproducible exempts them.
$(NM)/klr_continuation_0.999.csv: $(ROOT)/scripts/run_klr_continuation.py \
		$(LIB) $(DATA_CNOT) | install
	$(SERIAL_BLAS) $(XRUN)/run_klr_continuation.py --jobs $(JOBS)

$(SC)/scaling4q_margins_0.999.csv: $(ROOT)/scripts/run_scaling_example.py \
		$(LIB) $(DATA_4Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_scaling_example.py

# Gauge cost against qubit count, from Pauli coefficients and dense
# matrices (no controller data). t_* columns are wall times;
# check_reproducible exempts them.
$(FILES_scaling_evidence) &: $(ROOT)/scripts/run_scaling_evidence.py $(LIB) | install
	$(SERIAL_BLAS) $(XRUN)/run_scaling_evidence.py

$(LB)/open_margins_0.999.csv $(LB)/open_coherent_0.999.csv &: \
		$(ROOT)/scripts/run_open_system_case_study.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_open_system_case_study.py

$(LB)/open_amp_0.999.csv: $(ROOT)/scripts/run_open_amplitude_damping.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_open_amplitude_damping.py

# The sweep and the cohort it was computed over.
$(LB)/open_threshold_sweep.csv $(LB)/open_threshold_cohort.csv &: \
		$(ROOT)/scripts/run_open_threshold_sweep.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_open_threshold_sweep.py

$(LB)/mixed_ctrl1.npz: $(ROOT)/scripts/run_mixed_example.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_mixed_example.py

$(LB)/dnorm_certificates.csv: $(ROOT)/scripts/run_dnorm_certificates.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_dnorm_certificates.py

$(VF)/verification_0.999.csv: $(ROOT)/scripts/run_theorem_verification.py $(DEP_3Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_theorem_verification.py

# Non-Python engines write their own result trees, compared by test-parity.

run-QRM-margins: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_qrm_margins); \
	elif test "$(ENGINE)" = matlab; then \
	  $(MRUN) run_lipschitz_margin_case_study('results_id','lipschitz-margin-matlab')"; \
	else \
	  $(ORUN) run_lipschitz_margin_case_study('results_id','lipschitz-margin-octave');"; \
	fi

# Angular absorption writes *_angular.csv, additive the plain name, and
# *_angular_tv.csv the time-varying run. Every engine runs all three.
run-QRM-time-bandwidth: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_qrm_time_bandwidth); \
	elif test "$(ENGINE)" = matlab; then \
	  $(MRUN) run_time_bandwidth_bound_comparison('publish_dir','$(TBBOUND_MATLAB)'$(MFLAGS_run_time_bandwidth_bound_comparison))"; \
	  $(MRUN) run_time_bandwidth_bound_comparison('publish_dir','$(TBBOUND_MATLAB)'$(MFLAGS_run_time_bandwidth_bound_comparison_1))"; \
	  $(MRUN) run_time_bandwidth_bound_comparison('publish_dir','$(TBBOUND_MATLAB)'$(MFLAGS_run_time_bandwidth_bound_comparison_2))"; \
	else \
	  $(ORUN) run_time_bandwidth_bound_comparison('publish_dir','$(TBBOUND_OCTAVE)'$(MFLAGS_run_time_bandwidth_bound_comparison))"; \
	  $(ORUN) run_time_bandwidth_bound_comparison('publish_dir','$(TBBOUND_OCTAVE)'$(MFLAGS_run_time_bandwidth_bound_comparison_1))"; \
	  $(ORUN) run_time_bandwidth_bound_comparison('publish_dir','$(TBBOUND_OCTAVE)'$(MFLAGS_run_time_bandwidth_bound_comparison_2))"; \
	fi

run-QRM: run-QRM-margins run-QRM-time-bandwidth

# --- Results: run-xQRM -------------------------------------------------
# multiparam_<FT>.csv (--step lipschitz) and multiparam_<FT>_angular.csv
# (--step angular); the paper uses both. Peers run the same two case-study
# invocations (MFLAGS_*), then joint gauge and the slice scan of the
# Lipschitz-stepped table.
run-xQRM-multiparam: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_multiparam); \
	elif test "$(ENGINE)" = matlab; then \
	  $(SERIAL_BLAS) $(MRUN) run_multiparameter_case_study('out','$(R)/multiparameter-margin-matlab'$(MFLAGS_run_multiparameter_case_study))" && \
	  $(SERIAL_BLAS) $(MRUN) run_multiparameter_case_study('out','$(R)/multiparameter-margin-matlab'$(MFLAGS_run_multiparameter_case_study_1))" && \
	  $(SERIAL_BLAS) $(MRUN) run_joint_gauge('out','$(R)/multiparameter-margin-matlab')" && \
	  $(SERIAL_BLAS) $(MRUN) run_slice_scan('out','$(R)/multiparameter-margin-matlab')"; \
	else \
	  $(SERIAL_BLAS) $(ORUN) run_multiparameter_case_study('out','$(R)/multiparameter-margin-octave'$(MFLAGS_run_multiparameter_case_study));" && \
	  $(SERIAL_BLAS) $(ORUN) run_multiparameter_case_study('out','$(R)/multiparameter-margin-octave'$(MFLAGS_run_multiparameter_case_study_1));" && \
	  $(SERIAL_BLAS) $(ORUN) run_joint_gauge('out','$(R)/multiparameter-margin-octave');" && \
	  $(SERIAL_BLAS) $(ORUN) run_slice_scan('out','$(R)/multiparameter-margin-octave');"; \
	fi

# Every open-system driver has a peer. MATLAB and Octave have no SDP
# solver. Peers of run_dnorm_certificates and run_mixed_example compute
# the verified solver-free bound and closed forms. test-parity compares
# those with Python --solver free and --dnorm closed.
run-xQRM-open: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_open); \
	elif test "$(ENGINE)" = matlab; then \
	  $(SERIAL_BLAS) $(MRUN) run_open_system_case_study('out','$(R)/lindblad-margin-matlab')" && \
	  $(SERIAL_BLAS) $(MRUN) run_open_amplitude_damping('out','$(R)/lindblad-margin-matlab')" && \
	  $(SERIAL_BLAS) $(MRUN) run_open_threshold_sweep('out','$(R)/lindblad-margin-matlab')" && \
	  $(SERIAL_BLAS) $(MRUN) run_mixed_example('out','$(R)/lindblad-margin-matlab')" && \
	  $(SERIAL_BLAS) $(MRUN) run_dnorm_certificates('out','$(R)/lindblad-margin-matlab')"; \
	else \
	  $(SERIAL_BLAS) $(ORUN) run_open_system_case_study('out','$(R)/lindblad-margin-octave');" && \
	  $(SERIAL_BLAS) $(ORUN) run_open_amplitude_damping('out','$(R)/lindblad-margin-octave');" && \
	  $(SERIAL_BLAS) $(ORUN) run_open_threshold_sweep('out','$(R)/lindblad-margin-octave');" && \
	  $(SERIAL_BLAS) $(ORUN) run_mixed_example('out','$(R)/lindblad-margin-octave');" && \
	  $(SERIAL_BLAS) $(ORUN) run_dnorm_certificates('out','$(R)/lindblad-margin-octave');"; \
	fi

# Time-bandwidth peers. test-parity compares their trees with Python
# (scripts/compare_time_bandwidth_tables.py). Peers read frozen ensembles
# (synthesis is Python only). Duration sweep controllers come from
# results/cnot-enclosed/duration_sweep_controllers.json. Both peers run
# the two adversarial validity attacks, the r_FS validity, KLR
# continuation, circuit bound and bracket audit. Each of those takes
# hours in one process; they run as JOBS processes on interleaved
# controllers ('part'), then merge in controller order ('merge_from').
# Parts and merge use the same driver code in either engine. MATLAB
# starts JOBS -batch sessions together, each with one computational
# thread.
#
# MATLAB R2026a sessions die at random in its own services (crash dumps
# show libc aborts in the ServiceHost agent and the path observer), some
# with no dump. A part counts as done only if its command succeeded
# (for MATLAB: scripts/matlab_batch.sh saw the statements finish). Its
# directory is emptied before each attempt, failed parts run again up
# to PEER_TRIES times in all, and the merge runs only when every part
# is done. A MATLAB part logs to part<k>.try<t>.log beside its
# directory, crash reports included.
PEER_PARTS = $(BUILD)/peer-parts-$(ENGINE)
PEER_TRIES ?= 3
# Peer engine command: MRUN or ORUN.
PRUN = $(if $(filter matlab,$(ENGINE)),$(MRUN),$(ORUN))
# $(call peer_parts,driver,extra name/value pairs,output directory)
define peer_parts
n=$(JOBS); p=$(PEER_PARTS)/$(1)$(4); dirs=""; todo=""; \
for k in $$(seq 1 $$n); do dirs="$$dirs,'$$p/part$$k'"; todo="$$todo $$k"; done; \
for t in $$(seq 1 $(PEER_TRIES)); do \
  for k in $$todo; do \
    d=$$p/part$$k; rm -rf "$$d" && mkdir -p "$$d" || exit 1; \
    { MATLAB_BATCH_LOG=$$d.try$$t.log $(SERIAL_BLAS) $(PRUN) $(1)('part',[$$k $$n],'out','$$d'$(2));" && \
      touch "$$d/.done"; } & \
  done; wait; \
  left=""; for k in $$todo; do test -e "$$p/part$$k/.done" || left="$$left $$k"; done; \
  todo=$$left; test -z "$$todo" && break; \
  echo "peer_parts $(1)$(4): try $$t of $(PEER_TRIES), parts$$todo failed" >&2; \
done; \
test -z "$$todo" || exit 1; \
$(PRUN) $(1)('out','$(3)','merge_from',{$${dirs#,}}$(2));"
endef

run-xQRM-kosut: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_kosut) $(FILES_circuit) $(FILES_klr_bracket); \
	elif test "$(ENGINE)" = matlab; then \
	  { $(call peer_parts,run_kosut_validity,$(MFLAGS_run_kosut_validity),$(R)/time-bandwidth-bound-matlab,_const); } && \
	  { $(call peer_parts,run_kosut_validity,$(MFLAGS_run_kosut_validity_1),$(R)/time-bandwidth-bound-matlab,_tv); } && \
	  $(SERIAL_BLAS) $(MRUN) run_budget_sweep('out','$(R)/time-bandwidth-bound-matlab')" && \
	  { $(call peer_parts,run_fs_validity,,$(R)/time-bandwidth-bound-matlab,_fs); } && \
	  $(SERIAL_BLAS) $(MRUN) run_berberich_comparison('out','$(R)/time-bandwidth-bound-matlab')" && \
	  { $(call peer_parts,run_circuit_comparison,,$(R)/circuit-bound-matlab,); } && \
	  $(SERIAL_BLAS) $(MRUN) run_klr_trajectory_bracket('out','$(R)/time-bandwidth-bound-matlab')"; \
	else \
	  { $(call peer_parts,run_kosut_validity,$(MFLAGS_run_kosut_validity),$(R)/time-bandwidth-bound-octave,_const); } && \
	  { $(call peer_parts,run_kosut_validity,$(MFLAGS_run_kosut_validity_1),$(R)/time-bandwidth-bound-octave,_tv); } && \
	  $(SERIAL_BLAS) $(ORUN) run_budget_sweep('out','$(R)/time-bandwidth-bound-octave');" && \
	  { $(call peer_parts,run_fs_validity,,$(R)/time-bandwidth-bound-octave,_fs); } && \
	  $(SERIAL_BLAS) $(ORUN) run_berberich_comparison('out','$(R)/time-bandwidth-bound-octave');" && \
	  { $(call peer_parts,run_circuit_comparison,,$(R)/circuit-bound-octave,); } && \
	  $(SERIAL_BLAS) $(ORUN) run_klr_trajectory_bracket('out','$(R)/time-bandwidth-bound-octave');"; \
	fi

run-xQRM-single-qubit: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_single_qubit); \
	elif test "$(ENGINE)" = matlab; then \
	  $(SERIAL_BLAS) $(MRUN) run_single_qubit_example('out','$(R)/single-qubit-matlab')"; \
	else \
	  $(SERIAL_BLAS) $(ORUN) run_single_qubit_example('out','$(R)/single-qubit-octave');"; \
	fi

run-xQRM-cnot: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_cnot); \
	elif test "$(ENGINE)" = matlab; then \
	  $(SERIAL_BLAS) $(MRUN) run_cnot_case_study('out','$(R)/cnot-matlab')" && \
	  $(SERIAL_BLAS) $(MRUN) run_duration_sweep('out','$(R)/cnot-matlab')" && \
	  $(SERIAL_BLAS) $(MRUN) run_robust_vs_nominal('out','$(R)/cnot-matlab'$(MFLAGS_run_robust_vs_nominal))" && \
	  $(SERIAL_BLAS) $(MRUN) run_new_methods_example('out','$(R)/new-methods-matlab')" && \
	  { $(call peer_parts,run_klr_continuation,,$(R)/new-methods-matlab,); }; \
	else \
	  $(SERIAL_BLAS) $(ORUN) run_cnot_case_study('out','$(R)/cnot-octave');" && \
	  $(SERIAL_BLAS) $(ORUN) run_duration_sweep('out','$(R)/cnot-octave');" && \
	  $(SERIAL_BLAS) $(ORUN) run_robust_vs_nominal('out','$(R)/cnot-octave'$(MFLAGS_run_robust_vs_nominal));" && \
	  $(SERIAL_BLAS) $(ORUN) run_new_methods_example('out','$(R)/new-methods-octave');" && \
	  { $(call peer_parts,run_klr_continuation,,$(R)/new-methods-octave,); }; \
	fi

run-xQRM-scaling: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_scaling); \
	elif test "$(ENGINE)" = matlab; then \
	  $(SERIAL_BLAS) $(MRUN) run_scaling_example('out','$(R)/scaling-matlab')"; \
	else \
	  $(SERIAL_BLAS) $(ORUN) run_scaling_example('out','$(R)/scaling-octave');"; \
	fi

# Bracket-audit t_* columns and environment.json describe the engine and
# machine; test-parity compares every other column. The peers run the
# audit as JOBS processes, merge those parts, then time serially.
run-xQRM-algorithm: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_algorithm); \
	elif test "$(ENGINE)" = matlab; then \
	  $(SERIAL_BLAS) $(MRUN) run_algorithm_tests('out','$(R)/algorithm-tests-matlab')" && \
	  { $(call peer_parts,run_bracket_audit,,$(R)/bracket-audit-matlab,); }; \
	else \
	  $(SERIAL_BLAS) $(ORUN) run_algorithm_tests('out','$(R)/algorithm-tests-octave');" && \
	  { $(call peer_parts,run_bracket_audit,,$(R)/bracket-audit-octave,); }; \
	fi

# The peers leave the SDP columns of closed_limit.csv empty (no SDP solver).
run-xQRM-states: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_states); \
	elif test "$(ENGINE)" = matlab; then \
	  $(SERIAL_BLAS) $(MRUN) run_state_examples('out','$(R)/state-examples-matlab')"; \
	else \
	  $(SERIAL_BLAS) $(ORUN) run_state_examples('out','$(R)/state-examples-octave');"; \
	fi

# The peer errors, as the Python driver exits 1, when a check fails.
run-xQRM-verification: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_verification); \
	elif test "$(ENGINE)" = matlab; then \
	  $(SERIAL_BLAS) $(MRUN) run_theorem_verification('out','$(R)/verification-matlab')"; \
	else \
	  $(SERIAL_BLAS) $(ORUN) run_theorem_verification('out','$(R)/verification-octave');"; \
	fi

# Peers write their own trees; python/tests/test_scaling_evidence_parity.py
# compares them with Python, except t_* wall times.
run-xQRM-scaling-evidence: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_scaling_evidence); \
	elif test "$(ENGINE)" = matlab; then \
	  $(SERIAL_BLAS) $(MRUN) run_scaling_evidence('out','$(R)/scaling-evidence-matlab')"; \
	else \
	  $(SERIAL_BLAS) $(ORUN) run_scaling_evidence('out','$(R)/scaling-evidence-octave');"; \
	fi

# Peers write results/adversarial-witnesses-<engine>/, compared with Python
# by test-parity (scripts/compare_adversarial_witnesses.py). Both engines
# run JOBS processes on interleaved search parts and merge them; MATLAB
# therefore runs without the Parallel Computing Toolbox.
run-xQRM-witnesses: install
	@if test "$(ENGINE)" = python; then $(MAKE) $(FILES_witnesses); \
	else \
	  n=$(JOBS); for k in $$(seq 1 $$n); do \
	    $(SERIAL_BLAS) $(PRUN) run_adversarial_witnesses('part',[$$k $$n]);" & \
	  done; wait; \
	  $(PRUN) run_adversarial_witnesses('merge',$$n);"; \
	fi

# Sequential, so the results tree is complete at the end.
# Interval (Arb) enclosures of every reported result (FILES_certify):
# CNOT replays and witness checks, chord and NOT-pulse comparisons,
# enclosed surveys, comparisons and tables. From scratch this takes
# several hours on CERTIFY_WORKERS processes. Open-system and four-qubit
# runs dominate.
CERTIFY_WORKERS ?= 40
CW = --workers $(CERTIFY_WORKERS)
# The enclosures certify the Python results. The peers have no interval
# arithmetic, and test-parity compares their floating-point tables, so
# this step is skipped for them and the peer run still completes.
run-xQRM-certify: install
	@if test "$(ENGINE)" != python; then \
	  echo "run-xQRM-certify: Arb enclosures certify the Python results;"; \
	  echo "  skipped for ENGINE=$(ENGINE); test-parity compares floating-point tables."; \
	else $(MAKE) $(FILES_certify); fi

run-xQRM:
	$(MAKE) run-xQRM-multiparam
	$(MAKE) run-xQRM-kosut
	$(MAKE) run-xQRM-single-qubit
	$(MAKE) run-xQRM-cnot
	$(MAKE) run-xQRM-scaling
	$(MAKE) run-xQRM-open
	$(MAKE) run-xQRM-states
	$(MAKE) run-xQRM-algorithm
	$(MAKE) run-xQRM-verification
	$(MAKE) run-xQRM-scaling-evidence
	$(MAKE) run-xQRM-witnesses
	$(MAKE) run-xQRM-certify

run: run-QRM run-xQRM

# --- Publication ---------------------------------------------------------
# Copies one paper's generated artefacts into its repository. Python only.

sync-QRM: PAPER_ROOT ?= ../paper-QRM
sync-QRM:
	$(call require_paper,$(PAPER_ROOT),PAPER_ROOT)
	mkdir -p $(PAPER_FIGURES)
	mkdir -p $(PAPER_ROOT)/tables
	cp -f $(LIPSCHITZ_PYTHON)/H0_all.png $(PAPER_FIGURES)/
	cp -f $(LIPSCHITZ_PYTHON)/H1_all.png $(PAPER_FIGURES)/
	cp -f $(LIPSCHITZ_PYTHON)/H2_all.png $(PAPER_FIGURES)/
	cp -f $(LIPSCHITZ_PYTHON)/robustness_margins_fid_err.png $(PAPER_FIGURES)/
	cp -f $(LIPSCHITZ_PYTHON)/robustness_margins_sensitivity.png $(PAPER_FIGURES)/
	cp -f $(LIPSCHITZ_PYTHON)/correlations_0.999.tex $(PAPER_ROOT)/tables/
	cp -f $(LIPSCHITZ_PYTHON)/margin_audit_0.999.tex $(PAPER_ROOT)/tables/
	@echo "Published paper-QRM figures and table from $(LIPSCHITZ_PYTHON) into $(PAPER_ROOT)"

sync: sync-QRM sync-xQRM

# Generate tables, figures and macros from results/ into
# results/paper-xqrm/ and copy them. A missing input is an error.
sync-xQRM: PAPER_ROOT ?= ../paper-xQRM
sync-xQRM: install
	$(call require_paper,$(PAPER_ROOT),PAPER_ROOT)
	PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/gen_paper_xqrm_tables.py
	PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/gen_paper_xqrm_figures.py
	PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/gen_paper_xqrm_macros.py
	$(PYTHON) $(ROOT)/scripts/export_xqrm_replay.py "$(REPLAY_REPORT)" \
		--tex "$(XPAPER_OUT)/tables/tab_verified_reversals.tex"
	$(PYTHON) $(ROOT)/scripts/export_xqrm_replay.py \
		"$(ROOT)/results/cnot-python/verified_cnot_wc_0.999.json" \
		--tex "$(XPAPER_OUT)/tables/tab_verified_reversals_wc.tex" \
		--label tab:reversal-verified-wc
	@mkdir -p $(PAPER_ROOT)/tables $(PAPER_ROOT)/figures
	cp -f $(XPAPER_OUT)/tables/*.tex $(PAPER_ROOT)/tables/
	cp -f $(XPAPER_OUT)/figures/*.pdf $(PAPER_ROOT)/figures/
	cp -f $(XPAPER_OUT)/macros.tex $(PAPER_ROOT)/macros.tex
	@echo "Published paper-xQRM tables, figures and macros into $(PAPER_ROOT)"

# --- Enclosure rules (run-xQRM-certify) -----------------------------------
$(CN)/verified_cnot_0.999.json: $(CN)/cnot_evidence_0.999.json \
		$(ROOT)/scripts/verify_xqrm_replay.py $(ENC) | install
	$(XRUN)/verify_xqrm_replay.py $< $@

$(CN)/cnot_evidence_wc_0.999.json: $(CN)/cnot_evidence_0.999.json \
		$(ROOT)/scripts/search_cnot_wc_witnesses.py $(ENC) | install
	$(XRUN)/search_cnot_wc_witnesses.py $< $@ $(CW)

$(CN)/verified_cnot_wc_0.999.json: $(CN)/cnot_evidence_0.999.json \
		$(CN)/cnot_evidence_wc_0.999.json \
		$(ROOT)/scripts/verify_xqrm_replay.py $(ENC) | install
	$(XRUN)/verify_xqrm_replay.py $< $@ --worst-case $(CN)/cnot_evidence_wc_0.999.json

$(CN)/witness_highprec_0.999.json: $(CN)/cnot_evidence_0.999.json \
		$(CN)/verified_cnot_0.999.json \
		$(ROOT)/scripts/check_witnesses_highprec.py | install
	$(XRUN)/check_witnesses_highprec.py $< $(CN)/verified_cnot_0.999.json $@

$(R)/paper-xqrm/tables/tab_chord_comparison.tex \
$(R)/paper-xqrm/tables/tab_chord_comparison_wc.tex &: \
		$(ROOT)/scripts/gen_chord_comparison.py $(ENC) | install
	$(XRUN)/gen_chord_comparison.py $(R)/paper-xqrm/tables/tab_chord_comparison.tex \
		--worst-case $(R)/paper-xqrm/tables/tab_chord_comparison_wc.tex

$(R)/paper-xqrm/tables/tab_not_reversal.tex: \
		$(ROOT)/scripts/gen_not_pulse_comparison.py $(ENC) | install
	$(XRUN)/gen_not_pulse_comparison.py $(R)/paper-xqrm/tables/tab_not_reversal.tex

# Duration-sweep controllers are re-synthesised in the pinned .venv,
# reproducing stored fidelities bit for bit.
$(CE)/duration_sweep_controllers.json: $(CN)/duration_sweep_0.999.csv \
		$(ENC_SURVEYS) $(DATA_CNOT) | install
	$(XRUN)/certify_surveys.py dump-duration

$(SQE)/single_qubit_0.999.csv &: $(FILES_single_qubit) $(ENC_SURVEYS) | install
	$(XRUN)/certify_surveys.py singlequbit $(CW)

$(SEE)/ghz_detuning_0.999.csv &: $(FILES_states) $(ENC_SURVEYS) | install
	$(XRUN)/certify_surveys.py states $(CW)

$(CE)/cnot_margins_0.999.csv &: $(FILES_cnot) $(FILES_open) $(DATA_CNOT) \
		$(ENC_SURVEYS) | install
	$(XRUN)/certify_surveys.py cnot $(CW)

$(CE)/duration_sweep_0.999.csv &: $(CE)/duration_sweep_controllers.json \
		$(CN)/duration_sweep_0.999.csv $(ENC_SURVEYS) | install
	$(XRUN)/certify_surveys.py duration $(CW)

$(ME)/rays_0.999.csv &: $(FILES_multiparam) $(DEP_3Q) $(ENC_SURVEYS) | install
	$(XRUN)/certify_surveys.py threeq $(CW)

$(LE)/open_rates_0.999.csv &: $(FILES_open) $(DEP_3Q) $(ENC_SURVEYS) | install
	$(XRUN)/certify_surveys.py open $(CW)

$(SCE)/scaling4q_margins_0.999.csv &: $(FILES_scaling) $(DATA_4Q) \
		$(ENC_SURVEYS) | install
	$(XRUN)/certify_surveys.py scaling $(CW)

$(AWP)/trajectories_0.999.json: $(CN)/robust_vs_nominal_0.999.csv \
		$(CN)/cnot_evidence_0.999.json $(FILES_multiparam) $(FILES_single_qubit) \
		$(ROOT)/scripts/certify_witnesses.py $(ENC) | install
	$(XRUN)/certify_witnesses.py search $(CW)

$(AWE)/witnesses_0.999.csv: $(AWP)/trajectories_0.999.json \
		$(ROOT)/scripts/certify_witnesses.py $(ENC) | install
	$(XRUN)/certify_witnesses.py enclose $(CW)

# Floating search (deterministic; MATLAB/Octave peer run_adversarial_witnesses.m).
$(AWP)/trajectory_witnesses_0.999.csv $(AWP)/trajectory_witnesses_0.999.json &: \
		$(ROOT)/scripts/run_adversarial_witnesses.py $(LIB) $(DATA_3Q) \
		$(DATA_CNOT) $(DATA_4Q) | install
	$(SERIAL_BLAS) $(XRUN)/run_adversarial_witnesses.py --jobs $(JOBS)

$(AWE)/trajectory_witnesses_0.999.csv: $(AWP)/trajectory_witnesses_0.999.json \
		$(ROOT)/scripts/certify_witnesses.py $(ENC_SURVEYS) | install
	$(XRUN)/certify_witnesses.py enclose-trajectories $(CW)

$(NE)/new_methods_0.999.csv: $(NM)/new_methods_0.999.csv \
		$(ROOT)/scripts/certify_new_methods.py $(ENC) | install
	$(XRUN)/certify_new_methods.py $(CW)

# Circuit-bound comparison reads enclosed surveys and reuses chord and box
# enclosures of certify_new_methods.py.
$(CBE)/circuit_threeq_0.999.csv $(CBE)/circuit_cnot_0.999.csv \
$(CBE)/circuit_scaling4q_0.999.csv &: $(FILES_circuit) \
		$(CE)/cnot_margins_0.999.csv $(ME)/rays_0.999.csv \
		$(SCE)/scaling4q_margins_0.999.csv $(ROOT)/scripts/certify_circuit_bound.py \
		$(ROOT)/scripts/certify_new_methods.py $(ENC_SURVEYS) | install
	$(XRUN)/certify_circuit_bound.py $(CW)

# Circuit-bound table. Stops with missing rows named until every controller
# of the three ensembles is enclosed.
$(R)/paper-xqrm/tables/tab_circuit_bound.tex: $(CBE)/circuit_threeq_0.999.csv \
		$(CBE)/circuit_cnot_0.999.csv $(CBE)/circuit_scaling4q_0.999.csv \
		$(ROOT)/scripts/gen_circuit_bound_table.py | install
	$(XRUN)/gen_circuit_bound_table.py $@

# Certified upper ends of M^K_tv (FILES_klr_upper), from enclosed lower
# ends and margins.
$(FILES_klr_upper) &: $(CE)/kosut_cnot_0.999.csv $(FILES_klr_bracket) \
		$(ROOT)/scripts/certify_klr_upper.py $(ENC_TABLES) | install
	$(XRUN)/certify_klr_upper.py $(CW)

$(CE)/kosut_cnot_0.999.csv: $(FILES_kosut) $(CE)/cnot_margins_0.999.csv \
		$(ME)/rays_0.999.csv $(SCE)/scaling4q_margins_0.999.csv \
		$(CE)/duration_sweep_0.999.csv $(SQE)/single_qubit_0.999.csv \
		$(ENC_TABLES) | install
	$(XRUN)/xqrm_certify_tables.py kosut $(CW)

$(SEE)/tfim_preparation_0.999.csv: $(SE)/tfim_preparation_0.999.csv \
		$(ENC_TABLES) | install
	$(XRUN)/xqrm_certify_tables.py tfim $(CW)

$(ME)/multiparam_gauge_0.999.csv: $(FILES_multiparam) $(FILES_algorithm) \
		$(FILES_open) $(FILES_states) $(ME)/rays_0.999.csv \
		$(LE)/open_rates_0.999.csv $(ENC_TABLES) | install
	$(XRUN)/xqrm_certify_tables.py tables $(CW)

$(CE)/cnot_dephasing_worst_0.999.csv: $(CE)/cnot_margins_0.999.csv \
		$(ENC_TABLES) | install
	$(XRUN)/xqrm_certify_tables.py open cnot $(CW)

$(LE)/open_rates_worst_0.999.csv: $(LE)/open_rates_0.999.csv $(DEP_3Q) \
		$(ENC_TABLES) | install
	$(XRUN)/xqrm_certify_tables.py open threeq $(CW)

# --- Verification ----------------------------------------------------------
# Reproduction: recompute into a separate tree and compare with results/.
# Checks: properties quoted results must satisfy. Read-only: verify
# leaves results/ and the paper repositories unchanged; it checks stored
# results from a finished make run, writes only under build/, and stops
# on a missing result instead of computing it. verify-xQRM-reproduce also
# compares regenerated artefacts with results/paper-xqrm and the paper
# repository (reported; those copies stay unchanged). Python only.
#
# verify, verify-QRM and verify-xQRM run every step, keep each step's
# output in $(VERIFY_DIR)/logs/<step>.log and its exit status and times in
# <step>.status, then write one report, $(VERIFY_DIR)/<target>.md
# (scripts/verify_report.py), print a summary, and fail if any step did.

VERIFY_DIR := $(BUILD)/verify
VERIFY_QRM := verify-QRM-reproduce verify-QRM-consistency
VERIFY_XQRM := verify-xQRM-reproduce verify-xQRM-theorems verify-xQRM-synth \
	verify-xQRM-replay

# $(1): report name, $(2): steps.
define verify_all
	@if test "$(ENGINE)" != python; then $(call no_peer,$(1)); fi
	@mkdir -p $(VERIFY_DIR)/logs; \
	for t in $(2); do \
	  log=$(VERIFY_DIR)/logs/$$t; rm -f $$log.status; start=$$(date +%s); \
	  { $(MAKE) --no-print-directory $$t 2>&1; \
	    echo "$$? $$start $$(date +%s)" > $$log.status; } | tee $$log.log; \
	done; \
	PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/verify_report.py \
	  --scope $(1) --dir $(VERIFY_DIR) --jobs $(JOBS) --engine $(ENGINE) $(2)
endef

verify-QRM-reproduce: install
	@if test "$(ENGINE)" != python; then $(call no_peer,verify-QRM-reproduce); fi
	PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/check_reproducible.py --paper qrm \
		--jobs $(JOBS)

verify-QRM-consistency: install
	@if test "$(ENGINE)" != python; then $(call no_peer,verify-QRM-consistency); fi
	PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/verify_paper_consistency.py \
		--results-id lipschitz-margin-python

verify-QRM:
	$(call verify_all,verify-QRM,$(VERIFY_QRM))

verify-xQRM-reproduce: install
	@if test "$(ENGINE)" != python; then $(call no_peer,verify-xQRM-reproduce); fi
	PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/check_reproducible.py --paper xqrm \
		--jobs $(JOBS)

verify-xQRM-theorems: install
	@if test "$(ENGINE)" != python; then $(call no_peer,verify-xQRM-theorems); fi
	@test -f $(FILES_verification) || { echo "ERROR: $(FILES_verification) is missing;"; \
	  echo "       make run-xQRM-verification computes it; verify leaves that to run."; exit 1; }
	@PYTHONPATH=$(ROOT)/python/src $(PYTHON) -c "import csv,sys; \
rows=list(csv.DictReader(open('$(VF)/verification_0.999.csv'))); \
bad=[r for r in rows if not int(r['passed'])]; \
print('verification: %d checks, %d probes, %d failed' % (len(rows), sum(int(r['n']) for r in rows), len(bad))); \
[print('  FAIL', r['scope'], r['check'], r['min_slack']) for r in bad]; \
sys.exit(1 if bad else 0)"

# Theorem-verification harness on a freshly synthesised ensemble in build/.
# The nominal-error filter is looser because the ensemble is briefly
# optimised.
SYNTH_CHECK := $(BUILD)/synth-check
verify-xQRM-synth: install
	@if test "$(ENGINE)" != python; then $(call no_peer,verify-xQRM-synth); fi
	PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/run_synthesize_controllers.py \
	  --n-opt 4 --maxiter 200 --out $(SYNTH_CHECK)
	$(SERIAL_BLAS) PYTHONPATH=$(ROOT)/python/src $(PYTHON) $(ROOT)/scripts/run_theorem_verification.py \
	  --controller-dir $(SYNTH_CHECK) --max-error 1e-2 --out $(SYNTH_CHECK)/verification

verify-xQRM-replay:
	"$(REPLAY_PYTHON)" "$(ROOT)/scripts/test_xqrm_enclosures.py"
	"$(REPLAY_PYTHON)" "$(ROOT)/scripts/test_xqrm_certify.py"
	"$(REPLAY_PYTHON)" "$(ROOT)/scripts/test_xqrm_witnesses.py"
	"$(REPLAY_PYTHON)" "$(ROOT)/scripts/test_xqrm_certify_tables.py"
	"$(REPLAY_PYTHON)" "$(ROOT)/scripts/test_certify_circuit_bound.py"
	@report=$$(mktemp) && trap 'rm -f "$$report"' EXIT && \
		"$(REPLAY_PYTHON)" "$(ROOT)/scripts/verify_xqrm_replay.py" "$(REPLAY_INPUT)" "$$report" && \
		cmp "$$report" "$(REPLAY_REPORT)"
	@report=$$(mktemp) && trap 'rm -f "$$report"' EXIT && \
		"$(REPLAY_PYTHON)" "$(ROOT)/scripts/verify_xqrm_replay.py" "$(REPLAY_INPUT)" "$$report" \
			--worst-case "$(ROOT)/results/cnot-python/cnot_evidence_wc_0.999.json" && \
		cmp "$$report" "$(ROOT)/results/cnot-python/verified_cnot_wc_0.999.json"
	@table=$$(mktemp) && wc=$$(mktemp) && trap 'rm -f "$$table" "$$wc"' EXIT && \
		"$(REPLAY_PYTHON)" "$(ROOT)/scripts/gen_chord_comparison.py" "$$table" --worst-case "$$wc" && \
		cmp "$$table" "$(XPAPER_OUT)/tables/tab_chord_comparison.tex" && \
		cmp "$$wc" "$(XPAPER_OUT)/tables/tab_chord_comparison_wc.tex"
	@witness=$$(mktemp) && trap 'rm -f "$$witness"' EXIT && \
		"$(REPLAY_PYTHON)" "$(ROOT)/scripts/check_witnesses_highprec.py" \
			"$(REPLAY_INPUT)" "$(REPLAY_REPORT)" "$$witness" && \
		cmp "$$witness" "$(WITNESS_REPORT)"
	"$(REPLAY_PYTHON)" "$(ROOT)/scripts/gen_not_pulse_comparison.py" \
		"$(XPAPER_OUT)/tables/tab_not_reversal.tex" --check

verify-xQRM:
	$(call verify_all,verify-xQRM,$(VERIFY_XQRM))

verify:
	$(call verify_all,verify,$(VERIFY_QRM) $(VERIFY_XQRM))
