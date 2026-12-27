% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +VERIFY  Numerical checks of the certificates against independent computations.
%   Each check_* probes one certified inequality at the boundary, on
%   sign-modulated sub-interval trajectories and against gradient
%   adversaries, and returns a check_report. A check fails only if the
%   slack is negative by more than its tolerance. Random probes use
%   NumPy's default_rng (qrobustness.nprandom), so a seed matches Python.
%
%   Reports and tolerances
%     check_report         - result of one check (passed, min_slack, tol, ...)
%     unitarity_defect     - ||U' U - I||_2
%     fidelity_cross_check - fidelity allowance from two propagator routes
%
%   Checks
%     check_metric_triangle        - arccos F is a metric on random unitaries
%     check_absorption             - angular absorption of the nominal error
%     check_constant_margin        - F >= F_T on a grid over [-M, M]
%     check_polytope               - F >= F_T in the safe cross-polytope
%     check_lipschitz_pairs        - trajectory Lipschitz bound on pairs
%     check_tv_slope               - trajectory slope bound by central differences
%     check_fs_angle               - propagator angle at most m s
%     check_trajectory_certificate - adversaries at the trajectory budget
%
%   Probes
%     rand_traj           - uniform, sign-modulated or sparse random trajectory
%     unitary_group_rvs   - Haar-random unitary, as SciPy's unitary_group
%     trajectory_fidelity - fidelity under joint trajectories on p structures
%     np_linspace         - numpy.linspace rounding
%
%   Peer of python/src/qrobustness/verify.py.
