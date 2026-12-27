% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +SYNTHESIS  GRAPE controller synthesis with exact interval derivatives.
%   Seeded L-BFGS-B minimisation of 1 - F: one controller, an ensemble,
%   or the mean over multiplicative perturbation samples. Start
%   (qrobustness.nprandom) and optimiser (qrobustness.lbfgsb) follow
%   Python, so a seed gives the same controller in either engine.
%
%   Functions
%     fidelity_and_control_gradient - fidelity and its exact control gradient
%     grape                         - one controller from a seeded start
%     grape_ensemble                - controllers of seeds seed0, seed0 + 1, ...
%     grape_robust                  - mean fidelity over perturbation samples
%     initial_controls              - the seeded standard-normal start
%     gtol                          - gradient tolerance of the stopping rule
%
%   Peer of python/src/qrobustness/synthesis.py.
