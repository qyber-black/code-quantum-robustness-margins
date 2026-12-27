% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +BERBERICH  Margins implied by the Berberich et al. bound (arXiv:2509.08481, Theorem 2.1).
%   Each control interval is one gate. 'independent': trajectory margin.
%   'systematic': constant-perturbation margin. Nominal error absorbed
%   as angle theta_0.
%
%   Functions
%     margin            - margin implied by the Berberich et al. bound
%     best_shift_margin - margin at the margin-maximising scalar shift
%     systematic_margin_value - systematic margin of a shift model at d
%
%   The full circuit bound, Eq. (11) of arXiv:2509.08481v2
%     interval_error_generators       - interaction generators G_k at offset x
%     circuit_terms                   - commutator term C and half-spread s
%     circuit_angle                   - quantity a form compares with its budget
%     circuit_certifies               - whether (C, s) certifies a budget
%     circuit_static_margin           - constant-offset margin along a ray
%     circuit_trajectory_coefficients - relaxation over |delta(t)| <= m
%     circuit_trajectory_terms        - its bounds on (C, s) at m
%     circuit_trajectory_certifies    - whether its bounds certify a budget at m
%     circuit_trajectory_margin       - its largest certified m
%
%   Peer of python/src/qrobustness/berberich.py.
