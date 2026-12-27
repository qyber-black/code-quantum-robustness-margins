% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [w, fn] = trajectory_gram_bound(H_list, dH_list, dt, q)
%TRAJECTORY_GRAM_BOUND Gram bound on the trajectory Omega_avg.
%   [w, fn] = qrobustness.kosut.trajectory_gram_bound(H_list, dH_list, dt, q)
%
%   fn(d) bounds Hhat^(k) - d I (traceless parts and Gram matrix
%   unchanged, tau_k -> tau_k - d). w = fn(0).
%
%   Upper bound on sup_{|delta(t)| <= 1} ||T^-1 int delta Htil dt||_2.
%   With Hhat^(k) = B_k + tau_k I, B_k traceless, X = int delta Htil:
%   ||X||_2 <= kappa_N ||int delta Btil||_F + |int delta tau|,
%   kappa_N = sqrt((N - 1)/N) (1/sqrt(2) for a qubit). The half-spread
%   inequality ||X||_c <= ||X||_F/sqrt(2) is not a spectral-norm bound
%   for N > 2. Also ||X||_2 <= ||X||_F. Over the box,
%   sup ||int delta Y||_F^2 <= int int |<Y(s), Y(t)>_F| ds dt, bounded
%   with q pieces per interval (default 8) by midpoints on each square
%   cell plus sum_i ||Btil'|| h_i^2 * sum_j ||Btil|| h_j / 2, with
%   ||Btil'||_F = ||[H^(k), Hhat^(k)]||_F. Returns the smaller bound
%   over T. Data are those of gram_model; fn is its value.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_gram_bound.

    if nargin < 4 || isempty(q); q = 8; end
    model = qrobustness.kosut.gram_model(H_list, dH_list, dt, q);
    fn = model.value;
    w = fn(0);
end
