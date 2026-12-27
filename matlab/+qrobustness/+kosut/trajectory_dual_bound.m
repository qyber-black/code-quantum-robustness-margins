% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [lo, hi, fn] = trajectory_dual_bound(H_list, dH_list, dt, n)
%TRAJECTORY_DUAL_BOUND Qubit bracket on the trajectory Omega_avg.
%   [lo, hi, fn] = qrobustness.kosut.trajectory_dual_bound(H_list, dH_list, dt, n)
%
%   fn(d) evaluates hi for Hhat^(k) - d I (only trace part tau changes).
%   hi = fn(0).
%
%   Qubit: Htil(t) = a(t).sigma + tau(t) I. The supremum over
%   |delta(t)| <= 1 of ||T^-1 int delta Btil||_2 is
%   T^-1 max_{|n| = 1} g(n), g(n) = int |a(t).n| dt. On an interval
%   a(t).n = alpha + beta cos(omega s) + gamma sin(omega s), integrated
%   exactly between zeros. g is convex, even and positively homogeneous.
%   The cube-face grid with n cell centres per face coordinate (default
%   64) covers the sphere within rho, sin(rho) = sqrt(2)/n, so its
%   convex hull contains the ball of radius cos(rho) and
%   max g <= max_grid g / cos(rho). lo = max_grid g / T is a lower bound
%   on that supremum. hi = lo / cos(rho) + mean |tau| is a certified
%   upper bound. Data are those of dual_model; fn is its value.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_dual_bound.

    if nargin < 4 || isempty(n); n = 64; end
    model = qrobustness.kosut.dual_model(H_list, dH_list, dt, n);
    lo = model.lo;
    fn = model.value;
    hi = fn(0);
end
