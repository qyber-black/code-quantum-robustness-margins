% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [v, exact] = half_spread_bound(op)
%HALF_SPREAD_BOUND Upper bound sum |c_a| on the half-spread ||H||_c and whether it is exact.
%   v     - sum of |c_a| over the non-identity labels (||P_a||_c = 1)
%   exact - true for at most one non-identity label, where v = ||H||_c
%
%   choi_speed is a lower bound on ||H||_c.
%
%   Peer of python/src/qrobustness/paulisum.py:half_spread_bound.

    bar = qrobustness.paulisum.traceless_part(op);
    v = sum(abs(bar.coeffs));
    exact = numel(bar.coeffs) <= 1;
end
