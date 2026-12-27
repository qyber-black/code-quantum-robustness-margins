% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [d, g] = rand_traj(g, tau, m)
%RAND_TRAJ Random trajectory with |delta_k| <= m: uniform, sign-modulated or sparse.
%   g   - generator from qrobustness.nprandom.default_rng
%   tau - number of intervals
%   m   - sup-norm budget
%   d   - tau-by-1 trajectory; g - the advanced generator
%
%   Kind integers(3): 0 uniform on [-m, m]; 1 m times random signs;
%   2 m times random signs on max(1, floor(tau/4)) intervals without
%   replacement, zero elsewhere. Same draws as Python.
%
%   Peer of python/src/qrobustness/verify.py:_rand_traj.

    [kind, g] = qrobustness.nprandom.integers(g, 0, 3);
    if kind == 0
        [d, g] = qrobustness.nprandom.uniform(g, -m, m, tau);
        d = d(:);
        return
    end
    if kind == 1
        [s, g] = qrobustness.nprandom.choice(g, [-1, 1], tau);
        d = m * s(:);
        return
    end
    d = zeros(tau, 1);
    [idx, g] = qrobustness.nprandom.choice(g, tau, max(1, floor(tau / 4)), false);
    [s, g] = qrobustness.nprandom.choice(g, [-1, 1], numel(idx));
    d(idx + 1) = m * s(:);
end
