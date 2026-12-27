% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function starts = trajectory_starts(pc)
%TRAJECTORY_STARTS Deterministic start vectors of the trajectory ascent.
%   starts = qrobustness.kosut.trajectory_starts(pc)
%
%   Top then bottom eigenspace vectors of <A>
%   (trajectory_extreme_vectors, up to 4 if degenerate), then of A at
%   the start of up to 8 evenly spaced intervals
%   (floor(i (tau - 1) / (n - 1)), i = 0..n-1), then 4 quasi-random
%   unit vectors with entries
%   mod(n r g1, 1) - 1/2 + i (mod(n r g2, 1) - 1/2), n = 1..N, r = 1..4.
%   A cell of column vectors.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_starts.

    tau = numel(pc.W);
    X = qrobustness.kosut.trajectory_x_matrix(pc, ones(tau * pc.q, 1));
    mats = {X};
    n = min(tau, 8);
    if n == 1
        ks = 0;
    else
        ks = floor((0:n - 1) * (tau - 1) / (n - 1));
    end
    for k = ks
        A = pc.W{k + 1}' * pc.Sp{k + 1} * pc.W{k + 1};
        mats{end + 1} = (A + A') / 2; %#ok<AGROW>
    end
    starts = {};
    for m = 1:numel(mats)
        starts = [starts, qrobustness.kosut.trajectory_extreme_vectors(mats{m}, 'top', 4), ...
            qrobustness.kosut.trajectory_extreme_vectors(mats{m}, 'bottom', 4)]; %#ok<AGROW>
    end
    R = qrobustness.kosut.trajectory_reference_vectors(pc.N);
    starts = [starts, R(1:4)];
end
