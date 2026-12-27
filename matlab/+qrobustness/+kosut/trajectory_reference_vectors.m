% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function R = trajectory_reference_vectors(N)
%TRAJECTORY_REFERENCE_VECTORS Fixed unit vectors projected onto eigenspaces.
%   R = qrobustness.kosut.trajectory_reference_vectors(N)
%
%   Cell: 4 quasi-random unit vectors of trajectory_starts, entries
%   mod(n r g1, 1) - 1/2 + i (mod(n r g2, 1) - 1/2), n = 1..N, r = 1..4,
%   then the N unit basis vectors.
%
%   Peer of python/src/qrobustness/kosut.py:_reference_vectors.

    idx = (1:N).';
    g = [0.6180339887498949, 0.7548776662466927];
    R = cell(1, 4 + N);
    for r = 1:4
        w = (mod(idx * r * g(1), 1) - 0.5) + 1i * (mod(idx * r * g(2), 1) - 0.5);
        R{r} = w / norm(w);
    end
    E = eye(N);
    for n = 1:N
        R{4 + n} = complex(E(:, n));
    end
end
