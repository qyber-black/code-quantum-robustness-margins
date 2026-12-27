% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function A = trajectory_mid_matrices(pc, k)
%TRAJECTORY_MID_MATRICES A(t) at the piece midpoints of interval k.
%   A = qrobustness.kosut.trajectory_mid_matrices(pc, k)
%
%   A is N x N x q, A(:, :, i) the Hermitian part of Y' Sp Y at the
%   midpoint of piece i.
%
%   Peer of python/src/qrobustness/kosut.py:TrajectoryPieces.mid_matrices.

    q = pc.q;
    A = zeros(pc.N, pc.N, q);
    for i = 1:q
        Y = pc.phm{k}(i, :).' .* pc.W{k};
        B = Y' * pc.Sp{k} * Y;
        A(:, :, i) = 0.5 * (B + B');
    end
end
