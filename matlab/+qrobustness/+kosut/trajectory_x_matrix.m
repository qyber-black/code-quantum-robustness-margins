% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [X, L] = trajectory_x_matrix(pc, e)
%TRAJECTORY_X_MATRIX Averaged structure of a piecewise-constant sign pattern.
%   [X, L] = qrobustness.kosut.trajectory_x_matrix(pc, e)
%
%   X = T^-1 sum_P e_P int_P A (Hermitian part), L = T^-1 h sum_P e_P.
%   Averaged structure at shift d is X - d L I.
%
%   Peer of python/src/qrobustness/kosut.py:TrajectoryPieces.x_matrix.

    q = pc.q;
    tau = numel(pc.W);
    X = zeros(pc.N);
    e = e(:);
    for k = 1:tau
        D = pc.ph0{k};
        phi = (D' .* e((k - 1) * q + (1:q)).') * D;
        X = X + pc.W{k}' * (pc.K{k} .* phi) * pc.W{k};
    end
    X = 0.5 * (X + X') / pc.T;
    L = pc.h * sum(e) / pc.T;
end
