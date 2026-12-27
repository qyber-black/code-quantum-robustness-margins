% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [G, a] = trajectory_forms(pc, w)
%TRAJECTORY_FORMS Piece integrals and midpoint values of <w|A(t)|w>.
%   [G, a] = qrobustness.kosut.trajectory_forms(pc, w)
%
%   pc from trajectory_pieces; G(j) = int_{P_j} <w|A|w> and
%   a(j) = <w|A|w> at the midpoint of piece j (columns, time order).
%
%   Peer of python/src/qrobustness/kosut.py:TrajectoryPieces.forms.

    q = pc.q;
    tau = numel(pc.W);
    G = zeros(tau * q, 1);
    a = zeros(tau * q, 1);
    w = w(:);
    for k = 1:tau
        y = (pc.W{k} * w).';
        Z = pc.ph0{k} .* y;
        G((k - 1) * q + (1:q)) = real(sum(conj(Z) .* (Z * pc.K{k}.'), 2));
        Z = pc.phm{k} .* y;
        a((k - 1) * q + (1:q)) = real(sum(conj(Z) .* (Z * pc.Sp{k}.'), 2));
    end
end
