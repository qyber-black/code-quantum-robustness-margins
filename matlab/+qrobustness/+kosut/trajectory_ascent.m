% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [v, e, value] = trajectory_ascent(pc, d, v0)
%TRAJECTORY_ASCENT Alternating ascent of <v|X_e(d)|v> over unit v and signs e.
%   [v, e, value] = qrobustness.kosut.trajectory_ascent(pc, d, v0)
%
%   From v0: e from int_P <v|A - d I|v> (e_P = 1 if
%   G_P / h >= d - pc.sign_tol, otherwise -1); v the extreme eigenvector
%   (largest magnitude, trajectory_extreme_vectors) of X_e(d). Repeat
%   until e is unchanged, at most 200 times.
%   value = T^-1 sum_P e_P (G_P - d h), a lower bound on trajectory
%   Omega_avg.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_ascent.

    N = pc.N;
    G = qrobustness.kosut.trajectory_forms(pc, v0);
    e = signs(G, pc.h, d, pc.sign_tol);
    v = v0(:);
    for it = 1:200
        [X, L] = qrobustness.kosut.trajectory_x_matrix(pc, e);
        vecs = qrobustness.kosut.trajectory_extreme_vectors(X - d * L * eye(N));
        v = vecs{1};
        G = qrobustness.kosut.trajectory_forms(pc, v);
        e_new = signs(G, pc.h, d, pc.sign_tol);
        same = isequal(e_new, e);
        e = e_new;
        if same
            break
        end
    end
    value = sum(e .* (G - d * pc.h)) / pc.T;
end

function e = signs(G, h, d, tol)
%SIGNS Sign rule: e_P = 1 when G_P / h >= d - tol, otherwise -1.
    e = 2 * double(G / h >= d - tol) - 1;
end
