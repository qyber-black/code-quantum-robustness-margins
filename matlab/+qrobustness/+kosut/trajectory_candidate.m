% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function cand = trajectory_candidate(pc, rule, d, v)
%TRAJECTORY_CANDIDATE One sign pattern of the upper end of M^K_tv and its unit vectors.
%   cand = qrobustness.kosut.trajectory_candidate(pc, rule, d, v)
%
%   'sign': e_P = 1 when int_P <v|A|v> / h >= d - pc.sign_tol, otherwise -1;
%   vectors are v and deviation vectors of X_e(d). 'one': e = 1
%   (constant class); vectors are top and bottom extremes of <A>
%   (trajectory_extreme_vectors) and deviation vectors of <A> - d I.
%   Fields: rule, ratio (G_v / h, 'sign' only), vectors (m x N), G
%   (m x pieces, unshifted piece integrals), amax, amin (extreme
%   midpoints per vector), jmax, jmin (0-based pieces), d_ref = d,
%   tol = pc.sign_tol.
%
%   Peer of python/src/qrobustness/kosut.py:sign_candidate and one_candidate.

    N = pc.N;
    n = numel(pc.W) * pc.q;
    switch rule
        case 'sign'
            G = qrobustness.kosut.trajectory_forms(pc, v);
            e = 2 * double(G / pc.h >= d - pc.sign_tol) - 1;
            [X, L] = qrobustness.kosut.trajectory_x_matrix(pc, e);
            C = X - d * L * eye(N);
            head = {v(:)};
        case 'one'
            X = qrobustness.kosut.trajectory_x_matrix(pc, ones(n, 1));
            head = [qrobustness.kosut.trajectory_extreme_vectors(X, 'top'), ...
                qrobustness.kosut.trajectory_extreme_vectors(X, 'bottom')];
            C = X - d * eye(N);
        otherwise
            error('qrobustness:kosut:Rule', 'rule must be ''sign'' or ''one''');
    end
    vecs = [head, qrobustness.kosut.trajectory_dev_vectors(pc, C, d)];
    m = numel(vecs);
    cand = struct('rule', rule, 'ratio', [], 'vectors', zeros(m, N), ...
        'G', zeros(m, n), 'amax', zeros(m, 1), 'amin', zeros(m, 1), ...
        'jmax', zeros(m, 1), 'jmin', zeros(m, 1), 'd_ref', d, 'tol', pc.sign_tol);
    for i = 1:m
        [g, a] = qrobustness.kosut.trajectory_forms(pc, vecs{i});
        cand.vectors(i, :) = vecs{i}.';
        cand.G(i, :) = g.';
        [cand.amax(i), jx] = max(a);
        [cand.amin(i), jn] = min(a);
        cand.jmax(i) = jx - 1;
        cand.jmin(i) = jn - 1;
    end
    if strcmp(rule, 'sign')
        cand.ratio = cand.G(1, :).' / pc.h;
    end
end
