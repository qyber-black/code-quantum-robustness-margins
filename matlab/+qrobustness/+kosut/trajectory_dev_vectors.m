% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [vecs, nrm] = trajectory_dev_vectors(pc, C, d)
%TRAJECTORY_DEV_VECTORS Top eigenvectors of s (A(t_j) - d I) - C at the largest norms.
%   [vecs, nrm] = qrobustness.kosut.trajectory_dev_vectors(pc, C, d)
%
%   Over piece midpoints t_j and s = +1, -1 (that order), the 4 largest
%   spectral norms. Norms within 1e-9 relative of the largest are equal.
%   Ties: earlier j, then s = +1. vecs: extreme eigenvectors
%   (trajectory_extreme_vectors). nrm: largest norm.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_dev_vectors.

    N = pc.N;
    q = pc.q;
    tau = numel(pc.W);
    rows = zeros(2 * tau * q, 3);
    r = 0;
    for k = 1:tau
        A = qrobustness.kosut.trajectory_mid_matrices(pc, k);
        for i = 1:q
            B = A(:, :, i) - d * eye(N);
            for si = 0:1
                s = 1 - 2 * si;
                ev = real(eig(s * B - C));
                r = r + 1;
                rows(r, :) = [max(max(ev), -min(ev)), (k - 1) * q + i - 1, si];
            end
        end
    end
    nrm = max(rows(:, 1));
    scale = nrm;
    if ~(scale > 0)
        scale = 1;
    end
    rows(:, 1) = -floor(rows(:, 1) / scale / 1e-9);
    rows = sortrows(rows);
    vecs = cell(1, 4);
    for t = 1:4
        j = rows(t, 2);
        k = floor(j / q) + 1;
        i = mod(j, q) + 1;
        A = qrobustness.kosut.trajectory_mid_matrices(pc, k);
        s = 1 - 2 * rows(t, 3);
        M = s * (A(:, :, i) - d * eye(N)) - C;
        v = qrobustness.kosut.trajectory_extreme_vectors(M);
        vecs{t} = v{1};
    end
end
