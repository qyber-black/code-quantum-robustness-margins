% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function vecs = trajectory_extreme_vectors(M, which, count)
%TRAJECTORY_EXTREME_VECTORS Unit vectors of an extreme eigenspace, engine-independent.
%   vecs = qrobustness.kosut.trajectory_extreme_vectors(M, which, count)
%
%   which: 'top' (largest eigenvalue), 'bottom' (smallest) or 'abs'
%   (default; 'top' unless -lam_min exceeds lam_max by more than
%   1e-9 max|lam|). Eigenvalues within that tolerance of the extreme
%   span its eigenspace. vecs holds normalised projections of
%   trajectory_reference_vectors with projection norm at least 1e-3, in
%   order, at most count (default 1) and the space dimension.
%   Independent of the eigensolver's basis of a degenerate space.
%
%   Peer of python/src/qrobustness/kosut.py:_extreme_vectors.

    if nargin < 2 || isempty(which); which = 'abs'; end
    if nargin < 3 || isempty(count);  count = 1; end
    [Q, D] = eig((M + M') / 2);
    [lam, order] = sort(real(diag(D)));
    Q = Q(:, order);
    tol = 1e-9 * max(abs(lam(1)), abs(lam(end)));
    if strcmp(which, 'abs')
        if lam(end) >= -lam(1) - tol
            which = 'top';
        else
            which = 'bottom';
        end
    end
    if strcmp(which, 'top')
        mask = lam >= lam(end) - tol;
    else
        mask = lam <= lam(1) + tol;
    end
    S = Q(:, mask);
    R = qrobustness.kosut.trajectory_reference_vectors(size(M, 1));
    vecs = {};
    for i = 1:numel(R)
        proj = S * (S' * R{i});
        n = norm(proj);
        if n >= 1e-3
            vecs{end + 1} = proj / n; %#ok<AGROW>
            if numel(vecs) >= min(count, size(S, 2))
                return
            end
        end
    end
    if isempty(vecs)
        vecs = {S(:, 1)};
    end
end
