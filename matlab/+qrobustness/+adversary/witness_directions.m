% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [labels, dirs] = witness_directions(g0, gram, n_gram, n_square)
%WITNESS_DIRECTIONS Fixed sign directions (sup norm 1), in the order shared with Python.
%   [labels, dirs] = qrobustness.adversary.witness_directions(g0, gram, n_gram, n_square)
%
%   Order: 'gradient' (-sign(g0)), 'const+', 'const-', then for the
%   n_gram leading eigenvectors v_j of gram (largest eigenvalue first;
%   largest-magnitude entry, first on a tie, made positive) 'gram<j>+'
%   (sign(v_j)) and 'gram<j>-'; then square waves 'square<j>',
%   s_k = (-1)^floor((j + 1) (2k + 1) / (2 tau)), k = 0..tau-1, with j
%   sign changes, j = 1..n_square. sign(0) counts as +1.
%
%   labels - cell array of names
%   dirs   - tau x n matrix, one direction per column
%
%   Peer of python/src/qrobustness/adversary.py:witness_directions.

    if nargin < 3; n_gram = 2; end
    if nargin < 4; n_square = 6; end
    g0 = g0(:);
    tau = numel(g0);
    labels = {'gradient', 'const+', 'const-'};
    dirs = [-sign_plus(g0), ones(tau, 1), -ones(tau, 1)];
    if n_gram > 0
        [Vg, D] = eig(gram);
        [~, order] = sort(diag(D));
        Vg = Vg(:, order);
        for j = 1:min(n_gram, tau)
            v = Vg(:, tau + 1 - j);
            [~, i] = max(abs(v));
            if v(i) < 0
                v = -v;
            end
            s = sign_plus(v);
            labels = [labels, {sprintf('gram%d+', j), sprintf('gram%d-', j)}]; %#ok<AGROW>
            dirs = [dirs, s, -s]; %#ok<AGROW>
        end
    end
    k = (0:tau - 1).';
    for j = 1:n_square
        labels{end + 1} = sprintf('square%d', j); %#ok<AGROW>
        dirs = [dirs, 1 - 2 * mod(floor((j + 1) * (2 * k + 1) / (2 * tau)), 2)]; %#ok<AGROW>
    end
end

function s = sign_plus(v)
    s = ones(size(v));
    s(v < 0) = -1;
end
