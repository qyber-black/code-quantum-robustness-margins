% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [W, level] = symmetry_sector(H, symmetry, index)
%SYMMETRY_SECTOR Eigenspace of a symmetry that holds eigenvector index of H.
%   H        - Hermitian matrix commuting with symmetry
%   symmetry - Hermitian S (conserved quantity, projector, or Hermitian
%              unitary such as parity). Eigenvalues of S within
%              1e-8 max(1, max|eig(S)|) form one sector
%   index    - level of H in ascending order over the whole space,
%              1 = ground state (default 1)
%   W        - orthonormal basis of the sector (an eigenspace of S)
%   level    - level, counted from 1, of the same eigenvalue of W' H W
%
%   Errors when S is not Hermitian, fails to commute with H, or the
%   eigenvalue is degenerate across sectors (sector ambiguous).
%
%   Peer of python/src/qrobustness/states.py:symmetry_sector (which counts from 0).

    if nargin < 3 || isempty(index)
        index = 1;
    end
    scale_s = max(1, norm(symmetry, 'fro'));
    if norm(symmetry - symmetry', 'fro') > 1e-9 * scale_s
        error('qrobustness:states:symmetry', 'The symmetry must be Hermitian');
    end
    if norm(H * symmetry - symmetry * H, 'fro') > 1e-9 * scale_s * max(1, norm(H, 'fro'))
        error('qrobustness:states:symmetry', 'The symmetry does not commute with H');
    end
    [Vs, Ds] = eig((symmetry + symmetry') / 2);
    [ws, order] = sort(real(diag(Ds)));
    Vs = Vs(:, order);
    tol = 1e-8 * max(1, max(abs(ws)));
    cuts = [1; find(diff(ws) > tol) + 1; numel(ws) + 1];
    bases = cell(1, numel(cuts) - 1);
    values = [];
    owner = [];
    for c = 1:numel(cuts) - 1
        bases{c} = Vs(:, cuts(c):cuts(c + 1) - 1);
        w = sort(real(eig(qrobustness.states.restrict_to_sector(H, bases{c}))));
        values = [values; w]; %#ok<AGROW>
        owner = [owner; c * ones(numel(w), 1)]; %#ok<AGROW>
    end
    [~, order] = sort(values);
    value = values(order(index));
    sector = owner(order(index));
    deg = 64 * eps * max(1, max(abs(values)));
    if any(owner ~= sector & abs(values - value) <= deg)
        error('qrobustness:states:ambiguous', ...
              'The eigenvalue is degenerate across symmetry sectors; the sector is ambiguous');
    end
    W = bases{sector};
    level = sum(owner(order(1:index - 1)) == sector) + 1;
end
