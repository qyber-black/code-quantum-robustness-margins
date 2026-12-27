% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [total, links] = preparation_chain_angle(H_preps, index, phi0, symmetry)
%PREPARATION_CHAIN_ANGLE Preparation angle along a chain of preparation Hamiltonians.
%   H_preps - cell of preparation Hamiltonians along the chain
%   index   - level in ascending order, 1 = ground state (default 1)
%   phi0    - starting input (default the eigenvector of H_preps{1})
%   symmetry - optional Hermitian commuting with every H_preps{i}.
%             Each link bounded in its target sector (eigen_link_angle);
%             default start is the sector eigenvector
%   total   - sum of link bounds; bounds the angle between first and
%             last prepared inputs by the projective triangle inequality
%   links   - the bound of each link
%
%   Endpoints are the intended preparations. Each link needs
%   separation only at its own end.
%
%   Peer of python/src/qrobustness/states.py:preparation_chain_angle (which counts from 0).

    if nargin < 2 || isempty(index)
        index = 1;
    end
    if isempty(H_preps)
        error('qrobustness:states:Chain', 'Require at least one preparation Hamiltonian.');
    end
    if nargin < 4
        symmetry = [];
    end
    if (nargin < 3 || isempty(phi0)) && ~isempty(symmetry)
        phi = qrobustness.states.nondegenerate_eigenvector(H_preps{1}, index, symmetry);
    elseif nargin < 3 || isempty(phi0)
        H = (H_preps{1} + H_preps{1}') / 2;
        [V, D] = eig(H);
        [~, order] = sort(real(diag(D)));
        phi = V(:, order(index));
    else
        phi = phi0(:);
    end
    links = zeros(1, numel(H_preps) - 1);
    for i = 2:numel(H_preps)
        [links(i - 1), phi] = qrobustness.states.eigen_link_angle(phi, H_preps{i}, index, [], symmetry);
    end
    total = sum(links);
end
