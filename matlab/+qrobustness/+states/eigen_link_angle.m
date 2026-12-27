% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [angle, phi_next] = eigen_link_angle(phi, H_next, index, mu, symmetry)
%EIGEN_LINK_ANGLE Two-point bound on the angle from phi to an eigenvector of H_next.
%   phi      - unit input
%   H_next   - next preparation Hamiltonian
%   index    - level in ascending order, 1 = ground state (default 1)
%   mu       - real shift (default the Rayleigh quotient of phi)
%   symmetry - optional Hermitian commuting with H_next. Bound in the
%              sector of phi_next (symmetry_sector): phi projected onto
%              it, g from that sector only, plus asin of the discarded
%              component's norm
%   angle    - asin(min(1, ||(H_next - mu I) phi|| / g)) with g the
%              distance from mu to the other eigenvalues; pi/2 when g = 0
%   phi_next - the eigenvector
%
%   Needs no eigenvector branch or derivative. Floating point.
%
%   Peer of python/src/qrobustness/states.py:eigen_link_angle (which counts from 0).

    if nargin < 3 || isempty(index)
        index = 1;
    end
    phi = phi(:) / norm(phi);
    H = H_next;
    W = [];
    extra = 0;
    if nargin >= 5 && ~isempty(symmetry)
        [W, index] = qrobustness.states.symmetry_sector(H, symmetry, index);
        H = qrobustness.states.restrict_to_sector(H, W);
        inside = W' * phi;
        kept = norm(inside);
        extra = asin(min(1, norm(phi - W * inside)));
        if ~(kept > 0)
            [V, D] = eig(H);
            [~, order] = sort(real(diag(D)));
            angle = pi / 2;
            phi_next = W * V(:, order(index));
            return
        end
        phi = inside / kept;
    end
    [V, D] = eig((H + H') / 2);
    [w, order] = sort(real(diag(D)));
    V = V(:, order);
    if ~isempty(W)
        V = W * V;
    end
    if nargin < 4 || isempty(mu)
        mu = real(phi' * H * phi);
    end
    residual = norm(H * phi - mu * phi);
    others = w;
    others(index) = [];
    if isempty(others)
        g = Inf;
    else
        g = min(abs(others - mu));
    end
    phi_next = V(:, index);
    if ~(g > 0)
        angle = pi / 2;
    else
        angle = min(pi / 2, asin(min(1, residual / g)) + extra);
    end
end
