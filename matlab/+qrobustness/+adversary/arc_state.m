% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [value, psi] = arc_state(W)
%ARC_STATE Worst-case value and minimising state of a unitary W = Uf' U.
%   [value, psi] = qrobustness.adversary.arc_state(W)
%
%   The numerical range of W is the hull of its eigenvalues. Schur
%   vectors q_a, q_b sit at the ends of the shortest arc holding the
%   eigenvalue angles (after and before the largest angular gap, first
%   on a tie). Then psi = (q_a + q_b) / sqrt(2) attains
%   |<psi|W|psi>| = cos(L/2) for arc length L < pi.
%
%   value - |<psi|W|psi>| at psi (0 when L >= pi: 0 then lies in the
%           numerical range, so the value is not a minimum)
%   psi   - unit state (N x 1)
%
%   Peer of python/src/qrobustness/adversary.py:arc_state.

    N = size(W, 1);
    [Q, T] = schur(W, 'complex');
    ang = angle(diag(T));
    [a, order] = sort(ang);
    gaps = [diff(a); a(1) + 2 * pi - a(end)];
    [gmax, g] = max(gaps);
    i_lo = order(mod(g, N) + 1);
    i_hi = order(g);
    psi = Q(:, i_lo);
    if i_hi ~= i_lo
        psi = psi + Q(:, i_hi);
    end
    psi = psi / norm(psi);
    if N > 1 && gmax <= pi
        value = 0;
        return
    end
    value = abs(psi' * (W * psi));
end
