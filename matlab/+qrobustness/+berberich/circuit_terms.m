% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [comm, spread] = circuit_terms(G_list)
%CIRCUIT_TERMS The two terms of Eq. (11) at the optimal scalar shift.
%   [C, s] = qrobustness.berberich.circuit_terms(G_list)
%
%   C = (1/2) sum_j ||[G_j, sum_(k>j) G_k]||_2 and
%   s = ||sum_j G_j||_c = min_c ||sum_j G_j - c I||_2. A scalar shift of
%   each G_j is a global phase and leaves the commutators unchanged.
%
%   Peer of python/src/qrobustness/berberich.py:circuit_terms.

    N = size(G_list{1}, 1);
    later = zeros(N);
    comm = 0;
    for j = numel(G_list):-1:1
        G = G_list{j};
        K = 1i * (G * later - later * G);
        w = eig((K + K') / 2);
        comm = comm + 0.5 * max(abs(w));
        later = later + G;
    end
    w = eig((later + later') / 2);
    spread = 0.5 * (max(w) - min(w));
end
