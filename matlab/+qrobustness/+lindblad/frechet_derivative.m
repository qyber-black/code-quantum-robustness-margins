% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function D = frechet_derivative(G, E, dt)
%FRECHET_DERIVATIVE Frechet derivative d/ds expm(dt*(G + s E)) at s = 0.
%   D = qrobustness.lindblad.frechet_derivative(G, E, dt)
%
%   Upper-right block of expm(dt*[G, E; 0, G]). Valid for defective
%   Lindblad generators: no eigenbasis method.
%
%   G, E - (n, n) generator and direction
%   dt   - interval length
%   D    - (n, n) derivative
%
%   Peer of python/src/qrobustness/lindblad.py:frechet_derivative.

    n = size(G, 1);
    M = zeros(2 * n);
    M(1:n, 1:n) = G;
    M(1:n, n + 1:end) = E;
    M(n + 1:end, n + 1:end) = G;
    X = expm(dt * M);
    D = X(1:n, n + 1:end);
end
