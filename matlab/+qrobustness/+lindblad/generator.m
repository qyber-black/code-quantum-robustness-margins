% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function G = generator(H, Vs, gammas)
%GENERATOR Lindblad generator -1i*[H, .] + sum_l gamma_l D[V_l], column-stacked.
%   H      - Hamiltonian
%   Vs     - cell array of jump operators V_l (default {})
%   gammas - rates gamma_l, one per jump operator (default [])
%
%   Peer of python/src/qrobustness/lindblad.py:generator.

    if nargin < 2
        Vs = {};
    end
    if nargin < 3
        gammas = [];
    end
    if numel(Vs) ~= numel(gammas)
        error('qrobustness:lindblad:Generator', 'Give one rate per jump operator.');
    end
    G = qrobustness.lindblad.hamiltonian_superop(H);
    for l = 1:numel(Vs)
        G = G + gammas(l) * qrobustness.lindblad.dissipator(Vs{l});
    end
end
