% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [V, lam, Useg, Pref] = segments(H_list, S_list, delta, dt)
%SEGMENTS Interval eigendecompositions, propagators and prefix products.
%   [V, lam, Useg, Pref] = qrobustness.adversary.segments(H_list, S_list, delta, dt)
%
%   H_list, S_list - cell arrays of tau (N x N) Hamiltonians and structures
%   delta          - tau-vector; interval k has H_list{k} + delta(k) S_list{k}
%   dt             - interval length
%   V, lam         - cell arrays of eigendecompositions (qrobustness.segment_eig)
%   Useg           - cell array of interval propagators
%   Pref           - cell array of tau + 1 prefixes, Pref{1} = I,
%                    Pref{k + 1} = Useg{k} Pref{k}
%
%   Peer of python/src/qrobustness/adversary.py:_segments.

    tau = numel(H_list);
    delta = delta(:);
    if numel(delta) ~= tau || numel(S_list) ~= tau
        error('qrobustness:adversary:Length', 'delta and S_list must have the length of H_list.');
    end
    N = size(H_list{1}, 1);
    V = cell(1, tau);
    lam = cell(1, tau);
    Useg = cell(1, tau);
    Pref = cell(1, tau + 1);
    Pref{1} = eye(N);
    for k = 1:tau
        [V{k}, lam{k}] = qrobustness.segment_eig(H_list{k} + delta(k) * S_list{k});
        Useg{k} = qrobustness.segment_propagator(V{k}, lam{k}, dt);
        Pref{k + 1} = Useg{k} * Pref{k};
    end
end
