% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [G, max_phase] = interval_error_generators(H_list, dH_list, dt, x)
%INTERVAL_ERROR_GENERATORS Interaction generators G_k of Eq. (11) at offset x.
%   [G, max_phase] = qrobustness.berberich.interval_error_generators(H_list,
%       dH_list, dt, x)
%
%   Gate k is interval k. Ubar_k = exp(-i dt H^(k)),
%   W_k = Ubar_k' exp(-i dt (H^(k) + x Hhat^(k))),
%   G_k = Vbar_k' (i log W_k) Vbar_k, Vbar_k the nominal propagator
%   before interval k. log is principal (eigenphases in (-pi, pi],
%   complex Schur form of W_k). max_phase is the largest |eigenphase|
%   of the W_k.
%
%   Peer of python/src/qrobustness/berberich.py:interval_error_generators.

    N = size(H_list{1}, 1);
    V = eye(N);
    tau = numel(H_list);
    G = cell(1, tau);
    max_phase = 0;
    for k = 1:tau
        [Q, lam] = qrobustness.segment_eig(H_list{k});
        U0 = qrobustness.segment_propagator(Q, lam, dt);
        [Q1, lam1] = qrobustness.segment_eig(H_list{k} + x * dH_list{k});
        U1 = qrobustness.segment_propagator(Q1, lam1, dt);
        W = V' * (U0' * U1) * V;
        [Z, T] = schur(W, 'complex');
        phases = angle(diag(T));
        Gk = Z * diag(-phases) * Z';
        G{k} = (Gk + Gk') / 2;
        max_phase = max(max_phase, max(abs(phases)));
        V = U0 * V;
    end
end
