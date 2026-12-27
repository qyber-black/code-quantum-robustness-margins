% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [F, g] = tv_fidelity_and_gradient(H_list, Hhat_list, delta, dt, Uf)
%TV_FIDELITY_AND_GRADIENT Fidelity and exact gradient for a piecewise-constant trajectory delta.
%   H_list, Hhat_list - cell arrays of tau interval Hamiltonians and structures
%   delta             - perturbation on each interval (tau values)
%   dt                - interval length
%   Uf                - target unitary
%   F                 - gate fidelity of prod_k exp(-i dt (H^(k) + delta_k Hhat^(k)))
%   g                 - dF/ddelta_k, a tau-by-1 column
%
%   Peer of python/src/qrobustness/timevarying.py:tv_fidelity_and_gradient.

    delta = delta(:);
    tau = numel(H_list);
    if numel(delta) ~= tau || numel(Hhat_list) ~= tau
        error('qrobustness:timevarying:length', 'delta and Hhat_list must have length tau');
    end
    N = size(H_list{1}, 1);
    lams = cell(1, tau);
    Vs = cell(1, tau);
    Pref = cell(1, tau + 1);
    Pref{1} = eye(N);
    for k = 1:tau
        [Vs{k}, lams{k}] = qrobustness.segment_eig(H_list{k} + delta(k) * Hhat_list{k});
        Pref{k + 1} = qrobustness.segment_propagator(Vs{k}, lams{k}, dt) * Pref{k};
    end
    Utot = Pref{tau + 1};
    F = qrobustness.gate_fidelity(Utot, Uf);
    if F <= 0
        error('qrobustness:timevarying:phase', 'Fidelity must be positive for phase');
    end
    z = trace(Uf' * Utot);
    e_minus_i_phi = conj(z / abs(z));
    Suff = eye(N);
    g = zeros(tau, 1);
    for k = tau:-1:1
        dUk = qrobustness.dU_dmu_exact(Vs{k}, lams{k}, Hhat_list{k}, dt);
        Dk = Suff * dUk * Pref{k};
        g(k) = real(trace(Uf' * Dk * e_minus_i_phi)) / N;
        Suff = Suff * qrobustness.segment_propagator(Vs{k}, lams{k}, dt);
    end
end
