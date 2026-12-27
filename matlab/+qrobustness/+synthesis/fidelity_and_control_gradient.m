% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [F, g] = fidelity_and_control_gradient(H0, H_ctrls, u, dt, Uf)
%FIDELITY_AND_CONTROL_GRADIENT Gate fidelity and its exact gradient in the controls.
%   H0      - N-by-N drift Hamiltonian
%   H_ctrls - cell array of the n_ctrl control Hamiltonians
%   u       - n_ctrl-by-tau controls; interval k evolves under
%             H0 + sum_j u(j, k) H_ctrls{j}
%   dt      - interval length
%   Uf      - target gate
%   F       - gate fidelity |tr(Uf' U)|/N
%   g       - n_ctrl-by-tau gradient dF/du; zero where tr(Uf' U) = 0
%
%   Peer of python/src/qrobustness/synthesis.py:fidelity_and_control_gradient.

    [n_ctrl, tau] = size(u);
    if numel(H_ctrls) ~= n_ctrl
        error('qrobustness:synthesis:shape', 'u rows must match H_ctrls');
    end
    N = size(H0, 1);
    Vs = cell(1, tau);
    lams = cell(1, tau);
    Useg = cell(1, tau);
    Pref = cell(1, tau + 1);
    Pref{1} = eye(N);
    for k = 1:tau
        H = H0;
        for j = 1:n_ctrl
            H = H + u(j, k) * H_ctrls{j};
        end
        [Vs{k}, lams{k}] = qrobustness.segment_eig(H);
        Useg{k} = qrobustness.segment_propagator(Vs{k}, lams{k}, dt);
        Pref{k + 1} = Useg{k} * Pref{k};
    end
    Utot = Pref{tau + 1};
    F = qrobustness.gate_fidelity(Utot, Uf);
    g = zeros(n_ctrl, tau);
    z = trace(Uf' * Utot);
    if abs(z) == 0
        return
    end
    e_minus_i_phi = conj(z / abs(z));
    Suff = eye(N);
    for k = tau:-1:1
        for j = 1:n_ctrl
            dUk = qrobustness.dU_dmu_exact(Vs{k}, lams{k}, H_ctrls{j}, dt);
            Dk = Suff * dUk * Pref{k};
            g(j, k) = real(trace(Uf' * Dk) * e_minus_i_phi) / N;
        end
        Suff = Suff * Useg{k};
    end
end
