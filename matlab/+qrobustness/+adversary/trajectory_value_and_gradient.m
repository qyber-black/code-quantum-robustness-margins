% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [F, g, psi] = trajectory_value_and_gradient(H_list, S_list, delta, dt, Uf, kind)
%TRAJECTORY_VALUE_AND_GRADIENT Fidelity of delta and its gradient in delta.
%   [F, g, psi] = qrobustness.adversary.trajectory_value_and_gradient( ...
%       H_list, S_list, delta, dt, Uf, kind)
%
%   rho = I/N ('avg') or psi psi' at the arc state ('wc');
%   z = Tr(Uf' U rho), F = |z|,
%   dF/ddelta_k = Re(conj(z) Tr(Uf' dU/ddelta_k rho)) / |z|. Worst case
%   holds the state fixed. Arc-pair cross terms have zero real part, so
%   this is the gradient of cos(L/2) where the arc ends are simple.
%
%   F   - value
%   g   - gradient (tau x 1)
%   psi - arc state ('wc') or []
%
%   Peer of python/src/qrobustness/adversary.py:trajectory_value_and_gradient.

    if nargin < 6; kind = 'avg'; end
    if ~any(strcmp(kind, {'avg', 'wc'}))
        error('qrobustness:adversary:Case', 'case must be ''avg'' or ''wc''.');
    end
    [V, lam, Useg, Pref] = qrobustness.adversary.segments(H_list, S_list, delta, dt);
    tau = numel(H_list);
    N = size(Uf, 1);
    W = Uf' * Pref{end};
    g = zeros(tau, 1);
    if strcmp(kind, 'avg')
        psi = [];
        rho = eye(N) / N;
        z = trace(W) / N;
    else
        [F, psi] = qrobustness.adversary.arc_state(W);
        if F == 0
            return
        end
        rho = psi * psi';
        z = psi' * (W * psi);
    end
    F = abs(z);
    if F == 0
        return
    end
    phase = conj(z) / F;
    T = rho * Uf';
    for k = tau:-1:1
        dU = qrobustness.dU_dmu_exact(V{k}, lam{k}, S_list{k}, dt);
        M = Pref{k} * T;
        g(k) = real(phase * sum(sum(dU .* M.')));
        T = T * Useg{k};
    end
end
