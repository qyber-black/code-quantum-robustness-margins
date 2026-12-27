% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function fn = make_multiparam_fidelity_fn(H0, H1, H2, u1, u2, Uf, dt, structures)
%MAKE_MULTIPARAM_FIDELITY_FN Gate fidelity as a function of a relative-amplitude vector mu.
%   fn = qrobustness.multiparam.make_multiparam_fidelity_fn(H0, H1, H2, u1,
%       u2, Uf, dt, structures)
%
%   With all three structures the interval Hamiltonians are
%   H^(k)(mu) = H0 (1 + mu_1) + u1_k H1 (1 + mu_2) + u2_k H2 (1 + mu_3).
%
%   H0, H1, H2 - drift and two control Hamiltonians
%   u1, u2     - piecewise-constant control amplitudes (tau each)
%   Uf         - target unitary
%   dt         - interval length Delta
%   structures - which of 'H0', 'H1', 'H2' the components of mu perturb,
%                in order; others unperturbed (default {'H0','H1','H2'})
%   fn         - handle mu -> gate fidelity
%
%   Peer of python/src/qrobustness/multiparam.py:make_multiparam_fidelity_fn.

    if nargin < 8 || isempty(structures); structures = {'H0', 'H1', 'H2'}; end
    u1 = double(u1(:)).';
    u2 = double(u2(:)).';
    i0 = find(strcmp(structures, 'H0'));
    i1 = find(strcmp(structures, 'H1'));
    i2 = find(strcmp(structures, 'H2'));
    fn = @(mu) fidelity(mu, H0, H1, H2, u1, u2, Uf, dt, i0, i1, i2);
end

function F = fidelity(mu, H0, H1, H2, u1, u2, Uf, dt, i0, i1, i2)
%FIDELITY The gate fidelity at mu, summed in the order of the Python peer.
    d0 = component(mu, i0);
    d1 = component(mu, i1);
    d2 = component(mu, i2);
    tau = numel(u1);
    H_list = cell(1, tau);
    for k = 1:tau
        H_list{k} = H0 * (1 + d0) + (u1(k) * H1) * (1 + d1) + (u2(k) * H2) * (1 + d2);
    end
    F = qrobustness.gate_fidelity(qrobustness.propagator(H_list, dt), Uf);
end

function d = component(mu, i)
%COMPONENT mu(i), or 0 when the structure is not perturbed.
    if isempty(i)
        d = 0;
    else
        d = mu(i);
    end
end
