% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [F, tol] = fidelity_cross_check(H_list, dt, Uf)
%FIDELITY_CROSS_CHECK Gate fidelity with an allowance from two propagator routes.
%   H_list - cell array of interval Hamiltonians
%   dt     - interval length
%   Uf     - target gate
%   F      - fidelity through the expm route (qrobustness.propagator)
%   tol    - |F_expm - F_eig| + unitarity defect of the expm product + 100 eps
%
%   tol is a rounding allowance; engines may disagree beyond 1e-13.
%
%   Peer of python/src/qrobustness/verify.py:fidelity_cross_check.

    U1 = qrobustness.propagator(H_list, dt);
    U2 = eye(size(U1, 1));
    for k = 1:numel(H_list)
        [V, lam] = qrobustness.segment_eig(H_list{k});
        U2 = qrobustness.segment_propagator(V, lam, dt) * U2;
    end
    F = qrobustness.gate_fidelity(U1, Uf);
    F2 = qrobustness.gate_fidelity(U2, Uf);
    tol = abs(F - F2) + qrobustness.verify.unitarity_defect(U1) + 100 * eps;
end
