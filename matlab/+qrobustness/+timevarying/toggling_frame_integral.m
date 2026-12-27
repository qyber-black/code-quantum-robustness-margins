% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function T = toggling_frame_integral(H_list, dHhat_list, dt)
%TOGGLING_FRAME_INTEGRAL Toggling-frame integral int_0^tf U_S(t)' Hbar(t) U_S(t) dt of a structure.
%   H_list     - cell array of tau nominal interval Hamiltonians
%   dHhat_list - tau structures; traceless parts are used
%   dt         - interval length
%   T          - N-by-N matrix, exact for piecewise-constant Hamiltonians
%                (eigenbasis divided differences)
%
%   Peer of python/src/qrobustness/timevarying.py:toggling_frame_integral.

    if numel(H_list) ~= numel(dHhat_list)
        error('qrobustness:timevarying:length', 'H_list and dHhat_list must have the same length');
    end
    N = size(H_list{1}, 1);
    T = zeros(N);
    U = eye(N);
    for k = 1:numel(H_list)
        [V, lam] = qrobustness.segment_eig(H_list{k});
        dHbar = dHhat_list{k};
        dHbar = dHbar - (trace(dHbar) / N) * eye(N);
        lam = lam(:);
        X = 0.5 * dt * (lam - lam.');
        sinc = ones(size(X));
        nz = X ~= 0;
        sinc(nz) = sin(X(nz)) ./ X(nz);
        Phi = dt * exp(1i * X) .* sinc;
        seg = V * ((V' * dHbar * V) .* Phi) * V';
        T = T + U' * seg * U;
        U = qrobustness.segment_propagator(V, lam, dt) * U;
    end
end
