% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function avg = time_averaged_structure(H_list, dH_list, dt)
%TIME_AVERAGED_STRUCTURE <Htil> = T^-1 int_0^T U_0(t)' Hhat(t) U_0(t) dt in closed form.
%   avg = qrobustness.kosut.time_averaged_structure(H_list, dH_list, dt)
%
%   Peer of python/src/qrobustness/kosut.py:time_averaged_structure.

    tau = numel(H_list);
    N = size(H_list{1}, 1);
    P = eye(N);
    acc = zeros(N);
    for k = 1:tau
        [V, D] = eig((H_list{k} + H_list{k}') / 2);
        lam = real(diag(D));
        Y = 0.5 * dt * (lam - lam.');
        S = ones(size(Y));
        nz = (Y ~= 0);
        S(nz) = sin(Y(nz)) ./ Y(nz);
        W = dt * exp(1i * Y) .* S;
        M = V * ((V' * dH_list{k} * V) .* W) * V';
        acc = acc + P' * M * P;
        P = V * diag(exp(-1i * dt * lam)) * V' * P;
    end
    avg = acc / (tau * dt);
end
