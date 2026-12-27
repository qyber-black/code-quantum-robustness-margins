% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function pieces = interaction_pieces(H_list, Hhat_lists, dt, q)
%INTERACTION_PIECES Interaction-picture structures on q pieces of each interval.
%   H_list     - cell{tau} of nominal interval Hamiltonians
%   Hhat_lists - cell{p}{tau} of structures
%   dt         - interval length, scalar or one per interval
%   q          - pieces per interval (positive integer)
%   pieces     - time-ordered: interval, h, mid, half, whole
%                (N x N x p: G_j at midpoint, integral over first half
%                and over the piece), fro, spec (||Hbar_j||_F,
%                ||Hbar_j||_2), deriv (||[H_0, H_j]||_F)
%
%   G_j(t) = U_0(t)' Hbar_j U_0(t) varies in an interval unless the
%   structure commutes with the nominal Hamiltonian.
%
%   Peer of python/src/qrobustness/lengthspace.py:interaction_pieces.

    if ~(isscalar(q) && q >= 1 && q == floor(q))
        error('qrobustness:chord:q', 'q must be a positive integer.');
    end
    tau = numel(H_list);
    p = numel(Hhat_lists);
    if tau == 0 || p == 0 || any(cellfun(@numel, Hhat_lists) ~= tau)
        error('qrobustness:chord:Structures', 'Require structures on every nominal interval.');
    end
    dts = dt(:)' .* ones(1, tau);
    if any(~isfinite(dts) | dts < 0)
        error('qrobustness:chord:Durations', 'Durations must be finite and nonnegative.');
    end
    N = size(H_list{1}, 1);
    U = eye(N);
    pieces = struct('interval', {}, 'h', {}, 'mid', {}, 'half', {}, 'whole', {}, ...
                    'fro', {}, 'spec', {}, 'deriv', {});
    for k = 1:tau
        H = H_list{k};
        [V, lam] = qrobustness.segment_eig(H);
        lam = lam(:);
        omega = lam - lam.';
        X = zeros(N, N, p);
        fro = zeros(1, p);
        spec = zeros(1, p);
        deriv = zeros(1, p);
        for j = 1:p
            S = Hhat_lists{j}{k};
            B = S - trace(S) / N * eye(N);
            X(:, :, j) = V' * B * V;
            fro(j) = norm(B, 'fro');
            spec(j) = norm(B, 2);
            deriv(j) = norm(H * S - S * H, 'fro');
        end
        W = V' * U;
        h = dts(k) / q;
        for i = 0:q - 1
            t1 = i * h;
            tm = (i + 0.5) * h;
            t2 = (i + 1) * h;
            phase_mid = exp(1i * omega * tm);
            half = phase_integral(omega, t1, tm);
            whole = phase_integral(omega, t1, t2);
            mid_m = zeros(N, N, p);
            half_m = zeros(N, N, p);
            whole_m = zeros(N, N, p);
            for j = 1:p
                mid_m(:, :, j) = W' * (X(:, :, j) .* phase_mid) * W;
                half_m(:, :, j) = W' * (X(:, :, j) .* half) * W;
                whole_m(:, :, j) = W' * (X(:, :, j) .* whole) * W;
            end
            pieces(end + 1) = struct('interval', k, 'h', h, 'mid', mid_m, ...
                'half', half_m, 'whole', whole_m, 'fro', fro, 'spec', spec, ...
                'deriv', deriv); %#ok<AGROW>
        end
        U = qrobustness.segment_propagator(V, lam, dts(k)) * U;
    end
end

function P = phase_integral(omega, t1, t2)
    % Entrywise int_t1^t2 exp(1i omega t) dt without cancellation.
    half = 0.5 * omega * (t2 - t1);
    sinc = ones(size(half));
    nz = half ~= 0;
    sinc(nz) = sin(half(nz)) ./ half(nz);
    P = (t2 - t1) * exp(0.5i * omega * (t1 + t2)) .* sinc;
end
