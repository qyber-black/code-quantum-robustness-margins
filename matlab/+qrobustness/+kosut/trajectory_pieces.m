% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function pc = trajectory_pieces(H_list, S_list, dt, q)
%TRAJECTORY_PIECES Interaction-picture data of the structures on q pieces per interval.
%   pc = qrobustness.kosut.trajectory_pieces(H_list, S_list, dt, q)
%
%   Eigenbasis H_k = V diag(lam) V': A(t_{k-1} + s) = Y(s)' Sp Y(s),
%   Y(s) = diag(conj d(s)) W, d(s) = exp(i lam s), W = V' P_{k-1},
%   Sp = V' S_k V. Piece i of interval k is [i h, (i + 1) h],
%   h = dt / q (default q = 16); integral of A is Y(i h)' K Y(i h),
%   K = Sp .* (h exp(i Z) sin(Z) / Z), Z_mn = h (lam_m - lam_n) / 2.
%   Fields: T, dt, q, h, N, W, K, Sp, lam (cells per interval), lo, hi
%   (extreme eigenvalues of each S_k), ph0 and phm (q x N matrices
%   conj d(i h) and conj d(i h + h / 2)), sign_tol (1e-9 times the
%   largest |lo|, |hi|).
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_pieces.

    if nargin < 4 || isempty(q); q = 16; end
    tau = numel(H_list);
    N = size(H_list{1}, 1);
    h = dt / q;
    P = eye(N);
    pc = struct('T', tau * dt, 'dt', dt, 'q', q, 'h', h, 'N', N);
    pc.W = cell(1, tau);
    pc.K = cell(1, tau);
    pc.Sp = cell(1, tau);
    pc.lam = cell(1, tau);
    pc.ph0 = cell(1, tau);
    pc.phm = cell(1, tau);
    pc.lo = zeros(tau, 1);
    pc.hi = zeros(tau, 1);
    s = (0:q - 1).' * h;
    for k = 1:tau
        H = H_list{k};
        S = S_list{k};
        [V, D] = eig((H + H') / 2);
        lam = real(diag(D));
        Z = 0.5 * h * (lam - lam.');
        sinc = ones(N);
        nz = Z ~= 0;
        sinc(nz) = sin(Z(nz)) ./ Z(nz);
        sp = V' * S * V;
        pc.W{k} = V' * P;
        pc.Sp{k} = sp;
        pc.K{k} = sp .* (h * exp(1i * Z) .* sinc);
        pc.lam{k} = lam;
        pc.ph0{k} = exp(-1i * s * lam.');
        pc.phm{k} = exp(-1i * (s + 0.5 * h) * lam.');
        ev = eig((S + S') / 2);
        pc.lo(k) = min(real(ev));
        pc.hi(k) = max(real(ev));
        P = V * diag(exp(-1i * dt * lam)) * V' * P;
    end
    pc.sign_tol = 1e-9 * max(max(abs(pc.lo)), max(abs(pc.hi)));
end
