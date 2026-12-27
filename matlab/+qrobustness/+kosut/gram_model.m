% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function model = gram_model(H_list, dH_list, dt, q)
%GRAM_MODEL Data of the trajectory Gram bound, evaluable at a constant shift.
%   model = qrobustness.kosut.gram_model(H_list, dH_list, dt, q)
%
%   Python GramModel fields: gram (real Gram matrix of midpoint
%   traceless interaction-picture values, q pieces per interval,
%   default 8), taus (trace part tau_k of each piece), corr (slope
%   correction), h, q, N, dt, T, s_b (sum |gram|), and value.
%   model.value(d) is trajectory_gram_bound for Hhat^(k) - d I.
%   Shifting by -d I leaves traceless parts and the Gram matrix
%   unchanged and replaces tau_k by tau_k - d.
%
%   Peer of python/src/qrobustness/kosut.py:gram_model.

    if nargin < 4 || isempty(q); q = 8; end
    tau = numel(H_list);
    N = size(H_list{1}, 1);
    h = dt / q;
    T = tau * dt;
    P = eye(N);
    mids = zeros(tau * q, N * N);
    taus = zeros(tau * q, 1);
    slope = 0;
    norms = 0;
    idx = 0;
    for k = 1:tau
        H = H_list{k};
        A = dH_list{k};
        [V, D] = eig((H + H') / 2);
        lam = real(diag(D));
        t_k = real(trace(A)) / N;
        B = A - t_k * eye(N);
        Bv = V' * B * V;
        W = V' * P;
        deriv = norm(H * A - A * H, 'fro');
        fro = norm(B, 'fro');
        for i = 0:q - 1
            ph = exp(1i * (i + 0.5) * h * lam);
            X = W' * (Bv .* (ph * ph')) * W;
            idx = idx + 1;
            mids(idx, :) = reshape(X, 1, []);
            taus(idx) = t_k;
            slope = slope + deriv * h * h;
            norms = norms + fro * h;
        end
        P = V * diag(exp(-1i * dt * lam)) * V' * P;
    end
    gram = real(conj(mids) * mids.');
    corr = 0.5 * slope * norms;
    s_b = sum(abs(gram(:)));
    model = struct('gram', gram, 'taus', taus, 'corr', corr, 'h', h, 'q', q, ...
        'N', N, 'dt', dt, 'T', T, 's_b', s_b);
    model.value = @(d) gram_value(model, d);
end

function w = gram_value(m, d)
%GRAM_VALUE Gram bound for structures shifted by -d I.
    if nargin < 2 || isempty(d); d = 0; end
    taus = m.taus - d;
    g_b = m.h * m.h * m.s_b + m.corr;
    full = m.gram + m.N * (taus * taus.');
    g_a = m.h * m.h * sum(abs(full(:))) + m.corr;
    kappa = sqrt((m.N - 1) / m.N);
    b1 = kappa * sqrt(g_b) + m.dt * sum(abs(taus)) / m.q;
    b2 = sqrt(g_a);
    w = min(b1, b2) / m.T;
end
