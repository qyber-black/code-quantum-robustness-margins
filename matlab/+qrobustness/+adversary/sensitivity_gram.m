% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function G = sensitivity_gram(H_list, S_list, dt)
%SENSITIVITY_GRAM Toggling-frame Gram matrix G_kl = Re Tr(Abar_k Abar_l)/N at delta = 0.
%   G = qrobustness.adversary.sensitivity_gram(H_list, S_list, dt)
%
%   A_k = i U_0' dU/ddelta_k is interval k's first-order Hermitian
%   generator; Abar_k is its traceless part. Leading eigenvectors of G
%   point to sign patterns that accumulate coherently. G is tau x tau,
%   symmetric positive semidefinite.
%
%   Peer of python/src/qrobustness/adversary.py:sensitivity_gram.

    tau = numel(H_list);
    [V, lam, ~, Pref] = qrobustness.adversary.segments(H_list, S_list, zeros(tau, 1), dt);
    N = size(H_list{1}, 1);
    rows = zeros(tau, N * N);
    for k = 1:tau
        A = 1i * (Pref{k + 1}' * qrobustness.dU_dmu_exact(V{k}, lam{k}, S_list{k}, dt) * Pref{k});
        A = A - (trace(A) / N) * eye(N);
        rows(k, :) = reshape(A.', 1, []);
    end
    G = real(rows * rows') / N;
    G = 0.5 * (G + G.');
end
