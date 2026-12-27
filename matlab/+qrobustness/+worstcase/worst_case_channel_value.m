% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function F = worst_case_channel_value(S, Uf, psi)
%WORST_CASE_CHANNEL_VALUE Channel fidelity of Phi at an explicit input with an ancilla.
%   S   - column-stacked superoperator of Phi (N^2 x N^2)
%   Uf  - unitary target (N x N)
%   psi - N-vector or N x n_anc: input sum_a psi(:, a) kron |a>,
%         normalised here
%   F   - <psi| (Uf kron I)' (Phi kron id)(|psi><psi|) (Uf kron I) |psi>
%         = Tr(S_f' S kron(conj(R), R)), R = psi psi' / ||psi||_F^2.
%         An upper bound on F_wcch(Phi)
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_channel_value.

    N = size(Uf, 1);
    if ~ismatrix(S) || ~ismatrix(Uf) || N == 0 || size(Uf, 2) ~= N || ~isequal(size(S), N^2 * [1, 1])
        error('qrobustness:worstcase:Channel', 'S must be N^2 x N^2 for an N x N target.');
    end
    X = reshape(psi, N, []);
    if ~all(isfinite(X(:))) || ~any(X(:))
        error('qrobustness:worstcase:Input', 'psi must be finite and nonzero.');
    end
    T = qrobustness.lindblad.unitary_superop(Uf)' * S;
    R = (X * X') / real(X(:)' * X(:));
    P = zeros(N);
    for i = 1:N
        for k = 1:N
            P = P + conj(R(k, i)) * T((i - 1) * N + (1:N), (k - 1) * N + (1:N));
        end
    end
    F = real(trace(P * R));
end
