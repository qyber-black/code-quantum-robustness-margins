% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function B = traceless_hermitian_basis(N)
%TRACELESS_HERMITIAN_BASIS Orthonormal basis of the traceless Hermitian N x N matrices.
%   B - N x N x (N^2 - 1), orthonormal for Re Tr(A' B): off-diagonal
%       symmetric and antisymmetric pairs scaled by 1/sqrt(2), then
%       normalised generalised Gell-Mann diagonals
%
%   Peer of python/src/qrobustness/timevarying.py:traceless_hermitian_basis.

    B = zeros(N, N, N * N - 1);
    n = 0;
    for a = 1:N
        for b = a + 1:N
            n = n + 1;
            B(a, b, n) = 1 / sqrt(2);
            B(b, a, n) = 1 / sqrt(2);
            n = n + 1;
            B(a, b, n) = -1i / sqrt(2);
            B(b, a, n) = 1i / sqrt(2);
        end
    end
    for ell = 1:N - 1
        n = n + 1;
        D = zeros(N);
        D(1:ell, 1:ell) = eye(ell);
        D(ell + 1, ell + 1) = -ell;
        B(:, :, n) = D / sqrt(ell * (ell + 1));
    end
end
