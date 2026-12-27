% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function theta = worst_case_angle(U, Uf)
%WORST_CASE_ANGLE Worst-case angle theta_wc = arccos F_wc, computed from the arc directly.
%   U, Uf - achieved and target unitaries (N x N)
%   theta - half the shortest arc holding the spectrum of Uf' U, or pi/2
%           when 0 lies in the numerical range
%
%   Eigenvalues from the complex Schur form of W = Uf' U, projected
%   onto the unit circle by their angles. ||W' W - I||_F/sqrt(N) is
%   required to be at most 1e-8.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_angle.

    if ~ismatrix(U) || ~ismatrix(Uf) || isempty(U) || size(U, 1) ~= size(U, 2) ...
            || ~isequal(size(U), size(Uf))
        error('qrobustness:worstcase:Shape', 'U and Uf must be nonempty square matrices of the same size.');
    end
    if any(~isfinite(U(:))) || any(~isfinite(Uf(:)))
        error('qrobustness:worstcase:Finite', 'U and Uf must be finite.');
    end
    W = Uf' * U;
    N = size(W, 1);
    if ~(norm(W' * W - eye(N), 'fro') / sqrt(N) <= 1e-8)
        error('qrobustness:worstcase:Unitary', 'U and Uf must be unitary.');
    end
    [~, T] = schur(complex(W), 'complex');
    a = sort(angle(diag(T)));
    gap = 2 * pi - (a(end) - a(1));
    if N > 1
        gap = max(gap, max(diff(a)));
    end
    if gap <= pi
        theta = pi / 2;
    else
        theta = 0.5 * (2 * pi - gap);
    end
end
