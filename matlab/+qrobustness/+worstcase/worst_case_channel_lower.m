% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function F = worst_case_channel_lower(S, U0, Uf, dnorm)
%WORST_CASE_CHANNEL_LOWER Continuation lower bound F_wc(U0)^2 - (1/2) ||Phi o U0^-1 - id||_dia on F_wcch.
%   S     - superoperator of Phi (N^2 x N^2)
%   U0    - unitary nominal, the channel at zero rate (N x N)
%   Uf    - unitary target (N x N)
%   dnorm - superoperator -> diamond-norm upper bound (default the closed
%           form for -1i*[B, .], otherwise the solver-free bound)
%   F     - lower bound on F_wcch(Phi)
%
%   Psi = Phi o (U0 . U0')^-1, phi = (U0 kron I) psi,
%   F(psi) = |<phi|W|phi>|^2 + <phi|W (Psi - id)(phi phi') W'|phi>,
%   W = (Uf U0') kron I. Second term >= -(1/2) ||Psi - id||_dia. Right
%   composition with a unitary channel preserves the diamond norm, so
%   the bound uses S - S_U0.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_channel_lower.

    if nargin < 4
        dnorm = [];
    end
    if ~ismatrix(S) || ~ismatrix(U0) || ~isequal(size(S), size(U0, 1)^2 * [1, 1])
        error('qrobustness:worstcase:Channel', 'S must be N^2 x N^2 for an N x N nominal.');
    end
    F = qrobustness.worstcase.worst_case_channel_fidelity(U0, Uf);
    D = S - qrobustness.lindblad.unitary_superop(U0);
    if ~any(D(:))
        return
    end
    % (1/2) ||D||_dia: diamond gauge of one unit-length interval.
    F = F - qrobustness.worstcase.worst_case_diamond_gauge({{D}}, 1, 'x', 1, 'dnorm', dnorm);
end
