% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function b = worst_case_channel_budget(S0, Uf, FT, dnorm)
%WORST_CASE_CHANNEL_BUDGET Budget e_T - e(S0) with e_T = sqrt(1 - F_T^2), e(S0) bounded above.
%   S0    - nominal superoperator (N^2 x N^2)
%   Uf    - unitary target (N x N)
%   FT    - worst-case amplitude threshold, 0 < FT <= 1
%   dnorm - passed to worst_case_channel_error (default solver-free)
%   b     - a channel Phi with (1/2) ||Phi - Phi_0||_dia <= b has
%           e(Phi) <= e_T. For a unitary channel this is F_wc >= F_T.
%           Negative when the nominal is not certified.
%
%   Deprecated: e <= sqrt(1 - F_T^2) differs from F_wcch >= F_T^2. Use
%   worst_case_rate_radius with worst_case_channel_fidelity or
%   worst_case_channel_lower.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_channel_budget.

    warning('qrobustness:worstcase:Deprecated', ...
            'worst_case_channel_budget is deprecated; use worst_case_rate_radius.');
    if nargin < 4
        dnorm = [];
    end
    if ~(FT > 0 && FT <= 1)
        error('qrobustness:worstcase:Threshold', 'FT must satisfy 0 < FT <= 1.');
    end
    b = sqrt(1 - FT * FT) - qrobustness.worstcase.worst_case_channel_error(S0, Uf, dnorm);
end
