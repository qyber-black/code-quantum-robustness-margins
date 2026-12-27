% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function e = worst_case_channel_error(S, Uf, dnorm)
%WORST_CASE_CHANNEL_ERROR Verified upper bound on e = (1/2) ||S - S_f||_dia, S_f = Uf . Uf'.
%   S     - column-stacked superoperator (N^2 x N^2)
%   Uf    - unitary target (N x N)
%   dnorm - superoperator -> diamond-norm upper bound (default the
%           solver-free qrobustness.lindblad.diamond_norm)
%   e     - upper bound on the half diamond distance; sqrt(1 - F_wc^2) for
%           a unitary channel
%
%   Solver-free bound on the floating difference S - S_f; can be
%   conservative (10 to 20 per cent for qutrit unitary differences).
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_channel_error.

    if nargin < 3 || isempty(dnorm)
        dnorm = @(D) getfield(qrobustness.lindblad.diamond_norm(D), 'value_certified'); %#ok<GFLD>
    end
    if ~ismatrix(S) || ~ismatrix(Uf) || ~isequal(size(S), size(Uf, 1)^2 * [1, 1])
        error('qrobustness:worstcase:Channel', 'S must be N^2 x N^2 for an N x N target.');
    end
    D = S - qrobustness.lindblad.unitary_superop(Uf);
    if ~any(D(:))
        e = 0;
        return
    end
    v = dnorm(D);
    if ~(isscalar(v) && isreal(v) && isfinite(v) && v >= 0)
        error('qrobustness:worstcase:Dnorm', 'dnorm must return a finite nonnegative upper bound.');
    end
    e = 0.5 * v;
end
