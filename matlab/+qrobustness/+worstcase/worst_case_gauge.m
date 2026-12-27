% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function g = worst_case_gauge(Hhat_lists, dt)
%WORST_CASE_GAUGE Worst-case path gauge C_wc(x) = sum_k dt_k ||sum_j x_j H_j^(k)||_c.
%   Hhat_lists - cell{p}{tau} of Hermitian structures; trace part
%                removed (it changes no half spread)
%   dt         - interval length, scalar or one per interval
%   g          - struct with structures (N x N x p x tau, traceless), dts
%                and p, used by the worst_case_gauge_* functions
%
%   C_wc is a convex seminorm without a Gram form. From a centre of
%   amplitude F_nu, F_wc >= F_T while C_wc of the displacement stays
%   within arccos F_T - arccos F_nu.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_gauge.

    p = numel(Hhat_lists);
    if p == 0
        error('qrobustness:worstcase:Structures', 'Require at least one structure.');
    end
    tau = numel(Hhat_lists{1});
    if tau == 0 || any(cellfun(@numel, Hhat_lists) ~= tau)
        error('qrobustness:worstcase:Structures', 'Require structures on every interval.');
    end
    if ~(isscalar(dt) || numel(dt) == tau) || ~isreal(dt) || any(~isfinite(dt(:)) | dt(:) < 0)
        error('qrobustness:worstcase:Durations', 'Durations must be finite and nonnegative.');
    end
    dts = dt(:).' .* ones(1, tau);
    N = size(Hhat_lists{1}{1}, 1);
    S = zeros(N, N, p, tau);
    for k = 1:tau
        for j = 1:p
            S(:, :, j, k) = qrobustness.traceless(Hhat_lists{j}{k});
        end
    end
    g = struct('structures', S, 'dts', dts, 'p', p);
end
