% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [w, s, exact] = separable_weights(op_lists, dt)
%SEPARABLE_WEIGHTS Average-case and worst-case separable weights per structure.
%   op_lists - cell{p}{tau} of Pauli sums
%   dt       - interval duration, scalar or one per interval (finite, >= 0)
%   w        - 1 x p, w_j = sum_k dt_k ||Hbar_j^(k)||_F/sqrt(N) (exact)
%   s        - 1 x p, sum_k dt_k times half_spread_bound: upper bound
%              on the separable half-spread weight, so a radius from it
%              is still certified
%   exact    - 1 x p logical, true where every interval operator has at
%              most one non-identity label (s_j is then the weight itself)
%
%   Peer of python/src/qrobustness/paulisum.py:separable_weights.

    p = numel(op_lists);
    if p == 0
        error('qrobustness:paulisum:Structures', 'require at least one structure.');
    end
    tau = numel(op_lists{1});
    if tau == 0 || any(cellfun(@numel, op_lists) ~= tau)
        error('qrobustness:paulisum:Structures', 'require structures on every interval.');
    end
    dts = dt(:).';
    if isscalar(dts); dts = repmat(dts, 1, tau); end
    if numel(dts) ~= tau || ~all(isfinite(dts)) || any(dts < 0)
        error('qrobustness:paulisum:Durations', 'durations must be finite and nonnegative.');
    end
    w = zeros(1, p);
    s = zeros(1, p);
    exact = true(1, p);
    for j = 1:p
        for k = 1:tau
            op = op_lists{j}{k};
            w(j) = w(j) + dts(k) * qrobustness.paulisum.choi_speed(op);
            [b, ok] = qrobustness.paulisum.half_spread_bound(op);
            s(j) = s(j) + dts(k) * b;
            exact(j) = exact(j) && ok;
        end
    end
end
