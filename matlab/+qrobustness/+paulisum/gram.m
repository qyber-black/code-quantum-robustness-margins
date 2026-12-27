% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function Q = gram(ops)
%GRAM Normalised traceless Gram matrix Q_ij = Re Tr(Hbar_i Hbar_j)/N of p Pauli sums.
%   ops - cell{p} of Pauli sums on the same number of qubits
%   Q   - p-by-p, the sum of c_ia c_ja over the common non-identity labels
%
%   Each entry runs over the smaller sum, as gram_cost counts.
%
%   Peer of python/src/qrobustness/paulisum.py:gram.

    p = numel(ops);
    bars = cell(1, p);
    n = [];
    for j = 1:p
        bars{j} = qrobustness.paulisum.traceless_part(ops{j});
        if ~isempty(bars{j}.labels)
            m = numel(bars{j}.labels{1});
            if ~isempty(n) && m ~= n
                error('qrobustness:paulisum:Qubits', 'all operators must act on the same number of qubits.');
            end
            n = m;
        end
    end
    Q = zeros(p, p);
    for i = 1:p
        for j = i:p
            [a, b] = smaller_first(bars{i}, bars{j});
            g = 0;
            if ~isempty(a.labels) && ~isempty(b.labels)
                [~, ia, ib] = intersect(a.labels, b.labels);
                for t = 1:numel(ia)
                    g = g + a.coeffs(ia(t)) * b.coeffs(ib(t));
                end
            end
            Q(i, j) = g;
            Q(j, i) = g;
        end
    end
end

function [a, b] = smaller_first(x, y)
    if numel(x.labels) <= numel(y.labels)
        a = x;
        b = y;
    else
        a = y;
        b = x;
    end
end
