% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function c = gram_cost(op_lists)
%GRAM_COST Counts of the work interval_grams does and the numbers it stores.
%   op_lists - cell{p}{tau} of Pauli sums
%   c        - lookups (smaller sum size per entry), products (common
%              labels per entry), entries (tau p (p + 1)/2), terms
%              (non-identity coefficients held), stored (terms + tau p^2)
%
%   Peer of python/src/qrobustness/paulisum.py:gram_cost.

    p = numel(op_lists);
    tau = numel(op_lists{1});
    lookups = 0;
    products = 0;
    terms = 0;
    for k = 1:tau
        bars = cell(1, p);
        for j = 1:p
            bars{j} = qrobustness.paulisum.traceless_part(op_lists{j}{k});
            terms = terms + numel(bars{j}.labels);
        end
        for i = 1:p
            for j = i:p
                a = bars{i}.labels;
                b = bars{j}.labels;
                lookups = lookups + min(numel(a), numel(b));
                if ~isempty(a) && ~isempty(b)
                    products = products + numel(intersect(a, b));
                end
            end
        end
    end
    c = struct('lookups', lookups, 'products', products, ...
        'entries', tau * p * (p + 1) / 2, 'terms', terms, 'stored', terms + tau * p * p);
end
