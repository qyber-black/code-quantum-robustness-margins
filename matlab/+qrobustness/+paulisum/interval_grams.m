% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function grams = interval_grams(op_lists)
%INTERVAL_GRAMS Per-interval Gram matrices Q^(k) from Pauli coefficients.
%   op_lists - cell{p}{tau}; op_lists{j}{k} is structure j on interval k
%   grams    - cell{tau} of p-by-p matrices, for
%              qrobustness.lengthspace.path_gauge
%
%   Peer of qrobustness.lengthspace.interval_grams(..., true, true) on
%   the matrices of the same sums, and of
%   python/src/qrobustness/paulisum.py:interval_grams.

    [p, tau] = check_lists(op_lists);
    grams = cell(1, tau);
    for k = 1:tau
        ops = cell(1, p);
        for j = 1:p
            ops{j} = op_lists{j}{k};
        end
        grams{k} = qrobustness.paulisum.gram(ops);
    end
end

function [p, tau] = check_lists(op_lists)
    p = numel(op_lists);
    if p == 0
        error('qrobustness:paulisum:Structures', 'require at least one structure.');
    end
    tau = numel(op_lists{1});
    if tau == 0 || any(cellfun(@numel, op_lists) ~= tau)
        error('qrobustness:paulisum:Structures', 'require structures on every interval.');
    end
end
