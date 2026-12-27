% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function op = pauli_sum(labels, coeffs)
%PAULI_SUM Canonical Hermitian Pauli sum from labels and real coefficients.
%   labels - char labels over IXYZ, qubit 1 leftmost, equal length
%            (a single char label is accepted)
%   coeffs - real, finite coefficients, one per label
%   op     - struct with labels (1 x m cell, sorted, unique) and coeffs
%            (1 x m, nonzero); repeated labels are added
%
%   Peer of python/src/qrobustness/paulisum.py:pauli_sum.

    if ischar(labels); labels = {labels}; end
    labels = reshape(labels, 1, []);
    coeffs = reshape(coeffs, 1, []);
    if numel(labels) ~= numel(coeffs)
        error('qrobustness:paulisum:Size', 'give one coefficient per label.');
    end
    if ~isnumeric(coeffs) || ~isreal(coeffs) || ~all(isfinite(coeffs))
        error('qrobustness:paulisum:Coefficient', 'coefficients must be real and finite.');
    end
    n = [];
    for a = 1:numel(labels)
        n = check_label(labels{a}, n);
    end
    if isempty(labels)
        op = struct('labels', {cell(1, 0)}, 'coeffs', zeros(1, 0));
        return
    end
    [u, ~, idx] = unique(labels);
    c = zeros(1, numel(u));
    for a = 1:numel(labels)
        c(idx(a)) = c(idx(a)) + double(coeffs(a));
    end
    keep = c ~= 0;
    op = struct('labels', {reshape(u(keep), 1, [])}, 'coeffs', c(keep));
end

function n = check_label(label, n)
    if ~ischar(label) || isempty(label) || ~all(ismember(label, 'IXYZ'))
        error('qrobustness:paulisum:Label', 'a Pauli label is a nonempty string over IXYZ.');
    end
    if ~isempty(n) && numel(label) ~= n
        error('qrobustness:paulisum:Label', 'label %s does not have %d qubits.', label, n);
    end
    n = numel(label);
end
