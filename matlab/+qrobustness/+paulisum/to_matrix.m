% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function M = to_matrix(op, n)
%TO_MATRIX Dense 2^n-by-2^n matrix of a Pauli sum (validation on small n only).
%   op - Pauli sum
%   n  - number of qubits; required for the empty sum
%
%   P |b> = i^nY (-1)^popcount(b & z) |b xor x>, x the mask of X and Y
%   factors, z that of Z and Y. Qubit 1 is the most significant bit.
%
%   Peer of python/src/qrobustness/paulisum.py:to_matrix.

    m = [];
    if ~isempty(op.labels); m = numel(op.labels{1}); end
    if nargin < 2 || isempty(n)
        if isempty(m)
            error('qrobustness:paulisum:Qubits', 'give n for the empty Pauli sum.');
        end
        n = m;
    elseif ~isempty(m) && m ~= n
        error('qrobustness:paulisum:Qubits', 'operator acts on %d qubits, not %d.', m, n);
    end
    N = 2^n;
    cols = (0:N - 1).';
    phases = [1, 1i, -1, -1i];
    M = zeros(N, N);
    for a = 1:numel(op.labels)
        label = op.labels{a};
        xmask = 0;
        zmask = 0;
        for q = 1:n
            bit = 2^(n - q);
            if any(label(q) == 'XY'); xmask = xmask + bit; end
            if any(label(q) == 'ZY'); zmask = zmask + bit; end
        end
        ny = sum(label == 'Y');
        parity = zeros(N, 1);
        masked = bitand(cols, zmask);
        while any(masked)
            parity = bitxor(parity, bitand(masked, 1));
            masked = bitshift(masked, -1);
        end
        idx = bitxor(cols, xmask) + 1 + N * cols;
        M(idx) = M(idx) + op.coeffs(a) * phases(mod(ny, 4) + 1) * (1 - 2 * parity);
    end
end
