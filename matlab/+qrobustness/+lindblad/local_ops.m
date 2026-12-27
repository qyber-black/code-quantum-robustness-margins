% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function ops = local_ops(op, n_qubits)
%LOCAL_OPS Single-qubit operator embedded on each site of an n-qubit register.
%   op       - 2 x 2 single-qubit operator
%   n_qubits - number of qubits, >= 1
%   ops      - 1 x n_qubits; ops{q} = I x .. x op x .. x I, op on site q
%              (site 1 leftmost Kronecker factor)
%
%   Peer of python/src/qrobustness/lindblad.py:local_ops.

    if n_qubits < 1
        error('qrobustness:lindblad:nQubits', 'n_qubits must be >= 1');
    end
    ops = cell(1, n_qubits);
    for q = 1:n_qubits
        M = 1;
        for site = 1:n_qubits
            if site == q
                M = kron(M, op);
            else
                M = kron(M, eye(2));
            end
        end
        ops{q} = M;
    end
end
