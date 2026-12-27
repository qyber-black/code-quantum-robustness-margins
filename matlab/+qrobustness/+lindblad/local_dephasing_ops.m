% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function ops = local_dephasing_ops(n_qubits)
%LOCAL_DEPHASING_OPS Pauli Z on each qubit of an n-qubit register (see local_ops).
%   n_qubits - number of qubits, >= 1
%   ops      - 1 x n_qubits cell array of the embedded sigma_z
%
%   Peer of python/src/qrobustness/lindblad.py:local_dephasing_ops.

    ops = qrobustness.lindblad.local_ops([1, 0; 0, -1], n_qubits);
end
