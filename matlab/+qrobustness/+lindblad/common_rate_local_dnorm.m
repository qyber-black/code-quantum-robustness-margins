% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = common_rate_local_dnorm(n_qubits)
%COMMON_RATE_LOCAL_DNORM Diamond norm 2n of sum_q D[V_q] for local dephasing or amplitude damping.
%   Exact closed form for V_q = sigma_z^(q) or sigma_-^(q) on n qubits
%   (xQRM paper, common-rate diamond norms). No SDP.
%   n_qubits - number of qubits, >= 1
%   r        - struct as qrobustness.lindblad.diamond_norm with value =
%              value_certified = raw = 2n, gap 0, feas_shift 0, status
%              'analytic' and solver 'closed_form_2n'
%
%   Peer of python/src/qrobustness/lindblad.py:common_rate_local_dnorm.

    if n_qubits < 1
        error('qrobustness:lindblad:nQubits', 'n_qubits must be >= 1');
    end
    v = 2 * n_qubits;
    r = struct('value', v, 'raw', v, 'gap', 0, 'status', 'analytic', ...
               'value_certified', v, 'feas_shift', 0, 'solver', 'closed_form_2n');
end
