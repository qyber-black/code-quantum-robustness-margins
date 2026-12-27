% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +PAULISUM  Gram data and separable weights of Hermitian Pauli sums, without matrices.
%   Pauli sum: labels (sorted char over IXYZ, qubit 1 leftmost) and
%   coeffs (real, nonzero). Tr(P_a P_b)/N = delta_ab, so
%   Q_ij = Re Tr(Hbar_i Hbar_j)/N sums c_ia c_ja over common
%   non-identity labels. String c P has half-spread |c|; sum |c_a| is
%   an upper bound for a sum. Only to_matrix forms a 2^n matrix.
%
%   Construction
%     pauli_sum            - canonical sum from labels and coefficients
%     scaled               - c times a sum
%     traceless_part       - drop the identity string
%     to_matrix            - dense 2^n matrix (validation on small n)
%
%   Gram data and weights
%     choi_speed           - ||Hbar||_F/sqrt(N) from the coefficients
%     half_spread_bound    - sum |c_a| and whether it equals the half-spread
%     gram                 - normalised traceless Gram matrix Q of p sums
%     interval_grams       - Q^(k) per interval
%     separable_weights    - Choi and half-spread separable weights
%     gram_cost            - work and storage of interval_grams
%
%   Peer of python/src/qrobustness/paulisum.py.
