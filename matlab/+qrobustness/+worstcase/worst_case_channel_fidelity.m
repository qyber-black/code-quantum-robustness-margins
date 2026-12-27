% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function F = worst_case_channel_fidelity(U, Uf)
%WORST_CASE_CHANNEL_FIDELITY Worst-case channel fidelity of the unitary channel U . U': F_wc^2.
%   U, Uf - achieved and target unitaries (N x N)
%   F     - min over pure states with ancilla of |<psi| W kron I |psi>|^2,
%           W = Uf' U. Numerical range of W kron I equals that of W, so
%           this is worst_case_amplitude(U, Uf)^2. Threshold F_T^2.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_channel_fidelity.

    F = qrobustness.worstcase.worst_case_amplitude(U, Uf)^2;
end
