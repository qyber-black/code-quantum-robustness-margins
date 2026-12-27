% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function tf = joint_gauge_contains(g, x, surplus, FT, N)
%JOINT_GAUGE_CONTAINS Whether x lies in the certified region B_T C_joint(x) <= surplus.
%   tf = qrobustness.multiparam.joint_gauge_contains(g, x, surplus, FT, N)
%
%   g       - from qrobustness.multiparam.joint_gauge
%   x       - offset from the safe centre
%   surplus - F_nu - F_T at the centre
%   FT, N   - threshold and Hilbert-space dimension of B_T
%
%   Peer of python/src/qrobustness/multiparam.py:JointGauge.contains.

    tf = qrobustness.lipschitz_constant(FT, N, qrobustness.lengthspace.path_gauge_C(g, x)) <= surplus;
end
