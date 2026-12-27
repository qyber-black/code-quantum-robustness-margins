% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function x0 = initial_controls(seed, n_ctrl, tau, u0_scale)
%INITIAL_CONTROLS Seeded standard-normal start of the GRAPE searches, raveled in C order.
%   seed     - seed (NumPy's default_rng stream, qrobustness.nprandom)
%   n_ctrl   - number of controls
%   tau      - number of intervals
%   u0_scale - scale of the controls
%   x0       - (n_ctrl*tau)-by-1: u0_scale * standard_normal((n_ctrl, tau)),
%              NumPy C-order ravel. reshape(x0, tau, n_ctrl).' recovers
%              the n_ctrl-by-tau controls
%
%   Peer of the start in python/src/qrobustness/synthesis.py:grape.

    g = qrobustness.nprandom.default_rng(seed);
    z = qrobustness.nprandom.standard_normal(g, n_ctrl * tau);
    x0 = u0_scale * z(:);
end
