% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function fn = make_open_fidelity_fn(build_generators, dt, Uf)
%MAKE_OPEN_FIDELITY_FN F^pro as a function of the open-system parameter vector mu.
%   fn = qrobustness.lindblad.make_open_fidelity_fn(build_generators, dt, Uf)
%
%   build_generators - mu (column) -> cell of interval generators G^(k)(mu)
%   dt               - interval length Delta
%   Uf               - (N, N) unitary target
%   fn               - handle mu -> F^pro
%
%   Peer of python/src/qrobustness/lindblad.py:make_open_fidelity_fn.

    fn = @(mu) qrobustness.lindblad.process_fidelity( ...
        qrobustness.lindblad.channel(build_generators(double(mu(:))), dt), Uf);
end
