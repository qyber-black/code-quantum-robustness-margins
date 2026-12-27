% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function ok = circuit_trajectory_certifies(tr, m, budget, form)
%CIRCUIT_TRAJECTORY_CERTIFIES Whether every trajectory with |delta(t)| <= m is certified.
%   ok = qrobustness.berberich.circuit_trajectory_certifies(tr, m, budget, form)
%
%   tr from circuit_trajectory_coefficients; form 'trace' (default) or
%   'spectral'.
%
%   Peer of python/src/qrobustness/berberich.py:CircuitTrajectory.certifies.

    if nargin < 4 || isempty(form); form = 'trace'; end
    [c, s] = qrobustness.berberich.circuit_trajectory_terms(tr, m);
    ok = qrobustness.berberich.circuit_certifies(c, s, budget, form);
end
