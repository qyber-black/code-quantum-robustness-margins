% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [comm, spread] = circuit_trajectory_terms(tr, m)
%CIRCUIT_TRAJECTORY_TERMS Upper bounds (C, s) over |delta(t)| <= m (Inf past pi).
%   [C, s] = qrobustness.berberich.circuit_trajectory_terms(tr, m)
%
%   tr from circuit_trajectory_coefficients; both bounds are
%   nondecreasing in m.
%
%   Peer of python/src/qrobustness/berberich.py:circuit_trajectory_terms.

    phi = m * tr.dt * tr.w;
    if any(phi >= pi)
        comm = Inf;
        spread = Inf;
        return
    end
    kappa = ones(size(phi));
    nz = phi > 0;
    kappa(nz) = phi(nz) ./ sin(phi(nz));
    r = kappa * m * m .* tr.rho;
    P = [fliplr(cumsum(fliplr(phi))), 0];
    Q = [fliplr(cumsum(fliplr(r))), 0];
    later = min(P(2:end), m * tr.a_suffix(2:end) + Q(2:end));
    comm = sum(phi .* later);
    spread = min(P(1), m * tr.a_suffix(1) + Q(1));
end
