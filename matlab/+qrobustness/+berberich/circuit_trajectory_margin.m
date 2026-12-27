% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function m = circuit_trajectory_margin(tr, budget, form, rel_tol)
%CIRCUIT_TRAJECTORY_MARGIN Largest m certified by the trajectory relaxation.
%   m = qrobustness.berberich.circuit_trajectory_margin(tr, budget, form,
%       rel_tol)
%
%   Bisection on the monotone circuit_trajectory_terms bounds; form
%   'trace' (default) or 'spectral'; rel_tol default 1e-12.
%
%   Peer of python/src/qrobustness/berberich.py:circuit_trajectory_margin.

    if nargin < 3 || isempty(form); form = 'trace'; end
    if nargin < 4 || isempty(rel_tol); rel_tol = 1e-12; end
    if ~any(strcmp(form, {'trace', 'spectral'}))
        error('qrobustness:berberich:form', 'Unknown form=%s.', form);
    end
    m = 0;
    if ~(budget > 0 && budget <= pi / 2)
        return
    end
    if ~any(tr.w > 0)
        m = Inf;
        return
    end
    w = tr.w;
    tail = fliplr(cumsum(fliplr(w)));
    hi = qrobustness.lengthspace.quadratic_radius(tr.dt * sum(w), ...
        tr.dt * tr.dt * sum(w(1:end - 1) .* tail(2:end)), sin(budget));
    lo = 0;
    while ok(tr, hi, budget, form)
        lo = hi;
        hi = 2 * hi;
        if ~isfinite(hi)
            m = Inf;
            return
        end
    end
    while hi - lo > rel_tol * hi
        mid = 0.5 * (lo + hi);
        if ok(tr, mid, budget, form)
            lo = mid;
        else
            hi = mid;
        end
    end
    m = lo;
end

function good = ok(tr, mv, budget, form)
%OK Whether every trajectory with |delta(t)| <= mv is certified.
    [c, s] = qrobustness.berberich.circuit_trajectory_terms(tr, mv);
    good = qrobustness.berberich.circuit_certifies(c, s, budget, form);
end
