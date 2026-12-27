% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = circuit_static_margin(H_list, dH_list, dt, budget, form, grid, rel_tol, max_steps)
%CIRCUIT_STATIC_MARGIN Margin of Eq. (11) for constant offsets x Hhat^(k).
%   r = qrobustness.berberich.circuit_static_margin(H_list, dH_list, dt,
%       budget, form, grid, rel_tol, max_steps)
%
%   Bound evaluated exactly at each offset (circuit_terms of
%   interval_error_generators). Need not be monotone in |x|. Each ray is
%   scanned from 0 with steps max(m0, x)/grid (m0 the triangle estimate)
%   to the first uncertified offset, then bisected to rel_tol. Floating
%   point: a crossing narrower than a step can be missed. Eigenphases
%   reaching 3 are treated as uncertified.
%   r has fields m, m_plus, m_minus, form, budget, n_evals, max_phase,
%   resolved. Defaults: form 'trace', grid 128, rel_tol 1e-12,
%   max_steps 20000.
%
%   Peer of python/src/qrobustness/berberich.py:circuit_static_margin.

    if nargin < 5 || isempty(form); form = 'trace'; end
    if nargin < 6 || isempty(grid); grid = 128; end
    if nargin < 7 || isempty(rel_tol); rel_tol = 1e-12; end
    if nargin < 8 || isempty(max_steps); max_steps = 20000; end
    if ~any(strcmp(form, {'trace', 'spectral'}))
        error('qrobustness:berberich:form', 'Unknown form=%s.', form);
    end
    r = struct('m', 0, 'm_plus', 0, 'm_minus', 0, 'form', form, 'budget', budget, ...
               'n_evals', 0, 'max_phase', 0, 'resolved', true);
    if ~(budget > 0 && budget <= pi / 2)
        return
    end
    w = zeros(1, numel(dH_list));
    for k = 1:numel(dH_list)
        w(k) = half_spread(dH_list{k});
    end
    if ~any(w > 0)
        r.m = Inf;
        r.m_plus = Inf;
        r.m_minus = Inf;
        return
    end
    tail = fliplr(cumsum(fliplr(w)));
    m0 = qrobustness.lengthspace.quadratic_radius(dt * sum(w), ...
        dt * dt * sum(w(1:end - 1) .* tail(2:end)), sin(budget));
    seen = 0;
    n = 0;
    rays = zeros(1, 2);
    signs = [1, -1];
    for s = 1:2
        x = 0;
        steps = 0;
        bracketed = true;
        while true
            nxt = x + max(m0, x) / grid;
            n = n + 1;
            steps = steps + 1;
            [good, seen] = certified(H_list, dH_list, dt, budget, form, signs(s) * nxt, seen);
            if ~good
                break
            end
            x = nxt;
            if steps >= max_steps
                r.resolved = false;
                bracketed = false;
                break
            end
        end
        if bracketed
            lo = x;
            hi = nxt;
            while hi - lo > rel_tol * hi
                mid = 0.5 * (lo + hi);
                n = n + 1;
                [good, seen] = certified(H_list, dH_list, dt, budget, form, signs(s) * mid, seen);
                if good
                    lo = mid;
                else
                    hi = mid;
                end
            end
            x = lo;
        end
        rays(s) = x;
    end
    r.m = min(rays);
    r.m_plus = rays(1);
    r.m_minus = rays(2);
    r.n_evals = n;
    r.max_phase = seen;
end

function [good, seen_out] = certified(H_list, dH_list, dt, budget, form, xv, seen_in)
%CERTIFIED Whether offset xv is certified; tracks the largest phase seen.
    seen_out = seen_in;
    [G, phase] = qrobustness.berberich.interval_error_generators(H_list, dH_list, dt, xv);
    if phase >= 3.0
        good = false;
        return
    end
    [c, sp] = qrobustness.berberich.circuit_terms(G);
    good = qrobustness.berberich.circuit_certifies(c, sp, budget, form);
    if good
        seen_out = max(seen_in, phase);
    end
end

function s = half_spread(A)
%HALF_SPREAD (lambda_max - lambda_min)/2 of the Hermitian part of A.
    e = eig((A + A') / 2);
    s = 0.5 * (max(e) - min(e));
end
