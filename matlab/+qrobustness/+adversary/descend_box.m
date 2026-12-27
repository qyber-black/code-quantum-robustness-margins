% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [F, x, psi, it, evals] = descend_box(fun, x0, m, target, maxiter)
%DESCEND_BOX Projected gradient descent on [-m, m]^tau with Armijo backtracking.
%   [F, x, psi, it, evals] = qrobustness.adversary.descend_box(fun, x0, m, target, maxiter)
%
%   fun     - handle, [F, g, psi] = fun(x)
%   x0      - start (clipped to the box)
%   m       - box half-width
%   target  - stop at the first value below it
%   maxiter - accepted steps (default 100)
%
%   First trial step moves the largest gradient entry by m. The step
%   doubles after an accepted step and halves (at most 40 times) on a
%   reject. Stops at the first value below target, when the projected
%   step vanishes (||dx||_inf <= 1e-12 m), when no step is accepted,
%   when a step gains less than 1e-15, or after maxiter accepted steps.
%
%   Peer of python/src/qrobustness/adversary.py:descend_box.

    if nargin < 5; maxiter = 100; end
    x = min(max(x0(:), -m), m);
    [F, g, psi] = fun(x);
    evals = 1;
    gmax = max(abs(g));
    if isempty(gmax) || gmax <= 0
        t = 0;
    else
        t = m / gmax;
    end
    it = 0;
    while F >= target && it < maxiter && t > 0
        accepted = false;
        stationary = false;
        for b = 1:40 %#ok<FXUP>
            xn = min(max(x - t * g, -m), m);
            d = xn - x;
            if max(abs(d)) <= 1e-12 * m
                stationary = true;
                break
            end
            [Fn, gn, psin] = fun(xn);
            evals = evals + 1;
            if Fn <= F + 1e-4 * (g.' * d)
                accepted = true;
                break
            end
            t = t * 0.5;
        end
        if ~accepted || stationary
            break
        end
        gain = F - Fn;
        x = xn;
        F = Fn;
        g = gn;
        psi = psin;
        t = t * 2;
        it = it + 1;
        if gain <= 1e-15
            break
        end
    end
end
