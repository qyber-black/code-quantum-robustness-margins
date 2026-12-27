% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [best_x, best_v] = maximise_scalar(f, lo, hi, extra, n)
%MAXIMISE_SCALAR Deterministic maximiser of a unimodal f on [lo, hi].
%   [x, fx] = qrobustness.kosut.maximise_scalar(f, lo, hi, extra, n)
%
%   Evaluates f on n (default 401) equally spaced points and the extra
%   candidates, then 100 golden-section steps in the best grid cell.
%   Returns the best point (first on ties: grid, extras, refinement).
%
%   Peer of python/src/qrobustness/kosut.py:maximise_scalar.

    if nargin < 4; extra = []; end
    if nargin < 5 || isempty(n); n = 401; end
    if ~(hi > lo)
        hi = lo;
    end
    if hi > lo
        pts = linspace(lo, hi, n);
    else
        pts = lo;
    end
    vals = zeros(size(pts));
    for j = 1:numel(pts)
        vals(j) = f(pts(j));
    end
    [best_v, i] = max(vals);
    best_x = pts(i);
    for j = 1:numel(extra)
        v = f(extra(j));
        if v > best_v
            best_x = extra(j);
            best_v = v;
        end
    end
    if numel(pts) > 1
        a = pts(max(i - 1, 1));
        b = pts(min(i + 1, numel(pts)));
        r = (sqrt(5) - 1) / 2;
        c = b - r * (b - a);
        e = a + r * (b - a);
        fc = f(c);
        fe = f(e);
        for it = 1:100
            if fc >= fe
                b = e;
                e = c;
                fe = fc;
                c = b - r * (b - a);
                fc = f(c);
            else
                a = c;
                c = e;
                fc = fe;
                e = a + r * (b - a);
                fe = f(e);
            end
        end
        if fc > best_v
            best_x = c;
            best_v = fc;
        end
        if fe > best_v
            best_x = e;
            best_v = fe;
        end
    end
end
