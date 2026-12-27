% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function sup = trajectory_sup(model, y)
%TRAJECTORY_SUP Upper bound on sup_d m*(d) by cell bisection over the shifts.
%   sup = qrobustness.kosut.trajectory_sup(model, y)
%
%   32 equal cells of [min lo, max hi]. Cells whose bound exceeds
%   (1 + 1e-6) times the best point value are halved in order until none
%   remains, leaves would exceed 4096, or a cell is narrower than 2^-40
%   of the domain. On [a, b] the centre signs are fixed, so each c_w is
%   affine in d and its smallest magnitude is at an end (0 on a sign
%   change). w_unc >= max_k max(hi_k - b, a - lo_k). Beyond the domain,
%   signs -1 (above) and +1 (below) make every lower bound
%   non-decreasing in |d|, so tails are bounded at the ends. Fields:
%   upper (largest leaf or tail bound), best and d_best (largest point
%   value and its shift), leaves (n x 2), bounds and tail.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_sup.

    lo = min(model.lo);
    hi = max(model.hi);
    if ~(hi > lo)
        p = qrobustness.kosut.trajectory_point(model, lo, y);
        tail = tails(model, y);
        sup = struct('upper', max(p, tail), 'best', p, 'd_best', lo, ...
            'leaves', [lo, hi], 'bounds', p, 'tail', tail);
        return
    end
    n = 32;
    edges = [lo + (0:n - 1) * (hi - lo) / n, hi];
    leaves = [edges(1:end - 1).', edges(2:end).'];
    bounds = zeros(n, 1);
    best = -1;
    d_best = lo;
    for i = 1:n
        bounds(i) = cell_bound(model, leaves(i, 1), leaves(i, 2), y);
    end
    for i = 1:n
        c = 0.5 * (leaves(i, 1) + leaves(i, 2));
        p = qrobustness.kosut.trajectory_point(model, c, y);
        if p > best
            best = p;
            d_best = c;
        end
    end
    min_width = (hi - lo) * 2^-40;
    while true
        thr = best * (1 + 1e-6);
        split = find(bounds > thr & (leaves(:, 2) - leaves(:, 1)) > min_width);
        if isempty(split) || size(leaves, 1) + numel(split) > 4096
            break
        end
        new_leaves = zeros(0, 2);
        new_bounds = zeros(0, 1);
        chosen = false(size(bounds));
        chosen(split) = true;
        for i = 1:size(leaves, 1)
            a = leaves(i, 1);
            b = leaves(i, 2);
            if ~chosen(i)
                new_leaves(end + 1, :) = [a, b]; %#ok<AGROW>
                new_bounds(end + 1, 1) = bounds(i); %#ok<AGROW>
                continue
            end
            m = a + 0.5 * (b - a);
            halves = [a, m; m, b];
            for h = 1:2
                c0 = halves(h, 1);
                c1 = halves(h, 2);
                new_leaves(end + 1, :) = [c0, c1]; %#ok<AGROW>
                new_bounds(end + 1, 1) = cell_bound(model, c0, c1, y); %#ok<AGROW>
                c = 0.5 * (c0 + c1);
                p = qrobustness.kosut.trajectory_point(model, c, y);
                if p > best
                    best = p;
                    d_best = c;
                end
            end
        end
        leaves = new_leaves;
        bounds = new_bounds;
    end
    tail = tails(model, y);
    sup = struct('upper', max(max(bounds), tail), 'best', best, 'd_best', d_best, ...
        'leaves', leaves, 'bounds', bounds, 'tail', tail);
end

function m = cell_bound(model, a, b, y)
%CELL_BOUND Radius bound over shifts [a, b].
    wu = max(0, max(max(model.hi - b, a - model.lo)));
    m = Inf;
    for i = 1:numel(model.candidates)
        cand = model.candidates{i};
        if strcmp(cand.rule, 'one')
            e = ones(size(cand.G, 2), 1);
        else
            e = 2 * double(cand.ratio >= 0.5 * (a + b) - cand.tol) - 1;
        end
        s = cand.G * e;
        L = model.h * sum(e);
        ca = (s - a * L) / model.T;
        cb = (s - b * L) / model.T;
        cmin = min(abs(ca), abs(cb));
        cmin(~(ca .* cb > 0)) = 0;
        om = max(cmin);
        dev = max(max(cand.amax - b, a - cand.amin) + cmin);
        m = min(m, qrobustness.kosut.margin_value(model.T, wu, om, dev, y));
    end
end

function out = tails(model, y)
%TAILS Bound for d >= max hi (signs -1) and d <= min lo (signs +1).
    out = 0;
    ends = [max(model.hi), -1; min(model.lo), 1];
    for t = 1:2
        d = ends(t, 1);
        wu = max(max(model.hi - d, d - model.lo));
        best = Inf;
        for i = 1:numel(model.candidates)
            cand = model.candidates{i};
            e = ends(t, 2) * ones(size(cand.G, 2), 1);
            [om, dev] = qrobustness.kosut.trajectory_measures(model, cand, d, e);
            best = min(best, qrobustness.kosut.margin_value(model.T, wu, om, dev, y));
        end
        out = max(out, best);
    end
end
