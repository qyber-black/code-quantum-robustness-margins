% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function w = trajectory_witness(H_list, S_list, dt, Uf, FT, kind, varargin)
%TRAJECTORY_WITNESS Smallest-amplitude violating waveform found by the deterministic search.
%   w = qrobustness.adversary.trajectory_witness(H_list, S_list, dt, Uf, FT, kind, ...)
%
%   H_list, S_list - cell arrays of tau (N x N) Hamiltonians and structures
%   dt             - interval length
%   Uf             - target unitary
%   FT             - threshold; a witness has a value below FT - margin
%   kind           - 'avg' (trace amplitude) or 'wc' (worst case over inputs)
%
%   (1) Probe rays t s of the fixed directions (witness_directions,
%   after 'warm' if given), t = m_cap 2^-j for j = 30..0, then 50
%   bisections; keep the smallest crossing. (2) Bisect budget m below
%   it: at each m, descend_box from the best witness scaled to m, then
%   from m times each fixed direction, stopping at the first violation,
%   which ray_crossing shrinks along its ray. Stop when
%   (hi - lo)/hi <= rel_tol.
%
%   Name-value options (defaults as in Python):
%     'm_cap'    - largest amplitude probed (1)
%     'rel_tol'  - budget bisection tolerance (5e-3)
%     'maxiter'  - accepted descent steps per start (100)
%     'margin'   - required gap below FT (1e-10)
%     'warm'     - waveform tried first as a direction ([])
%     'n_gram'   - Gram eigenvectors among the directions (2)
%     'n_square' - square waves among the directions (6)
%     'gram'     - precomputed qrobustness.adversary.sensitivity_gram ([])
%
%   w - found, m_adv (max_k |delta_k|, NaN when none), F_adv, delta
%       (tau x 1 or []), psi (N x 1, 'wc', or []), m_ray (best ray
%       crossing), m_const (constant-ray crossing), start, levels,
%       evaluations, F0
%
%   Peer of python/src/qrobustness/adversary.py:trajectory_witness.

    ip = inputParser;
    addParameter(ip, 'm_cap', 1.0);
    addParameter(ip, 'rel_tol', 5e-3);
    addParameter(ip, 'maxiter', 100);
    addParameter(ip, 'margin', 1e-10);
    addParameter(ip, 'warm', []);
    addParameter(ip, 'n_gram', 2);
    addParameter(ip, 'n_square', 6);
    addParameter(ip, 'gram', []);
    parse(ip, varargin{:});
    o = ip.Results;
    if ~any(strcmp(kind, {'avg', 'wc'}))
        error('qrobustness:adversary:Case', 'case must be ''avg'' or ''wc''.');
    end
    target = FT - o.margin;
    tau = numel(H_list);
    value = @(x) qrobustness.adversary.trajectory_value(H_list, S_list, x, dt, Uf, kind);
    fun = @(x) qrobustness.adversary.trajectory_value_and_gradient(H_list, S_list, x, dt, Uf, kind);

    [F0, g0] = fun(zeros(tau, 1));
    evals = 1;
    if F0 < target
        [~, psi] = value(zeros(tau, 1));
        w = result(true, 0, F0, zeros(tau, 1), psi, 0, 0, 'nominal', 0, evals, F0);
        return
    end
    gram = o.gram;
    if isempty(gram)
        gram = qrobustness.adversary.sensitivity_gram(H_list, S_list, dt);
    end
    [labels, dirs] = qrobustness.adversary.witness_directions(g0, gram, o.n_gram, o.n_square);
    fixed_labels = labels;
    fixed_dirs = dirs;
    if ~isempty(o.warm)
        wv = o.warm(:);
        if numel(wv) ~= tau
            error('qrobustness:adversary:Length', 'warm must have length tau.');
        end
        if any(wv)
            labels = [{'warm'}, labels];
            dirs = [wv / max(abs(wv)), dirs];
        end
    end

    % 1. Rays.
    best_amp = NaN;
    best_x = [];
    best_label = '';
    m_const = NaN;
    for i = 1:numel(labels)
        s = dirs(:, i);
        t_hit = [];
        t_safe = 0;
        for j = 30:-1:0
            t = o.m_cap * 2^-j;
            evals = evals + 1;
            if value(t * s) < target
                t_hit = t;
                break
            end
            t_safe = t;
        end
        if isempty(t_hit)
            continue
        end
        lo = t_safe;
        hi = t_hit;
        for b = 1:50 %#ok<FXUP>
            mid = 0.5 * (lo + hi);
            evals = evals + 1;
            if value(mid * s) < target
                hi = mid;
            else
                lo = mid;
            end
        end
        amp = hi * max(abs(s));
        if any(strcmp(labels{i}, {'const+', 'const-'}))
            m_const = min_nan(m_const, amp);
        end
        if isnan(best_amp) || amp < best_amp
            best_amp = amp;
            best_x = hi * s;
            best_label = ['ray:' labels{i}];
        end
    end
    m_ray = best_amp;

    levels = 0;
    if isnan(best_amp)
        [x, lab, ev] = attempt(o.m_cap, []);
        evals = evals + ev;
        levels = levels + 1;
        if isempty(x)
            w = result(false, NaN, NaN, [], [], m_ray, m_const, '', levels, evals, F0);
            return
        end
        t = qrobustness.adversary.ray_crossing(@(y) value(y), x, target);
        evals = evals + 50;
        best_x = t * x;
        best_amp = max(abs(best_x));
        best_label = lab;
    end

    % 2. Budget bisection below the best witness.
    hi = best_amp;
    wx = best_x;
    start = best_label;
    lo = 0;
    while (hi - lo) / hi > o.rel_tol
        mid = 0.5 * (lo + hi);
        levels = levels + 1;
        [x, lab, ev] = attempt(mid, wx);
        evals = evals + ev;
        if isempty(x)
            lo = mid;
            continue
        end
        t = qrobustness.adversary.ray_crossing(@(y) value(y), x, target);
        evals = evals + 50;
        wx = t * x;
        % max|x| <= mid may fall below lo (search non-monotone in the
        % budget), ending bisection with a smaller witness.
        hi = max(abs(wx));
        start = lab;
    end

    [F_adv, psi] = value(wx);
    evals = evals + 1;
    w = result(F_adv < target, max(abs(wx)), F_adv, wx, psi, m_ray, m_const, start, levels, evals, F0);

    function [x, lab, ev] = attempt(m, wbest)
        % Descent at budget m; x = [] when no start reaches a violation.
        ev = 0;
        cand_labels = fixed_labels;
        cand = m * fixed_dirs;
        if ~isempty(wbest)
            cand_labels = [{'warm'}, cand_labels];
            cand = [wbest * (m / max(abs(wbest))), cand];
        end
        for c = 1:numel(cand_labels)
            [Fc, xc, ~, ~, e] = qrobustness.adversary.descend_box(fun, cand(:, c), m, target, o.maxiter);
            ev = ev + e;
            if Fc < target
                x = xc;
                lab = cand_labels{c};
                return
            end
        end
        x = [];
        lab = '';
    end

end

function v = min_nan(a, b)
    if isnan(a)
        v = b;
    else
        v = min(a, b);
    end
end

function w = result(found, m_adv, F_adv, delta, psi, m_ray, m_const, start, levels, evals, F0)
    w = struct('found', logical(found), 'm_adv', m_adv, 'F_adv', F_adv, 'delta', delta, ...
               'psi', psi, 'm_ray', m_ray, 'm_const', m_const, 'start', start, ...
               'levels', levels, 'evaluations', evals, 'F0', F0);
end
