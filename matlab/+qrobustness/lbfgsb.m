% SPDX-FileCopyrightText: (C) 2011 Ciyou Zhu, Richard Byrd, Jorge Nocedal, Jose Luis Morales (L-BFGS-B 3.0)
% SPDX-FileCopyrightText: (C) 2001-2002 Enthought, Inc. 2003, SciPy Developers
% SPDX-FileCopyrightText: (C) 2004 David M. Cooke <cookedm@physics.mcmaster.ca>
% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later AND BSD-3-Clause AND MIT
function res = lbfgsb(fun, x0, lb, ub, varargin)
%LBFGSB Bound-constrained L-BFGS-B minimisation, following SciPy's minimize(method='L-BFGS-B').
%   fun    - handle x -> [f, g] (value and gradient, column x)
%   x0     - start (projected onto the bounds)
%   lb, ub - bounds, scalars or vectors; -Inf/Inf for none; [] for none
%
%   Name-value options (SciPy's names and defaults):
%     'maxiter' - iteration limit (default 15000)
%     'maxfun'  - evaluation limit (default 15000)
%     'ftol'    - stop when (f_k - f_{k+1})/max(|f_k|, |f_{k+1}|, 1) <= ftol
%                 (default 2.220446049250313e-09)
%     'gtol'    - stop when the projected gradient's sup norm is <= gtol
%                 (default 1e-5)
%     'maxcor'  - limited-memory pairs (default 10)
%     'maxls'   - line-search evaluations per iteration (default 20)
%
%   res - struct with fields x, fun, jac, nit, nfev, success, message
%
%   L-BFGS-B 3.0 (Byrd, Lu, Nocedal and Zhu; Morales and Nocedal), as
%   wrapped by SciPy: generalized Cauchy point on the projected gradient
%   path; subspace minimisation over free variables with the 3.0
%   projection and backtracking; More-Thuente line search (dcsrch,
%   ftol 1e-3, gtol 0.9, xtol 0.1) with SciPy's first step; the same
%   stopping rules in the same order. The limited-memory matrix uses the
%   compact representation solved densely, not the Fortran Cholesky
%   factors, so iterates agree with SciPy to rounding. That is enough
%   for the peers to reach the same local minimum from the same start.
%   A different optimiser need not: GRAPE has a continuum of optima and
%   the adversarial searches many vertex minima.
%
%   Peer of scipy.optimize.minimize(method='L-BFGS-B').
%
%   Translation: keeps the notices of L-BFGS-B 3.0 (BSD-3-Clause, as
%   SciPy's documentation states), SciPy (BSD-3-Clause) and SciPy's
%   L-BFGS-B wrapper (MIT). See the SPDX header and
%   LICENSES/BSD-3-Clause.txt, LICENSES/MIT.txt.

    p = inputParser;
    addParameter(p, 'maxiter', 15000);
    addParameter(p, 'maxfun', 15000);
    addParameter(p, 'ftol', 2.220446049250313e-09);
    addParameter(p, 'gtol', 1e-5);
    addParameter(p, 'maxcor', 10);
    addParameter(p, 'maxls', 20);
    parse(p, varargin{:});
    opt = p.Results;

    x = x0(:);
    n = numel(x);
    [l, u, nbd] = bounds(lb, ub, n);
    epsmch = eps;
    tol = (opt.ftol / epsmch) * epsmch;

    % active: project the start and classify the variables.
    has_l = nbd == 1 | nbd == 2;
    has_u = nbd == 2 | nbd == 3;
    x(has_l) = max(x(has_l), l(has_l));
    x(has_u) = min(x(has_u), u(has_u));
    cnstnd = any(nbd ~= 0);
    boxed = all(nbd == 2);
    iwhere = zeros(n, 1);
    iwhere(nbd == 0) = -1;
    iwhere(nbd == 2 & u - l <= 0) = 3;

    ev = struct('fun', fun, 'x', [], 'f', [], 'g', [], 'nfev', 0);
    [f, g, ev] = evaluate(ev, x);
    mem = struct('S', zeros(n, 0), 'Y', zeros(n, 0), 'theta', 1, 'm', opt.maxcor);
    iter = 0;
    nit = 0;
    message = '';
    success = false;
    if projgr(x, g, l, u, nbd) <= opt.gtol
        message = 'CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL';
        success = true;
    end
    while isempty(message)
        col = size(mem.S, 2);
        [W, Minv] = compact(mem);
        if ~cnstnd && col > 0
            z = x;
            free = (1:n).';
            c = zeros(2 * col, 1);
        else
            [z, c, iwhere] = cauchy(x, l, u, nbd, g, iwhere, mem.theta, W, Minv, col);
            free = find(iwhere <= 0);
        end
        if ~isempty(free) && col > 0
            if ~cnstnd
                r = -g;
            else
                r = -mem.theta * (z(free) - x(free)) - g(free) + W(free, :) * (Minv \ c);
            end
            z = subsm(free, l, u, nbd, z, r, x, g, mem.theta, W, Minv);
        end
        d = z - x;

        % lnsrlb: the line search along d.
        dnorm = sqrt(d.' * d);
        stpmx = 1e10;
        if cnstnd
            if iter == 0
                stpmx = 1;
            else
                stpmx = max_step(d, x, l, u, nbd, stpmx);
            end
        end
        if iter == 0 && ~boxed
            stp = min(1 / dnorm, stpmx);
        else
            stp = 1;
        end
        t = x;
        g_old = g;
        fold = f;
        ifun = 0;
        failed = false;
        ls = struct('task', 'START');
        while true
            gd = g.' * d;
            if ifun == 0
                gdold = gd;
                if gd >= 0
                    failed = true;
                    break
                end
            end
            [stp, ls] = dcsrch(f, gd, stp, 1e-3, 0.9, 0.1, 0, stpmx, ls);
            if strncmp(ls.task, 'CONV', 4) || strncmp(ls.task, 'WARN', 4)
                break
            end
            ifun = ifun + 1;
            if ifun - 1 >= opt.maxls
                failed = true;
                break
            end
            if stp == 1
                x = z;
            else
                x = stp * d + t;
            end
            [f, g, ev] = evaluate(ev, x);
        end
        if failed
            x = t;
            g = g_old;
            f = fold;
            if size(mem.S, 2) == 0
                message = 'ABNORMAL_TERMINATION_IN_LNSRCH';
                nit = nit + 1;
                break
            end
            mem.S = zeros(n, 0);
            mem.Y = zeros(n, 0);
            mem.theta = 1;
            continue
        end
        iter = iter + 1;
        nit = nit + 1;
        sbgnrm = projgr(x, g, l, u, nbd);
        if nit >= opt.maxiter
            message = 'STOP: TOTAL NO. OF ITERATIONS REACHED LIMIT';
            break
        end
        if ev.nfev > opt.maxfun
            message = 'STOP: TOTAL NO. OF F,G EVALUATIONS EXCEEDS LIMIT';
            break
        end
        if sbgnrm <= opt.gtol
            message = 'CONVERGENCE: NORM OF PROJECTED GRADIENT <= PGTOL';
            success = true;
            break
        end
        if fold - f <= tol * max([abs(fold), abs(f), 1])
            message = 'CONVERGENCE: RELATIVE REDUCTION OF F <= FACTR*EPSMCH';
            success = true;
            break
        end
        % Update limited memory unless the curvature condition fails.
        y = g - g_old;
        rr = y.' * y;
        if stp == 1
            dr = gd - gdold;
            ddum = -gdold;
        else
            dr = (gd - gdold) * stp;
            d = stp * d;
            ddum = -gdold * stp;
        end
        if dr <= epsmch * ddum
            continue
        end
        if size(mem.S, 2) == mem.m
            mem.S(:, 1) = [];
            mem.Y(:, 1) = [];
        end
        mem.S(:, end + 1) = d;
        mem.Y(:, end + 1) = y;
        mem.theta = rr / dr;
    end
    res = struct('x', x, 'fun', f, 'jac', g, 'nit', nit, 'nfev', ev.nfev, ...
                 'success', success, 'message', message);
end

function [l, u, nbd] = bounds(lb, ub, n)
    % Bound vectors and L-BFGS-B codes: 0 none, 1 lower, 2 both, 3 upper.
    if isempty(lb); lb = -Inf; end
    if isempty(ub); ub = Inf; end
    l = lb(:) .* ones(n, 1);
    u = ub(:) .* ones(n, 1);
    nbd = zeros(n, 1);
    nbd(isfinite(l) & ~isfinite(u)) = 1;
    nbd(isfinite(l) & isfinite(u)) = 2;
    nbd(~isfinite(l) & isfinite(u)) = 3;
end

function [f, g, ev] = evaluate(ev, x)
    % Objective, cached on x as SciPy ScalarFunction caches it.
    if ~isempty(ev.x) && isequal(ev.x, x)
        f = ev.f;
        g = ev.g;
        return
    end
    [f, g] = ev.fun(x);
    g = g(:);
    ev.x = x;
    ev.f = f;
    ev.g = g;
    ev.nfev = ev.nfev + 1;
end

function [W, Minv] = compact(mem)
    % B = theta I - W M W' with W = [Y, theta S] and
    % M^-1 = [-D, L'; L, theta S'S], D = diag(S'Y), L its strict lower part.
    col = size(mem.S, 2);
    W = [mem.Y, mem.theta * mem.S];
    if col == 0
        Minv = zeros(0);
        return
    end
    SY = mem.S.' * mem.Y;
    Lo = tril(SY, -1);
    Minv = [-diag(diag(SY)), Lo.'; Lo, mem.theta * (mem.S.' * mem.S)];
end

function s = projgr(x, g, l, u, nbd)
    % Sup norm of the projected gradient.
    gi = g;
    neg = gi < 0;
    up = neg & nbd >= 2;
    gi(up) = max(x(up) - u(up), gi(up));
    lo = ~neg & (nbd == 1 | nbd == 2);
    gi(lo) = min(x(lo) - l(lo), gi(lo));
    s = max([0; abs(gi)]);
end

function stpmx = max_step(d, x, l, u, nbd, stpmx)
    % Largest step along d that stays feasible.
    for i = 1:numel(x)
        a1 = d(i);
        if nbd(i) ~= 0
            if a1 < 0 && nbd(i) <= 2
                a2 = l(i) - x(i);
                if a2 >= 0
                    stpmx = 0;
                elseif a1 * stpmx < a2
                    stpmx = a2 / a1;
                end
            elseif a1 > 0 && nbd(i) >= 2
                a2 = u(i) - x(i);
                if a2 <= 0
                    stpmx = 0;
                elseif a1 * stpmx > a2
                    stpmx = a2 / a1;
                end
            end
        end
    end
end

function [xcp, c, iwhere] = cauchy(x, l, u, nbd, g, iwhere, theta, W, Minv, col)
    % Generalized Cauchy point on the projected steepest-descent path.
    n = numel(x);
    xcp = x;
    c = zeros(2 * col, 1);
    if projgr(x, g, l, u, nbd) <= 0
        return
    end
    bnded = true;
    nfree = n + 1;
    nbreak = 0;
    ibkmin = 0;
    bkmin = 0;
    f1 = 0;
    tl = 0;
    tu = 0;
    p = zeros(2 * col, 1);
    d = zeros(n, 1);
    t = zeros(n, 1);
    iorder = zeros(n, 1);
    for i = 1:n
        neggi = -g(i);
        if iwhere(i) ~= 3 && iwhere(i) ~= -1
            if nbd(i) <= 2; tl = x(i) - l(i); end
            if nbd(i) >= 2; tu = u(i) - x(i); end
            xlower = nbd(i) <= 2 && tl <= 0;
            xupper = nbd(i) >= 2 && tu <= 0;
            iwhere(i) = 0;
            if xlower
                if neggi <= 0; iwhere(i) = 1; end
            elseif xupper
                if neggi >= 0; iwhere(i) = 2; end
            elseif abs(neggi) <= 0
                iwhere(i) = -3;
            end
        end
        if iwhere(i) ~= 0 && iwhere(i) ~= -1
            d(i) = 0;
        else
            d(i) = neggi;
            f1 = f1 - neggi * neggi;
            p = p + W(i, :).' * neggi;
            if nbd(i) <= 2 && nbd(i) ~= 0 && neggi < 0
                nbreak = nbreak + 1;
                iorder(nbreak) = i;
                t(nbreak) = tl / (-neggi);
                if nbreak == 1 || t(nbreak) < bkmin
                    bkmin = t(nbreak);
                    ibkmin = nbreak;
                end
            elseif nbd(i) >= 2 && neggi > 0
                nbreak = nbreak + 1;
                iorder(nbreak) = i;
                t(nbreak) = tu / neggi;
                if nbreak == 1 || t(nbreak) < bkmin
                    bkmin = t(nbreak);
                    ibkmin = nbreak;
                end
            else
                nfree = nfree - 1;
                iorder(nfree) = i;
                if abs(neggi) > 0; bnded = false; end
            end
        end
    end
    if nbreak == 0 && nfree == n + 1
        return
    end
    f2 = -theta * f1;
    f2_org = f2;
    if col > 0
        f2 = f2 - p.' * (Minv \ p);
    end
    dtm = -f1 / f2;
    tsum = 0;
    if nbreak > 0
        nleft = nbreak;
        it = 1;
        tj = 0;
        while true
            tj0 = tj;
            if it == 1
                tj = bkmin;
                ibp = iorder(ibkmin);
            else
                if it == 2 && ibkmin ~= nbreak
                    t(ibkmin) = t(nbreak);
                    iorder(ibkmin) = iorder(nbreak);
                end
                [t, iorder] = hpsolb(nleft, t, iorder, it - 2);
                tj = t(nleft);
                ibp = iorder(nleft);
            end
            dt = tj - tj0;
            if dtm < dt
                break
            end
            tsum = tsum + dt;
            nleft = nleft - 1;
            it = it + 1;
            dibp = d(ibp);
            d(ibp) = 0;
            if dibp > 0
                zibp = u(ibp) - x(ibp);
                xcp(ibp) = u(ibp);
                iwhere(ibp) = 2;
            else
                zibp = l(ibp) - x(ibp);
                xcp(ibp) = l(ibp);
                iwhere(ibp) = 1;
            end
            if nleft == 0 && nbreak == n
                if col > 0; c = c + dt * p; end
                return
            end
            dibp2 = dibp^2;
            f1 = f1 + dt * f2 + dibp2 - theta * dibp * zibp;
            f2 = f2 - theta * dibp2;
            if col > 0
                c = c + dt * p;
                wbp = W(ibp, :).';
                v = Minv \ wbp;
                wmc = c.' * v;
                wmp = p.' * v;
                wmw = wbp.' * v;
                p = p - dibp * wbp;
                f1 = f1 + dibp * wmc;
                f2 = f2 + 2 * dibp * wmp - dibp2 * wmw;
            end
            f2 = max(eps * f2_org, f2);
            if nleft > 0
                dtm = -f1 / f2;
            elseif bnded
                dtm = 0;
                break
            else
                dtm = -f1 / f2;
                break
            end
        end
    end
    if dtm <= 0; dtm = 0; end
    tsum = tsum + dtm;
    xcp = xcp + tsum * d;
    if col > 0; c = c + dtm * p; end
end

function [t, iorder] = hpsolb(n, t, iorder, iheap)
    % Heap of remaining breakpoints; the least is moved to t(n).
    if iheap == 0
        for k = 2:n
            ddum = t(k);
            indxin = iorder(k);
            i = k;
            while i > 1
                j = floor(i / 2);
                if ddum < t(j)
                    t(i) = t(j);
                    iorder(i) = iorder(j);
                    i = j;
                else
                    break
                end
            end
            t(i) = ddum;
            iorder(i) = indxin;
        end
    end
    if n > 1
        i = 1;
        out = t(1);
        indxou = iorder(1);
        ddum = t(n);
        indxin = iorder(n);
        while true
            j = i + i;
            if j <= n - 1
                if t(j + 1) < t(j); j = j + 1; end
                if t(j) < ddum
                    t(i) = t(j);
                    iorder(i) = iorder(j);
                    i = j;
                    continue
                end
            end
            break
        end
        t(i) = ddum;
        iorder(i) = indxin;
        t(n) = out;
        iorder(n) = indxou;
    end
end

function z = subsm(free, l, u, nbd, z, r, x, g, theta, W, Minv)
    % Newton step of the quadratic model on free variables at the
    % Cauchy point, then 3.0 projection or backtracking.
    Wz = W(free, :);
    K = Minv - (Wz.' * Wz) / theta;
    d = r / theta + Wz * (K \ (Wz.' * r)) / theta^2;
    xp = z;
    iword = false;
    for i = 1:numel(free)
        k = free(i);
        dk = d(i);
        xk = z(k);
        switch nbd(k)
            case 1
                z(k) = max(l(k), xk + dk);
                iword = iword || z(k) == l(k);
            case 2
                xk = max(l(k), xk + dk);
                z(k) = min(u(k), xk);
                iword = iword || z(k) == l(k) || z(k) == u(k);
            case 3
                z(k) = min(u(k), xk + dk);
                iword = iword || z(k) == u(k);
            otherwise
                z(k) = xk + dk;
        end
    end
    if ~iword
        return
    end
    if (z - x).' * g <= 0
        return
    end
    z = xp;
    alpha = 1;
    temp1 = alpha;
    ibd = 0;
    for i = 1:numel(free)
        k = free(i);
        dk = d(i);
        if nbd(k) ~= 0
            if dk < 0 && nbd(k) <= 2
                temp2 = l(k) - z(k);
                if temp2 >= 0
                    temp1 = 0;
                elseif dk * alpha < temp2
                    temp1 = temp2 / dk;
                end
            elseif dk > 0 && nbd(k) >= 2
                temp2 = u(k) - z(k);
                if temp2 <= 0
                    temp1 = 0;
                elseif dk * alpha > temp2
                    temp1 = temp2 / dk;
                end
            end
            if temp1 < alpha
                alpha = temp1;
                ibd = i;
            end
        end
    end
    if alpha < 1
        dk = d(ibd);
        k = free(ibd);
        if dk > 0
            z(k) = u(k);
            d(ibd) = 0;
        elseif dk < 0
            z(k) = l(k);
            d(ibd) = 0;
        end
    end
    z(free) = z(free) + alpha * d;
end

function [stp, s] = dcsrch(f, g, stp, ftol, gtol, xtol, stpmin, stpmax, s)
    % More-Thuente line search (MINPACK-2 dcsrch); s holds its state.
    xtrapl = 1.1;
    xtrapu = 4.0;
    if strcmp(s.task, 'START')
        if stp < stpmin || stp > stpmax || g >= 0
            s.task = 'ERROR';
            return
        end
        s.brackt = false;
        s.stage = 1;
        s.finit = f;
        s.ginit = g;
        s.gtest = ftol * s.ginit;
        s.width = stpmax - stpmin;
        s.width1 = s.width / 0.5;
        s.stx = 0;
        s.fx = s.finit;
        s.gx = s.ginit;
        s.sty = 0;
        s.fy = s.finit;
        s.gy = s.ginit;
        s.stmin = 0;
        s.stmax = stp + xtrapu * stp;
        s.task = 'FG';
        return
    end
    ftest = s.finit + stp * s.gtest;
    if s.stage == 1 && f <= ftest && g >= 0
        s.stage = 2;
    end
    if s.brackt && (stp <= s.stmin || stp >= s.stmax)
        s.task = 'WARNING: ROUNDING ERRORS PREVENT PROGRESS';
    end
    if s.brackt && s.stmax - s.stmin <= xtol * s.stmax
        s.task = 'WARNING: XTOL TEST SATISFIED';
    end
    if stp == stpmax && f <= ftest && g <= s.gtest
        s.task = 'WARNING: STP = STPMAX';
    end
    if stp == stpmin && (f > ftest || g >= s.gtest)
        s.task = 'WARNING: STP = STPMIN';
    end
    if f <= ftest && abs(g) <= gtol * (-s.ginit)
        s.task = 'CONVERGENCE';
    end
    if strncmp(s.task, 'WARN', 4) || strncmp(s.task, 'CONV', 4)
        return
    end
    if s.stage == 1 && f <= s.fx && f > ftest
        fm = f - stp * s.gtest;
        fxm = s.fx - s.stx * s.gtest;
        fym = s.fy - s.sty * s.gtest;
        gm = g - s.gtest;
        gxm = s.gx - s.gtest;
        gym = s.gy - s.gtest;
        [s.stx, fxm, gxm, s.sty, fym, gym, stp, s.brackt] = dcstep( ...
            s.stx, fxm, gxm, s.sty, fym, gym, stp, fm, gm, s.brackt, s.stmin, s.stmax);
        s.fx = fxm + s.stx * s.gtest;
        s.fy = fym + s.sty * s.gtest;
        s.gx = gxm + s.gtest;
        s.gy = gym + s.gtest;
    else
        [s.stx, s.fx, s.gx, s.sty, s.fy, s.gy, stp, s.brackt] = dcstep( ...
            s.stx, s.fx, s.gx, s.sty, s.fy, s.gy, stp, f, g, s.brackt, s.stmin, s.stmax);
    end
    if s.brackt
        if abs(s.sty - s.stx) >= 0.66 * s.width1
            stp = s.stx + 0.5 * (s.sty - s.stx);
        end
        s.width1 = s.width;
        s.width = abs(s.sty - s.stx);
    end
    if s.brackt
        s.stmin = min(s.stx, s.sty);
        s.stmax = max(s.stx, s.sty);
    else
        s.stmin = stp + xtrapl * (stp - s.stx);
        s.stmax = stp + xtrapu * (stp - s.stx);
    end
    stp = max(stp, stpmin);
    stp = min(stp, stpmax);
    if (s.brackt && (stp <= s.stmin || stp >= s.stmax)) ...
            || (s.brackt && s.stmax - s.stmin <= xtol * s.stmax)
        stp = s.stx;
    end
    s.task = 'FG';
end

function [stx, fx, dx, sty, fy, dy, stp, brackt] = dcstep(stx, fx, dx, sty, fy, dy, stp, fp, dp, brackt, stpmin, stpmax)
    % Safeguarded cubic/quadratic More-Thuente step (dcstep).
    sgnd = dp * (dx / abs(dx));
    if fp > fx
        theta = 3 * (fx - fp) / (stp - stx) + dx + dp;
        s = max([abs(theta), abs(dx), abs(dp)]);
        gamma = s * sqrt((theta / s)^2 - (dx / s) * (dp / s));
        if stp < stx; gamma = -gamma; end
        p = (gamma - dx) + theta;
        q = ((gamma - dx) + gamma) + dp;
        r = p / q;
        stpc = stx + r * (stp - stx);
        stpq = stx + ((dx / ((fx - fp) / (stp - stx) + dx)) / 2) * (stp - stx);
        if abs(stpc - stx) < abs(stpq - stx)
            stpf = stpc;
        else
            stpf = stpc + (stpq - stpc) / 2;
        end
        brackt = true;
    elseif sgnd < 0
        theta = 3 * (fx - fp) / (stp - stx) + dx + dp;
        s = max([abs(theta), abs(dx), abs(dp)]);
        gamma = s * sqrt((theta / s)^2 - (dx / s) * (dp / s));
        if stp > stx; gamma = -gamma; end
        p = (gamma - dp) + theta;
        q = ((gamma - dp) + gamma) + dx;
        r = p / q;
        stpc = stp + r * (stx - stp);
        stpq = stp + (dp / (dp - dx)) * (stx - stp);
        if abs(stpc - stp) > abs(stpq - stp)
            stpf = stpc;
        else
            stpf = stpq;
        end
        brackt = true;
    elseif abs(dp) < abs(dx)
        theta = 3 * (fx - fp) / (stp - stx) + dx + dp;
        s = max([abs(theta), abs(dx), abs(dp)]);
        gamma = s * sqrt(max(0, (theta / s)^2 - (dx / s) * (dp / s)));
        if stp > stx; gamma = -gamma; end
        p = (gamma - dp) + theta;
        q = (gamma + (dx - dp)) + gamma;
        r = p / q;
        if r < 0 && gamma ~= 0
            stpc = stp + r * (stx - stp);
        elseif stp > stx
            stpc = stpmax;
        else
            stpc = stpmin;
        end
        stpq = stp + (dp / (dp - dx)) * (stx - stp);
        if brackt
            if abs(stpc - stp) < abs(stpq - stp)
                stpf = stpc;
            else
                stpf = stpq;
            end
            if stp > stx
                stpf = min(stp + 0.66 * (sty - stp), stpf);
            else
                stpf = max(stp + 0.66 * (sty - stp), stpf);
            end
        else
            if abs(stpc - stp) > abs(stpq - stp)
                stpf = stpc;
            else
                stpf = stpq;
            end
            stpf = min(stpmax, stpf);
            stpf = max(stpmin, stpf);
        end
    else
        if brackt
            theta = 3 * (fp - fy) / (sty - stp) + dy + dp;
            s = max([abs(theta), abs(dy), abs(dp)]);
            gamma = s * sqrt((theta / s)^2 - (dy / s) * (dp / s));
            if stp > sty; gamma = -gamma; end
            p = (gamma - dp) + theta;
            q = ((gamma - dp) + gamma) + dy;
            r = p / q;
            stpc = stp + r * (sty - stp);
            stpf = stpc;
        elseif stp > stx
            stpf = stpmax;
        else
            stpf = stpmin;
        end
    end
    if fp > fx
        sty = stp;
        fy = fp;
        dy = dp;
    else
        if sgnd < 0
            sty = stx;
            fy = fx;
            dy = dx;
        end
        stx = stp;
        fx = fp;
        dx = dp;
    end
    stp = stpf;
end
