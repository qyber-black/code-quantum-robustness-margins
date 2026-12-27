% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function model = dual_model(H_list, dH_list, dt, n)
%DUAL_MODEL Data of the qubit dual-grid bound, evaluable at a constant shift.
%   model = qrobustness.kosut.dual_model(H_list, dH_list, dt, n)
%
%   Python DualModel fields: lo (max_grid g / T, lower bound on the
%   traceless-part supremum), cos_rho, traces (tau_k per interval), dt,
%   T, and value. model.value(d) is trajectory_dual_bound for
%   Hhat^(k) - d I (only the trace part changes). n cell centres per
%   cube-face coordinate (default 64). 2 x 2 Hamiltonians only.
%
%   Peer of python/src/qrobustness/kosut.py:dual_model.

    if nargin < 4 || isempty(n); n = 64; end
    if ~isequal(size(H_list{1}), [2 2])
        error('qrobustness:kosut:DualQubit', ...
            'trajectory_dual_bound needs 2 x 2 Hamiltonians.');
    end
    if n * n <= 2
        error('qrobustness:kosut:DualGrid', 'dual grid needs n^2 > 2.');
    end
    tau = numel(H_list);
    T = tau * dt;
    c = -1 + (2 * (0:n - 1) + 1) / n;
    [a, b] = ndgrid(c, c);
    free = [a(:), b(:)];
    one = ones(n * n, 1);
    dirs = [one, free; free(:, 1), one, free(:, 2); free, one];
    norm_dirs = sqrt(sum(dirs.^2, 2));
    g = zeros(size(dirs, 1), 1);
    traces = zeros(1, tau);
    P = eye(2);
    for k = 1:tau
        H = H_list{k};
        A = dH_list{k};
        t_k = real(trace(A)) / 2;
        traces(k) = t_k;
        bv = bloch(P' * A * P);
        hv = bloch(P' * H * P);
        hn = norm(hv);
        if hn > 0
            u = hv / hn;
            u0 = (bv.' * u) * u;
            u1 = bv - u0;
            u2 = -cross(u, u1);
        else
            u0 = bv;
            u1 = zeros(3, 1);
            u2 = zeros(3, 1);
        end
        g = g + abs_integral(dirs * u0, dirs * u1, dirs * u2, 2 * hn, dt);
        [V, D] = eig((H + H') / 2);
        lam = real(diag(D));
        P = V * diag(exp(-1i * dt * lam)) * V' * P;
    end
    lo = max(g ./ norm_dirs) / T;
    cos_rho = sqrt(1 - 2 / (n * n));
    model = struct('lo', lo, 'cos_rho', cos_rho, 'traces', traces, 'dt', dt, 'T', T);
    model.value = @(d) dual_value(model, d);
end

function hi = dual_value(m, d)
%DUAL_VALUE Dual-grid upper bound for structures shifted by -d I.
    if nargin < 2 || isempty(d); d = 0; end
    tau_sum = 0;
    for k = 1:numel(m.traces)
        tau_sum = tau_sum + abs(m.traces(k) - d) * m.dt;
    end
    hi = m.lo / m.cos_rho + tau_sum / m.T;
end

function v = bloch(X)
%BLOCH Bloch vector Re tr(X sigma_i)/2 of a 2 x 2 matrix (column).
    v = [real(X(1, 2) + X(2, 1)); real(1i * (X(1, 2) - X(2, 1))); real(X(1, 1) - X(2, 2))] / 2;
end

function g = abs_integral(alpha, beta, gamma, omega, dt)
%ABS_INTEGRAL Exact int_0^dt |alpha + beta cos(omega s) + gamma sin(omega s)| ds.
%   Column vectors alpha, beta, gamma. Zeros split [0, dt] into
%   one-sign pieces; the antiderivative gives the integral.
    if omega <= 0
        g = dt * abs(alpha + beta);
        return
    end
    R = hypot(beta, gamma);
    psi = atan2(gamma, beta);
    crossing = abs(alpha) < R;
    ratio = zeros(size(alpha));
    ratio(crossing) = -alpha(crossing) ./ R(crossing);
    theta = acos(min(max(ratio, -1), 1));
    jmax = ceil(omega * dt / (2 * pi)) + 1;
    js = -1:jmax;
    z = [(psi + theta + 2 * pi * js) / omega, (psi - theta + 2 * pi * js) / omega];
    inside = crossing & z > 0 & z < dt;
    z(~inside) = dt;
    z = sort(z, 2);
    m = numel(alpha);
    pts = [zeros(m, 1), z, dt * ones(m, 1)];
    F = alpha .* pts + (beta .* sin(omega * pts) + 2 * gamma .* sin(0.5 * omega * pts).^2) / omega;
    g = sum(abs(diff(F, 1, 2)), 2);
end
