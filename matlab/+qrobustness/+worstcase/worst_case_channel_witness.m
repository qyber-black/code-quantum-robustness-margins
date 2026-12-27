% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function w = worst_case_channel_witness(S, Uf, varargin)
%WORST_CASE_CHANNEL_WITNESS Floating search for an input with a low channel fidelity.
%   S  - column-stacked superoperator (N^2 x N^2)
%   Uf - unitary target (N x N)
%   w  - struct with fields
%          value      - F at psi, an upper bound on F_wcch up to rounding
%          psi        - unit input (N x n_anc), sum_a psi(:, a) kron |a>
%          start      - start index (0 psi0, 1 arc state, 2 maximally
%                       entangled, then the fixed starts)
%          iterations - gradient steps from that start
%
%   Minimises worst_case_channel_value over unit psi in C^N kron C^n_anc
%   by sphere gradient descent with Armijo backtracking. Any input
%   bounds F_wcch above; the search proves no lower bound. Enclose the
%   value at the returned psi to certify a violation.
%
%   Name-value options:
%     'ancilla' - ancilla dimension (default N, which suffices)
%     'psi0'    - additional first start (N-vector or N x k), padded with
%                 zero columns
%     'extra'   - number of fixed full-rank starts (default 4)
%     'maxiter' - gradient steps per start (default 2000)
%     'gtol'    - gradient-norm stop (default 1e-10)
%
%   Starts: psi0; arc state of leading Kraus operator K0 (row-major top
%   eigenvector of the Choi matrix; sum of eigenvectors of Uf' K0 at the
%   ends of the shortest arc holding the eigenvalue angles); maximally
%   entangled state; then fixed starts
%   X_k(a, b) = exp(1i (1.1 a^2 + 2.7 b + 0.37 k))
%   (1 + 0.5 cos(a + 3 b + k)), 0-based a, b.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_channel_witness.

    ip = inputParser;
    addParameter(ip, 'ancilla', []);
    addParameter(ip, 'psi0', []);
    addParameter(ip, 'extra', 4);
    addParameter(ip, 'maxiter', 2000);
    addParameter(ip, 'gtol', 1e-10);
    parse(ip, varargin{:});
    N = size(Uf, 1);
    if ~ismatrix(S) || ~ismatrix(Uf) || N == 0 || size(Uf, 2) ~= N || ~isequal(size(S), N^2 * [1, 1])
        error('qrobustness:worstcase:Channel', 'S must be N^2 x N^2 for an N x N target.');
    end
    if ~all(isfinite(S(:))) || ~all(isfinite(Uf(:)))
        error('qrobustness:worstcase:Channel', 'S and Uf must be finite.');
    end
    ancilla = ip.Results.ancilla;
    if isempty(ancilla)
        ancilla = N;
    end
    if ancilla < 1
        error('qrobustness:worstcase:Ancilla', 'ancilla must be at least 1.');
    end
    psi0 = ip.Results.psi0;
    T = qrobustness.lindblad.unitary_superop(Uf)' * S;
    starts = witness_starts(S, Uf, N, ancilla, ip.Results.extra, psi0);
    first = 1;
    if ~isempty(psi0)
        first = 0;
    end
    w = struct('value', Inf, 'psi', [], 'start', -1, 'iterations', 0);
    for i = 1:numel(starts)
        if ~any(starts{i}(:))
            continue
        end
        [F, Xb, it] = descend(T, N, starts{i}, ip.Results.maxiter, ip.Results.gtol);
        if F < w.value
            w = struct('value', F, 'psi', Xb, 'start', i - 1 + first, 'iterations', it);
        end
    end
end

function starts = witness_starts(S, Uf, N, ancilla, extra, psi0)
    starts = {};
    if ~isempty(psi0)
        X = reshape(psi0, N, []);
        if size(X, 2) > ancilla
            error('qrobustness:worstcase:Ancilla', 'psi0 has more columns than the ancilla dimension.');
        end
        Z = zeros(N, ancilla);
        Z(:, 1:size(X, 2)) = X;
        starts{end + 1} = Z;
    end
    J = qrobustness.lindblad.choi_matrix(S);
    J = (J + J') / 2;
    [V, D] = eig(J);
    [~, top] = max(real(diag(D)));
    K0 = reshape(V(:, top), N, N).';
    [E, L] = eig(Uf' * K0);
    ang = angle(diag(L));
    [a, order] = sort(ang);
    gaps = [diff(a); a(1) + 2 * pi - a(end)];
    [~, g] = max(gaps);
    i_lo = order(mod(g, N) + 1);
    i_hi = order(g);
    x = E(:, i_lo) / norm(E(:, i_lo));
    if i_hi ~= i_lo
        x = x + E(:, i_hi) / norm(E(:, i_hi));
    end
    Z = zeros(N, ancilla);
    Z(:, 1) = x;
    starts{end + 1} = Z;
    Z = zeros(N, ancilla);
    for b = 1:min(N, ancilla)
        Z(b, b) = 1;
    end
    starts{end + 1} = Z;
    rows = (0:N - 1).';
    cols = 0:ancilla - 1;
    for k = 1:extra
        starts{end + 1} = exp(1i * (1.1 * rows .* rows + 2.7 * cols + 0.37 * k)) ...
                          .* (1 + 0.5 * cos(rows + 3 * cols + k)); %#ok<AGROW>
    end
end

function [F, X, it] = descend(T, N, X, maxiter, gtol)
    % Gradient descent on the unit sphere with Armijo backtracking.
    X = X / norm(X, 'fro');
    [F, g] = value_grad(T, N, X);
    t = 1;
    it = 0;
    while it < maxiter
        gn2 = real(g(:)' * g(:));
        if sqrt(gn2) <= gtol
            break
        end
        accepted = false;
        for bt = 1:60
            Xn = X - t * g;
            Xn = Xn / norm(Xn, 'fro');
            [Fn, gnew] = value_grad(T, N, Xn);
            if Fn <= F - 1e-4 * t * gn2
                accepted = true;
                break
            end
            t = t / 2;
        end
        if ~accepted
            break
        end
        progress = F - Fn;
        X = Xn;
        F = Fn;
        g = gnew;
        t = 2 * t;
        it = it + 1;
        if progress <= 1e-15
            break
        end
    end
end

function [F, g] = value_grad(T, N, X)
    % F(R) = Tr(T kron(conj(R), R)), R = X X' / ||X||_F^2. Blocks T_ik:
    % dF = Tr(G dR), G = M.' + P, M(i, k) = Tr(T_ik R),
    % P = sum_ik conj(R(k, i)) T_ik. Sphere gradient:
    % 2 (G_h - Tr(G_h R)) X / s.
    s = real(X(:)' * X(:));
    R = (X * X') / s;
    M = zeros(N);
    P = zeros(N);
    for i = 1:N
        for k = 1:N
            B = T((i - 1) * N + (1:N), (k - 1) * N + (1:N));
            M(i, k) = sum(sum(B .* R.'));
            P = P + conj(R(k, i)) * B;
        end
    end
    F = real(trace(P * R));
    G = M.' + P;
    Gh = (G + G') / 2;
    c = real(trace(Gh * R));
    g = 2 * (Gh * X - c * X) / s;
end
