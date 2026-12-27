% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function box = chord_box(H_list, Hhat_lists, dt, m, varargin)
%CHORD_BOX Sensitivity-aware certificate for the trajectory box |delta_j| <= m_j.
%   H_list     - cell{tau} of nominal interval Hamiltonians
%   Hhat_lists - cell{p}{tau} of structures
%   dt         - interval length, scalar or one per interval
%   m          - box half-widths (p entries)
%   box        - m, A_dual, A_gram, A = min(A_dual, A_gram), B, path,
%                rho, n_grid; every trajectory in the box has Choi angle
%                at most min(path, A + B)
%
%   Name-value options:
%     'q'        - pieces per interval (default 8)
%     'grid_n'   - grid points per free coordinate of a cube face (default
%                  the largest within max_grid)
%     'max_grid' - largest sphere grid evaluated (default 200000)
%
%   Integrals: midpoint values plus slope terms from
%   ||G_j'||_F = ||[H_0, H_j]||_F. A_dual is the Frobenius dual supremum
%   on a cube-face grid of covering radius rho, plus rho times
%   int sum_j m_j ||Gbar_j||_F (Inf when the grid is too large). A_gram =
%   sqrt(int int sum_jk m_j m_k |<G_j(s), G_k(t)>|) / sqrt(N) in every
%   dimension. Floating point.
%
%   Peer of python/src/qrobustness/timevarying.py:chord_box.

    ip = inputParser;
    addParameter(ip, 'q', 8);
    addParameter(ip, 'grid_n', []);
    addParameter(ip, 'max_grid', 200000);
    parse(ip, varargin{:});
    q = ip.Results.q;
    grid_n = ip.Results.grid_n;
    max_grid = ip.Results.max_grid;

    m = m(:).';
    p = numel(Hhat_lists);
    if numel(m) ~= p || any(~isfinite(m) | m < 0)
        error('qrobustness:chord:Box', 'm must have one finite nonnegative entry per structure.');
    end
    [H_list, Hhat_lists] = qrobustness.lengthspace.unit_intervals(H_list, Hhat_lists, dt, m);
    pieces = qrobustness.lengthspace.interaction_pieces(H_list, Hhat_lists, 1, q);
    N = size(H_list{1}, 1);
    scale = sqrt(N);
    n_p = numel(pieces);
    h = [pieces.h];
    g = reshape([pieces.fro], p, n_p).';
    s = reshape([pieces.spec], p, n_p).';
    c = reshape([pieces.deriv], p, n_p).';

    % Path gauge of Theorem 1(2) with per-interval durations.
    tau = numel(H_list);
    signs = ones(2^p, p);
    for v = 0:2^p - 1
        for j = 1:p
            if ~bitand(v, 2^(j - 1))
                signs(v + 1, j) = -1;
            end
        end
    end
    path = 0;
    for k = 1:tau
        centered = zeros(N, N, p);
        for j = 1:p
            S = Hhat_lists{j}{k};
            centered(:, :, j) = S - trace(S) / N * eye(N);
        end
        best_path = 0;
        for v = 1:size(signs, 1)
            S = sum(centered .* reshape(signs(v, :), 1, 1, p), 3);
            best_path = max(best_path, norm(S, 'fro'));
        end
        path = path + best_path / scale;
    end

    % Real coordinates of the midpoint structures.
    basis = qrobustness.timevarying.traceless_hermitian_basis(N);
    D = N * N - 1;
    flat = reshape(basis, N * N, D);
    n_items = n_p * p;
    coords = zeros(n_items, D);
    weight = zeros(n_items, 1);
    slope = zeros(n_items, 1);
    norms = zeros(n_items, 1);
    for P = 1:n_p
        for j = 1:p
            row = (P - 1) * p + j;
            x = pieces(P).mid(:, :, j);
            coords(row, :) = real(x(:).' * conj(flat));
            weight(row) = h(P);
            slope(row) = c(P, j) * h(P)^2;
            norms(row) = g(P, j) * h(P);
        end
    end

    % Gram bound with slope terms.
    weighted = coords .* weight;
    gram_scale = max([0; abs(weighted(:))]);
    gram_main = 0;
    if gram_scale > 0 && isfinite(gram_scale)
        % Restore units after the square root of the scaled Gram sum.
        weighted = weighted / gram_scale;
        for start = 1:512:n_items
            stop = min(start + 511, n_items);
            gram_main = gram_main + sum(sum(abs(weighted(start:stop, :) * weighted.')));
        end
    end
    main_root = gram_scale * (sqrt(gram_main) / scale);
    corr_root = sqrt(sum(slope)) * (sqrt(sum(norms)) / sqrt(2 * N));
    A_gram = hypot(main_root, corr_root);
    if ~isfinite(A_gram) || (gram_scale == 0 && path > 0)
        A_gram = path;
    end

    % Dual supremum on a certified sphere grid.
    if isempty(grid_n) && D >= 2
        grid_n = floor((max_grid / (2 * D))^(1 / (D - 1)));
    end
    A_dual = Inf;
    rho = NaN;
    n_grid = 0;
    if D == 0
        A_dual = 0;
        rho = 0;
    elseif ~isempty(grid_n) && grid_n >= 1 && 2 * D * grid_n^(D - 1) <= max_grid
        delta = sqrt(D - 1) / grid_n;
        if delta < 1
            rho = asin(delta);
            centres = -1 + (2 * (0:grid_n - 1) + 1) / grid_n;
            grids = cell(1, D - 1);
            [grids{:}] = ndgrid(centres);
            free = zeros(numel(grids{1}), D - 1);
            for i = 1:D - 1
                free(:, i) = grids{i}(:);
            end
            best = 0;
            for axis = 1:D
                for sgn = [-1, 1]
                    pts = [free(:, 1:axis - 1), sgn * ones(size(free, 1), 1), free(:, axis:end)];
                    pts = pts ./ sqrt(sum(pts.^2, 2));
                    best = max(best, max(abs(pts * coords.') * weight));
                    n_grid = n_grid + size(pts, 1);
                end
            end
            A_dual = (best + rho * sum(norms) + 0.25 * sum(slope)) / scale;
        end
    end

    % Commutator remainder: square cells across pieces, triangles within a piece.
    comm_scale = max([s(:); c(:); realmin]);
    s = s / comm_scale;
    c = c / comm_scale;
    alpha = sum(c .* h(:).^2, 2).';
    beta = sum(s .* h(:), 2).';
    later_alpha = fliplr(cumsum(fliplr(alpha)));
    later_beta = fliplr(cumsum(fliplr(beta)));
    cross = 0;
    for P = 1:n_p - 1
        cross = cross + 0.5 * (alpha(P) * later_beta(P + 1) + beta(P) * later_alpha(P + 1));
        for j = 1:p
            if m(j) == 0
                continue
            end
            xj = pieces(P).mid(:, :, j) / comm_scale;
            for Q = P + 1:n_p
                for k = 1:p
                    y = pieces(Q).mid(:, :, k) / comm_scale;
                    cross = cross + h(P) * h(Q) * norm(xj * y - y * xj, 'fro');
                end
            end
        end
    end
    within = 0;
    for P = 1:n_p
        for j = 1:p
            for k = 1:p
                xj = pieces(P).mid(:, :, j) / comm_scale;
                xk = pieces(P).mid(:, :, k) / comm_scale;
                value = norm(xj * xk - xk * xj, 'fro');
                drift = (c(P, j) * s(P, k) + s(P, j) * c(P, k)) * h(P);
                within = within + 0.5 * h(P)^2 * (value + drift);
            end
        end
    end
    comm = (cross + within) / (2 * scale);
    B = comm_scale * (comm_scale * comm);
    if ~isfinite(B) || (comm > 0 && B < realmin)
        % Path radius when the quadratic coefficient is out of range.
        B = Inf;
    end
    if any(~isfinite([A_gram, path])) || (n_grid > 0 && ~isfinite(A_dual))
        error('qrobustness:chord:Scale', 'Trajectory-box coefficients are not representable.');
    end
    box = struct('m', m, 'A_dual', A_dual, 'A_gram', A_gram, 'A', min(A_dual, A_gram), ...
                 'B', B, 'path', path, 'rho', rho, 'n_grid', n_grid);
end
