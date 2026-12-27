% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function box = worst_case_box(H_list, Hhat_lists, dt, m, q)
%WORST_CASE_BOX Worst-case sensitivity-aware certificate for the box |delta_j| <= m_j.
%   H_list     - cell{tau} of nominal interval Hamiltonians
%   Hhat_lists - cell{p}{tau} of structures
%   dt         - interval length, scalar or one per interval
%   m          - box half-widths (p entries)
%   q          - pieces per interval (default 8)
%   box        - m, A_sep, A_gram, A = min(A_sep, A_gram), B, path;
%                every trajectory in the box has
%                theta_wc(U_0, U_delta) <= min(path, A + B)
%
%   A_sep = sum_j m_j int ||G_j||_c. A_gram is chord_box's Gram bound
%   with sqrt(2) in place of sqrt(N) (||X||_c <= ||Xbar||_F/sqrt(2)).
%   B bounds (1/2) int_0^T int_0^t sum_jk m_j m_k ||[G_j(s), G_k(t)]||_2
%   ds dt, with slope terms from ||[H_0, H_j]||_2 and ||G_k||_2. path is
%   worst_case_gauge_C_box. Scaling the box by r scales A and path by r
%   and B by r^2. Floating point.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_box.

    if nargin < 5 || isempty(q)
        q = 8;
    end
    m = m(:).';
    p = numel(Hhat_lists);
    if numel(m) ~= p || any(~isfinite(m) | m < 0)
        error('qrobustness:worstcase:Box', 'm must have one finite nonnegative entry per structure.');
    end
    [H_list, Hhat_lists] = qrobustness.lengthspace.unit_intervals(H_list, Hhat_lists, dt, m);
    pieces = qrobustness.lengthspace.interaction_pieces(H_list, Hhat_lists, 1, q);
    N = size(H_list{1}, 1);
    tau = numel(H_list);
    n_p = numel(pieces);
    h = [pieces.h];
    g = reshape([pieces.fro], p, n_p).';
    s = reshape([pieces.spec], p, n_p).';
    c_fro = reshape([pieces.deriv], p, n_p).';
    spec_derivs = zeros(tau, p);
    for k = 1:tau
        for j = 1:p
            S = Hhat_lists{j}{k};
            spec_derivs(k, j) = norm(H_list{k} * S - S * H_list{k}, 2);
        end
    end
    c = spec_derivs([pieces.interval], :);

    [path, A_sep] = path_and_separable(Hhat_lists, p, tau, N);
    [A_gram, gram_scale] = gram_bound(pieces, h, g, c_fro, p, n_p, N);
    if ~isfinite(A_gram) || (gram_scale == 0 && path > 0)
        A_gram = path;
    end
    B = commutator_bound(pieces, h, s, c, m, p, n_p);
    if any(~isfinite([A_gram, A_sep, path]))
        error('qrobustness:worstcase:Scale', 'Worst-case box coefficients are not representable.');
    end
    box = struct('m', m, 'A_sep', A_sep, 'A_gram', A_gram, 'A', min(A_sep, A_gram), ...
                 'B', B, 'path', path);
end

function [path, A_sep] = path_and_separable(Hhat_lists, p, tau, N)
    % Box path gauge and separable bound, exact for measurable trajectories.
    path = 0;
    A_sep = 0;
    for k = 1:tau
        centred = zeros(N, N, p);
        for j = 1:p
            centred(:, :, j) = qrobustness.traceless(Hhat_lists{j}{k});
            A_sep = A_sep + qrobustness.states.half_spread(centred(:, :, j));
        end
        best = 0;
        for v = 0:2^p - 1
            sig = -ones(1, 1, p);
            sig(logical(bitget(v, 1:p))) = 1;
            best = max(best, qrobustness.states.half_spread(sum(centred .* sig, 3)));
        end
        path = path + best;
    end
end

function [A_gram, gram_scale] = gram_bound(pieces, h, g, c_fro, p, n_p, N)
    % chord_box Gram bound with sqrt(2) in place of sqrt(N).
    n_items = n_p * p;
    rows = zeros(n_items, N * N);
    weight = zeros(n_items, 1);
    slope = zeros(n_items, 1);
    norms = zeros(n_items, 1);
    for P = 1:n_p
        for j = 1:p
            row = (P - 1) * p + j;
            x = pieces(P).mid(:, :, j);
            rows(row, :) = x(:).';
            weight(row) = h(P);
            slope(row) = c_fro(P, j) * h(P)^2;
            norms(row) = g(P, j) * h(P);
        end
    end
    weighted = rows .* weight;
    gram_scale = max([0; abs(weighted(:))]);
    gram_main = 0;
    if gram_scale > 0 && isfinite(gram_scale)
        weighted = weighted / gram_scale;
        for start = 1:512:n_items
            stop = min(start + 511, n_items);
            block = real(conj(weighted(start:stop, :)) * weighted.');
            gram_main = gram_main + sum(abs(block(:)));
        end
    end
    main_root = gram_scale * (sqrt(gram_main) / sqrt(2));
    corr_root = sqrt(sum(slope)) * (sqrt(sum(norms)) / 2);
    A_gram = hypot(main_root, corr_root);
end

function B = commutator_bound(pieces, h, s, c, m, p, n_p)
    % Spectral-norm commutator remainder: square cells across pieces,
    % triangles within a piece.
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
                    cross = cross + h(P) * h(Q) * norm(xj * y - y * xj, 2);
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
                value = norm(xj * xk - xk * xj, 2);
                drift = (c(P, j) * s(P, k) + s(P, j) * c(P, k)) * h(P);
                within = within + 0.5 * h(P)^2 * (value + drift);
            end
        end
    end
    comm = (cross + within) / 2;
    B = comm_scale * (comm_scale * comm);
    if ~isfinite(B) || (comm > 0 && B < realmin)
        % Path radius when the quadratic coefficient is out of range.
        B = Inf;
    end
end
