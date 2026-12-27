% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function tr = circuit_trajectory_coefficients(H_list, dH_list, dt, q)
%CIRCUIT_TRAJECTORY_COEFFICIENTS Relaxation of Eq. (11) over |delta(t)| <= m.
%   tr = qrobustness.berberich.circuit_trajectory_coefficients(H_list,
%       dH_list, dt, q)
%
%   Gate k is interval k. w_k = ||Hhat^(k)||_c, phi_k = m dt w_k,
%   kappa(phi) = phi/sin(phi), c_k = ||[H^(k), Hhat^(k)]||_2,
%   rho_k = (1/2) int_0^dt (dt - t) min(2 w_k^2, 2 w_k c_k t) dt,
%   r_k = kappa(phi_k) m^2 rho_k. Window bounds a_j are triangle or Gram,
%   as worstcase.worst_case_box on intervals j..tau, q pieces (default 8).
%     s <= min(P_1, m a_1 + Q_1),
%     C <= sum_j phi_j min(P_(j+1), m a_(j+1) + Q_(j+1)),
%   P_j = sum_(k>=j) phi_k, Q_j = sum_(k>=j) r_k. Derivation: Python
%   CircuitTrajectory docstring. Fields: dt, w, comm, rho, a_suffix
%   (tau+1 entries, last 0), a_gram, a_tri.
%
%   Peer of python/src/qrobustness/berberich.py:circuit_trajectory_coefficients.

    if nargin < 4 || isempty(q); q = 8; end
    tau = numel(H_list);
    w = zeros(1, tau);
    comm = zeros(1, tau);
    rho = zeros(1, tau);
    for k = 1:tau
        A = dH_list{k};
        H = H_list{k};
        e = eig((A + A') / 2);
        w(k) = 0.5 * (max(e) - min(e));
        K = 1i * (H * A - A * H);
        comm(k) = max(abs(eig((K + K') / 2)));
        rho(k) = within_remainder(w(k), comm(k), dt);
    end
    pieces = qrobustness.lengthspace.interaction_pieces(H_list, {dH_list}, dt, q);
    P = numel(pieces);
    N = size(H_list{1}, 1);
    flat = zeros(P, N * N);
    h = zeros(1, P);
    deriv = zeros(1, P);
    fro = zeros(1, P);
    for i = 1:P
        h(i) = pieces(i).h;
        flat(i, :) = reshape(pieces(i).mid(:, :, 1).', 1, []) * h(i);
        deriv(i) = pieces(i).deriv(1);
        fro(i) = pieces(i).fro(1);
    end
    gram = abs(real(conj(flat) * flat.'));
    cum = rot90(cumsum(cumsum(rot90(gram, 2), 1), 2), 2);
    main = [diag(cum).', 0];
    slope = [fliplr(cumsum(fliplr(deriv .* h .* h))), 0];
    norms = [fliplr(cumsum(fliplr(fro .* h))), 0];
    full = sqrt(main / 2 + slope .* norms / 4);
    gram_bound = full(1:q:end);
    tri = [fliplr(cumsum(fliplr(dt * w))), 0];
    a_suffix = min(tri, gram_bound(1:tau + 1));
    a_suffix(tau + 1) = 0;
    tr = struct('dt', dt, 'w', w, 'comm', comm, 'rho', rho, 'a_suffix', a_suffix, ...
                'a_gram', gram_bound(1), 'a_tri', tri(1));
end

function rho = within_remainder(w, c, dt)
%WITHIN_REMAINDER (1/2) int_0^dt (dt - t) min(2 w^2, 2 w c t) dt.
    if w == 0 || c == 0
        rho = 0;
        return
    end
    t_star = w / c;
    if t_star >= dt
        rho = w * c * dt^3 / 6;
    else
        rho = w * c * (dt * t_star^2 / 2 - t_star^3 / 3) + w * w * (dt - t_star)^2 / 2;
    end
end
