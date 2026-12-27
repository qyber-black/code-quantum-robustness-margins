% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function c = worst_case_ray_coefficients(H_list, Hhat_lists, dt, d, q)
%WORST_CASE_RAY_COEFFICIENTS Sensitivity-aware worst-case coefficients along a static ray.
%   H_list     - cell{tau} of nominal interval Hamiltonians at the centre
%   Hhat_lists - cell{p}{tau} of structures
%   dt         - interval length, scalar or one per interval
%   d          - ray direction (p entries)
%   q          - pieces per interval (default 8)
%   c          - struct with path, a, b and correction. For x = r d,
%                theta_wc(U_0, U_x) <= min(path r, a r + b r^2). Use
%                qrobustness.lengthspace.chord_coefficients_radius with
%                the worst-case budget arccos F_T - arccos F_wc(U_0)
%
%   G_d = sum_j d_j G_j, Omega(t) = int_0^t G_d. a = ||Omega(T)||_c from
%   exact piece integrals. b bounds (1/2) int ||[Omega, G_d]||_2 dt by
%   the midpoint plus l h^2/4, l = 2 (||Omega(t_m)||_2 + h ||G_d||_2/2)
%   ||G_d'||_2, ||G_d'||_2 = ||[H_0^(k), H_d^(k)]||_2. path = C_wc(d).
%   Floating point.
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_ray_coefficients.

    if nargin < 5 || isempty(q)
        q = 8;
    end
    d = d(:).';
    p = numel(Hhat_lists);
    if numel(d) ~= p || any(~isfinite(d))
        error('qrobustness:worstcase:Direction', 'd must have one finite entry per structure.');
    end
    [H_list, Hhat_lists] = qrobustness.lengthspace.unit_intervals(H_list, Hhat_lists, dt);
    tau = numel(H_list);
    combined = cell(1, tau);
    derivs = zeros(1, tau);
    path = 0;
    for k = 1:tau
        combined{k} = zeros(size(H_list{1}));
        for j = 1:p
            combined{k} = combined{k} + d(j) * Hhat_lists{j}{k};
        end
        derivs(k) = norm(H_list{k} * combined{k} - combined{k} * H_list{k}, 2);
        path = path + qrobustness.states.half_spread(combined{k});
    end
    pieces = qrobustness.lengthspace.interaction_pieces(H_list, {combined}, 1, q);
    N = size(H_list{1}, 1);
    omega = zeros(N);
    remainder = 0;
    correction = 0;
    for i = 1:numel(pieces)
        pc = pieces(i);
        h = pc.h;
        at_mid = omega + pc.half;
        value = norm(at_mid * pc.mid - pc.mid * at_mid, 2);
        slope = 2 * (norm(at_mid, 2) + 0.5 * h * pc.spec) * derivs(pc.interval);
        remainder = remainder + h * value + slope * h * h / 4;
        correction = correction + slope * h * h / 4;
        omega = omega + pc.whole;
    end
    a = qrobustness.states.half_spread(omega);
    if any(~isfinite([a, path, remainder, correction]))
        error('qrobustness:worstcase:Scale', 'Worst-case chord coefficients are not representable.');
    end
    c = struct('path', path, 'a', a, 'b', remainder / 2, 'correction', correction / 2);
end
