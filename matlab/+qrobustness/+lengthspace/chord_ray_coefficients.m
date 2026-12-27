% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function c = chord_ray_coefficients(H_list, Hhat_lists, dt, d, q)
%CHORD_RAY_COEFFICIENTS Sensitivity-aware coefficients for a piecewise-constant nominal.
%   H_list     - cell{tau} of nominal interval Hamiltonians at the centre
%   Hhat_lists - cell{p}{tau} of structures
%   dt         - interval length, scalar or one per interval
%   d          - ray direction (p entries)
%   q          - pieces per interval (default 8)
%   c          - struct with path, a, b and correction: for x = r d,
%                theta(U_0, U_x) <= min(path r, a r + b r^2)
%
%   a = ||Omega(T)||_F / sqrt(N) from exact piece integrals of G_d.
%   b bounds int ||[Omega(t), G_d(t)]||_F dt / (2 sqrt(N)) by the
%   midpoint plus l h^2 / 4, l = 2 (||Omega(t_m)||_F + h ||G_d||_F / 2)
%   ||G_d'||_F. correction is that added part. Floating point.
%
%   Peer of python/src/qrobustness/lengthspace.py:chord_ray_coefficients.

    if nargin < 5 || isempty(q)
        q = 8;
    end
    d = d(:).';
    p = numel(Hhat_lists);
    if numel(d) ~= p || any(~isfinite(d))
        error('qrobustness:chord:Direction', 'd must have one finite entry per structure.');
    end
    [H_list, Hhat_lists] = qrobustness.lengthspace.unit_intervals(H_list, Hhat_lists, dt);
    tau = numel(H_list);
    combined = cell(1, tau);
    for k = 1:tau
        combined{k} = zeros(size(H_list{1}));
        for j = 1:p
            combined{k} = combined{k} + d(j) * Hhat_lists{j}{k};
        end
    end
    pieces = qrobustness.lengthspace.interaction_pieces(H_list, {combined}, 1, q);
    N = size(H_list{1}, 1);
    scale = sqrt(N);
    omega = zeros(N);
    path = 0;
    remainder = 0;
    correction = 0;
    for i = 1:numel(pieces)
        pc = pieces(i);
        h = pc.h;
        at_mid = omega + pc.half;
        value = norm(at_mid * pc.mid - pc.mid * at_mid, 'fro');
        slope = 2 * (norm(at_mid, 'fro') + 0.5 * h * pc.fro) * pc.deriv;
        remainder = remainder + h * value + slope * h * h / 4;
        correction = correction + slope * h * h / 4;
        path = path + h * pc.fro;
        omega = omega + pc.whole;
    end
    a = norm(omega, 'fro');
    if any(~isfinite([a, path, remainder, correction]))
        error('qrobustness:chord:Scale', 'Chord coefficients are not representable.');
    end
    c = struct('path', path / scale, 'a', a / scale, ...
               'b', remainder / (2 * scale), 'correction', correction / (2 * scale));
end
