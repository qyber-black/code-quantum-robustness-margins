% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function rep = check_absorption(FT, N, n, seed)
%CHECK_ABSORPTION Angular absorption: achieved-gate fidelity >= F_eff implies F >= F_T.
%   FT   - threshold F_T
%   N    - dimension
%   n    - number of random target/nominal/perturbed triples (default 200)
%   seed - seed of qrobustness.nprandom.default_rng (default 0)
%   rep  - check_report, tolerance 1e-12. Triples whose perturbation
%          overshoots F_eff, or with F_eff = 1, are omitted
%
%   Peer of python/src/qrobustness/verify.py:check_absorption.

    if nargin < 3 || isempty(n); n = 200; end
    if nargin < 4 || isempty(seed); seed = 0; end
    g = qrobustness.nprandom.default_rng(seed);
    worst = Inf;
    arg = [];
    n_done = 0;
    for i = 0:(n - 1)
        [Uf, g] = qrobustness.verify.unitary_group_rvs(g, N);
        % Achieved gate: slight random rotation of the target.
        [A, g] = complex_normal(g, N);
        Hp = (A + A') / 2;
        [u, g] = qrobustness.nprandom.uniform(g, 0, 0.9);
        eps_angle = u * acos(FT);
        Hp = Hp * (eps_angle / max(norm(Hp, 2), 1e-300));
        US = expm(-1i * Hp) * Uf;
        eps0 = 1 - qrobustness.gate_fidelity(US, Uf);
        F_eff = qrobustness.kosut.effective_threshold(FT, eps0, 'angular');
        if F_eff >= 1
            continue
        end
        % Perturbed evolution placed at the achieved-gate threshold.
        theta_room = acos(F_eff);
        [B, g] = complex_normal(g, N);
        Hq = (B + B') / 2;
        Hq = Hq * (theta_room / max(norm(Hq, 2), 1e-300));
        U = expm(-1i * Hq) * US;
        if qrobustness.gate_fidelity(U, US) < F_eff
            continue
        end
        slack = qrobustness.gate_fidelity(U, Uf) - FT;
        n_done = n_done + 1;
        if slack < worst
            worst = slack;
            arg = i;
        end
    end
    rep = qrobustness.verify.check_report('absorption', n_done, worst, 1e-12, arg);
end

function [A, g] = complex_normal(g, N)
    % standard_normal((N, N)) + 1j standard_normal((N, N)), C order.
    [a, g] = qrobustness.nprandom.standard_normal(g, N * N);
    [b, g] = qrobustness.nprandom.standard_normal(g, N * N);
    A = reshape(a, N, N).' + 1i * reshape(b, N, N).';
end
