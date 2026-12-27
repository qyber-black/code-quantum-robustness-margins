% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function a = worst_case_gauge_alpha(g)
%WORST_CASE_GAUGE_ALPHA Upper bound on max of C_wc over the Euclidean unit sphere.
%   g - from qrobustness.worstcase.worst_case_gauge
%
%   Smaller of the Gram bound
%   sqrt(t_f lambda_max(sum_k dt_k P^(k))/2) (from
%   ||X||_c <= ||Xbar||_F/sqrt(2) and Cauchy-Schwarz; P^(k) traceless
%   Grams) and the separable bound |s|_2, s_j = sum_k dt_k ||H_j^(k)||_c.
%
%   Peer of python/src/qrobustness/worstcase.py:WorstCaseGauge.alpha.

    p = g.p;
    N = size(g.structures, 1);
    P = zeros(p);
    for k = 1:numel(g.dts)
        F = reshape(g.structures(:, :, :, k), N * N, p);
        P = P + g.dts(k) * real(F' * F);
    end
    lam = max(eig((P + P.') / 2));
    gram = sqrt(max(0, sum(g.dts) * lam) / 2);
    speeds = zeros(p, 1);
    for j = 1:p
        e = zeros(p, 1);
        e(j) = 1;
        speeds(j) = qrobustness.worstcase.worst_case_gauge_separable(g, e);
    end
    a = min(gram, norm(speeds));
end
