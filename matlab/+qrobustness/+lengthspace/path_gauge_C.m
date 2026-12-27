% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function v = path_gauge_C(g, x)
%PATH_GAUGE_C Gauge value C(x) = dt sum_k sqrt(x' G^(k) x).
%   g - from qrobustness.lengthspace.path_gauge
%   x - parameter vector
%
%   Peer of python/src/qrobustness/lengthspace.py:PathGauge.C.

    x = x(:);
    if numel(x) ~= size(g.grams{1}, 1) || ~isreal(x) || any(~isfinite(x))
        error('Expected one finite real displacement per structure');
    end
    if ~isfinite(g.dt) || g.dt < 0
        error('Expected finite nonnegative duration');
    end
    v = 0;
    if ~any(x)
        return
    end
    for k = 1:numel(g.grams)
        G = g.grams{k};
        square = x' * G * x;
        scale = abs(x)' * abs(G) * abs(x);
        if ~isfinite(scale) || ~isfinite(square)
            error('Gram cost is not representable');
        end
        if square <= 1e-10 * scale
            if ~isfield(g, 'operators')
                error('Unresolved Gram cancellation requires original operators');
            end
            % Prove cancellation from the inputs before rounding products.
            if numel(x) == 2 && x(1) == -x(2) && isequal(g.operators{1}{k}, g.operators{2}{k})
                continue
            end
            H = zeros(size(g.operators{1}{k}));
            active = false;
            for j = 1:numel(x)
                A = g.operators{j}{k};
                H = H + x(j) * A;
                active = active || (x(j) ~= 0 && any(any(qrobustness.traceless(A))));
            end
            value = norm(qrobustness.traceless(H), 'fro');
            if g.normalise
                value = value / sqrt(size(H, 1));
            end
            if value == 0 && active
                v = qrobustness.lengthspace.path_gauge_upper(g, x);
                return
            end
            v = v + value;
        else
            v = v + sqrt(square);
        end
    end
    if ~isfinite(g.dt * v) || (g.dt * v == 0 && g.dt ~= 0 && v ~= 0)
        error('Directional cost is not representable');
    end
    v = g.dt * v;
end
