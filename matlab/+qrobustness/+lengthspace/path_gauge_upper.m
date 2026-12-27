% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function v = path_gauge_upper(g, x)
%PATH_GAUGE_UPPER Outward static cost for a joint or angular gauge.
%   Compare with an independently enclosed budget lower bound. Assumes
%   binary64, nearest rounding and gradual underflow. Peer of cost_upper.

    x = x(:);
    if ~isfield(g, 'operators') || numel(x) ~= numel(g.operators) || ...
            ~isa(x, 'double') || ~isreal(x) || any(~isfinite(x)) || ...
            ~isa(g.dt, 'double') || ~isscalar(g.dt) || ~isreal(g.dt) || ...
            ~isfinite(g.dt) || g.dt < 0
        error('Expected original operators, finite offsets and nonnegative duration');
    end
    v = 0;
    if g.dt == 0 || ~any(x)
        return
    end
    n = size(g.operators{1}{1}, 1);
    for k = 1:numel(g.grams)
        squares = 0;
        for component = 1:2
            lo = zeros(n);
            hi = zeros(n);
            for j = 1:numel(x)
                A = g.operators{j}{k};
                if ~isa(A, 'double') || ~isequal(A, A') || any(~isfinite(A(:)))
                    error('Expected finite Hermitian binary64 operators');
                end
                if component == 1
                    term = x(j) .* real(A);
                else
                    term = x(j) .* imag(A);
                end
                lo = -up(-lo + up(-term));
                hi = up(hi + up(term));
            end
            % Every scalar shift bounds the centred Frobenius norm.
            shift = eye(n) * (trace(hi) / n);
            a = up(max(hi - shift, shift - lo));
            for i = 1:numel(a)
                squares = up(squares + up(a(i) * a(i)));
            end
        end
        if g.normalise
            squares = up(squares / n);
        end
        v = up(v + up(sqrt(squares)));
    end
    v = up(g.dt * v);
end

function y = up(x)
    y = x + eps(x);
    if any(~isfinite(y(:)))
        error('Cost upper bound is not representable');
    end
end
