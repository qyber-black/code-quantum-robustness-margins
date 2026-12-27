% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function v = worst_case_diamond_gauge(Ghat_lists, dt, varargin)
%WORST_CASE_DIAMOND_GAUGE Diamond gauge (1/2) sum_k dt_k ||sum_j x_j K_j^(k)||_dia or its box form.
%   Ghat_lists - cell{p}{tau} of structure generators for unit displacement
%   dt         - interval length, scalar or one per interval
%   v          - bound on (1/2) ||Phi_delta - Phi_0||_dia when every
%                propagator is CPTP. Then e(Phi_delta) <= e(Phi_0) + v
%
%   Name-value options (give exactly one of 'x' and 'm'):
%     'x'     - static displacement (p entries)
%     'm'     - box half-widths; each interval term maximised over the
%               2^p sign vertices, bounding every measurable trajectory
%               with |delta_j(t)| <= m_j
%     'dnorm' - superoperator -> diamond-norm upper bound (default the
%               closed form for -1i*[B, .], otherwise the solver-free bound)
%
%   Peer of python/src/qrobustness/worstcase.py:worst_case_diamond_gauge.

    ip = inputParser;
    addParameter(ip, 'x', []);
    addParameter(ip, 'm', []);
    addParameter(ip, 'dnorm', []);
    parse(ip, varargin{:});
    x = ip.Results.x;
    m = ip.Results.m;
    dnorm = ip.Results.dnorm;
    if isempty(x) == isempty(m)
        error('qrobustness:worstcase:Gauge', 'Give exactly one of x and m.');
    end
    if isempty(dnorm)
        dnorm = @default_dnorm;
    end
    p = numel(Ghat_lists);
    if p == 0 || numel(Ghat_lists{1}) == 0 || any(cellfun(@numel, Ghat_lists) ~= numel(Ghat_lists{1}))
        error('qrobustness:worstcase:Structures', 'Require structures on every interval.');
    end
    tau = numel(Ghat_lists{1});
    if ~(isscalar(dt) || numel(dt) == tau) || ~isreal(dt) || any(~isfinite(dt(:)) | dt(:) < 0)
        error('qrobustness:worstcase:Durations', 'Durations must be finite and nonnegative.');
    end
    dts = dt(:).' .* ones(1, tau);
    weights = vertex_weights(x, m, p);
    total = 0;
    for k = 1:tau
        best = 0;
        for w = 1:size(weights, 1)
            K = zeros(size(Ghat_lists{1}{k}));
            for j = 1:p
                K = K + weights(w, j) * Ghat_lists{j}{k};
            end
            value = dnorm(K);
            if ~(isscalar(value) && isreal(value) && isfinite(value) && value >= 0)
                error('qrobustness:worstcase:Dnorm', 'dnorm must return a finite nonnegative upper bound.');
            end
            best = max(best, value);
        end
        total = total + dts(k) * best;
    end
    v = 0.5 * total;
end

function weights = vertex_weights(x, m, p)
    if ~isempty(x)
        weights = x(:).';
    else
        m = m(:).';
        if any(m < 0)
            error('qrobustness:worstcase:Widths', 'Box half-widths must be nonnegative.');
        end
        weights = zeros(2^p, numel(m));
        for v = 0:2^p - 1
            sig = -ones(1, numel(m));
            sig(logical(bitget(v, 1:numel(m)))) = 1;
            weights(v + 1, :) = sig .* m;
        end
    end
    if size(weights, 2) ~= p || any(~isfinite(weights(:))) || ~isreal(weights)
        error('qrobustness:worstcase:Weights', 'Give one finite entry per structure.');
    end
end

function v = default_dnorm(S)
    % Closed form for -1i*[B, .]; otherwise solver-free bound.
    if ~any(S(:))
        v = 0;
        return
    end
    if ~isempty(qrobustness.lindblad.hamiltonian_part(S))
        try
            v = getfield(qrobustness.lindblad.hamiltonian_dnorm(S), 'value_certified'); %#ok<GFLD>
            return
        catch
            % Solver-free bound when the closed form fails to verify.
        end
    end
    v = getfield(qrobustness.lindblad.diamond_norm(S), 'value_certified'); %#ok<GFLD>
end
