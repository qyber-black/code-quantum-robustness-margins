% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function out = input_gauge(G_list, Ghat_lists, dt, varargin)
%INPUT_GAUGE Input-specific gauge of a static displacement or a trajectory box.
%   G_list     - cell{tau} of nominal generators (N^2 x N^2)
%   Ghat_lists - cell{p}{tau} of structure generators for unit displacement
%   dt         - interval length, scalar or one per interval
%   out        - value: upper bound on amplification *
%                (1/2) int ||(G_delta - G_0)(rho_0(t))||_1 dt;
%                correction: integrand bound between quadrature nodes
%
%   Name-value options (give exactly one of 'x' and 'm'):
%     'x'             - static displacement (p entries)
%     'm'             - box half-widths; integrand is the max over the
%                       2^p sign vertices, bounding every measurable
%                       trajectory with |delta_j(t)| <= m_j
%     'rho0'          - input density for a state target (default []:
%                       normalised Choi state, process fidelity)
%     'q'             - pieces per interval (default 8)
%     'amplification' - bound on perturbed backward factors (default 1;
%                       time_local_factor for signed rates)
%     'nominal_amplification' - bound on nominal forward propagation
%                       (1 for CPTP). Default []: local exponential bound
%     'dnorm'         - diamond-norm upper bound (default: closed form
%                       for -1i*[B, .], otherwise Choi-matrix trace norm)
%
%   Integrand at piece midpoints; between them bounded by
%   ||K||_diamond ||G_0^(k)||_diamond M |t - t_m|, M a bound on the
%   nominal input norm. Each piece also uses a diamond-gauge fallback.
%   Floating point.
%
%   Peer of python/src/qrobustness/lindblad.py:input_gauge.

    ip = inputParser;
    addParameter(ip, 'x', []);
    addParameter(ip, 'm', []);
    addParameter(ip, 'rho0', []);
    addParameter(ip, 'q', 8);
    addParameter(ip, 'amplification', 1);
    addParameter(ip, 'dnorm', []);
    addParameter(ip, 'nominal_amplification', []);
    parse(ip, varargin{:});
    x = ip.Results.x;
    m = ip.Results.m;
    q = ip.Results.q;
    amp = ip.Results.amplification;
    dnorm = ip.Results.dnorm;
    nominal_amp = ip.Results.nominal_amplification;
    if isempty(x) == isempty(m)
        error('qrobustness:lindblad:InputGauge', 'Give exactly one of x and m.');
    end
    if ~(isscalar(q) && q >= 1 && q == floor(q))
        error('qrobustness:lindblad:InputGauge', 'q must be a positive integer.');
    end
    if ~(isfinite(amp) && amp >= 1)
        error('qrobustness:lindblad:InputGauge', 'amplification must be finite and at least 1.');
    end
    if ~isempty(nominal_amp) && ~(isscalar(nominal_amp) && isfinite(nominal_amp) && nominal_amp >= 1)
        error('qrobustness:lindblad:InputGauge', 'Nominal amplification must be finite and at least 1.');
    end
    if isempty(dnorm)
        dnorm = @quick_dnorm;
    end
    tau = numel(G_list);
    p = numel(Ghat_lists);
    if tau == 0 || p == 0 || any(cellfun(@numel, Ghat_lists) ~= tau)
        error('qrobustness:lindblad:InputGauge', 'Require structures on every nominal interval.');
    end
    dts = dt(:)' .* ones(1, tau);
    if any(~isfinite(dts) | dts < 0)
        error('qrobustness:lindblad:InputGauge', 'Durations must be finite and nonnegative.');
    end
    if ~isempty(x)
        weights = x(:).';
        bound_weights = abs(weights);
    else
        m = m(:).';
        if any(m < 0)
            error('qrobustness:lindblad:InputGauge', 'Box half-widths must be nonnegative.');
        end
        weights = ones(2^p, p);
        for v = 0:2^p - 1
            for j = 1:p
                if ~bitand(v, 2^(j - 1))
                    weights(v + 1, j) = -1;
                end
            end
        end
        weights = weights .* m;
        bound_weights = m;
    end
    if size(weights, 2) ~= p || any(~isfinite(weights(:)))
        error('qrobustness:lindblad:InputGauge', 'One finite weight per structure.');
    end
    N2 = size(G_list{1}, 1);
    N = round(sqrt(N2));
    rho0 = ip.Results.rho0;
    if ~isempty(rho0) && ~isequal(size(rho0), [N, N])
        error('qrobustness:lindblad:InputGauge', 'rho0 must be N x N.');
    end
    S = eye(N2);
    total = 0;
    correction = 0;
    for k = 1:tau
        Gk = G_list{k};
        h = dts(k) / q;
        if h == 0
            continue
        end
        step_half = expm(0.5 * h * Gk);
        step = expm(h * Gk);
        k_bound = 0;
        for j = 1:p
            k_bound = k_bound + bound_weights(j) * checked_dnorm(dnorm, Ghat_lists{j}{k});
        end
        g_bound = checked_dnorm(dnorm, Gk);
        for i = 1:q
            S_mid = step_half * S;
            best = 0;
            for v = 1:size(weights, 1)
                K = zeros(N2);
                for j = 1:p
                    K = K + weights(v, j) * Ghat_lists{j}{k};
                end
                if isempty(rho0)
                    Y = qrobustness.lindblad.choi_matrix(K * S_mid) / N;
                else
                    Y = reshape(K * S_mid * rho0(:), N, N);
                end
                best = max(best, sum(abs(eig((Y + Y') / 2))));
            end
            if k_bound == 0
                S = step * S;
                continue
            end
            if isempty(nominal_amp)
                if isempty(rho0)
                    rho_mid = qrobustness.lindblad.choi_matrix(S_mid) / N;
                    velocity = qrobustness.lindblad.choi_matrix(Gk * S_mid) / N;
                else
                    evolved = S_mid * rho0(:);
                    rho_mid = reshape(evolved, N, N);
                    velocity = reshape(Gk * evolved, N, N);
                end
                % Propagate midpoint velocity with the same generator.
                speed = sum(abs(eig((velocity + velocity') / 2)));
                if speed > 0
                    speed = speed * qrobustness.lindblad.time_local_factor(g_bound * (h / 4));
                end
                local_amp = sum(abs(eig((rho_mid + rho_mid') / 2))) + (h / 2) * speed;
            else
                local_amp = nominal_amp;
                speed = g_bound * local_amp;
            end
            diamond = h * k_bound * local_amp;
            slack = (h * k_bound) * (speed * (h / 4));
            sampled = h * best + slack;
            if ~isfinite(diamond)
                error('qrobustness:lindblad:InputGauge', 'Input gauge is not representable.');
            end
            if sampled <= diamond
                total = total + sampled;
                correction = correction + slack;
            else
                total = total + diamond;
            end
            S = step * S;
        end
    end
    value = 0.5 * amp * total;
    err = 0.5 * amp * correction;
    if ~isfinite(value) || ~isfinite(err)
        error('qrobustness:lindblad:InputGauge', 'Input gauge is not representable.');
    end
    out = struct('value', value, 'correction', err);
end

function v = checked_dnorm(dnorm, S)
    v = dnorm(S);
    if ~(isscalar(v) && isreal(v) && isfinite(v) && v >= 0)
        error('qrobustness:lindblad:InputGauge', 'dnorm must return a finite nonnegative upper bound.');
    end
end

function v = quick_dnorm(S)
    % Closed form for -1i*[B, .]; otherwise Choi-matrix trace norm.
    if ~any(S(:))
        v = 0;
        return
    end
    if ~isempty(qrobustness.lindblad.hamiltonian_part(S))
        try
            v = getfield(qrobustness.lindblad.hamiltonian_dnorm(S), 'value_certified'); %#ok<GFLD>
            return
        catch
            % Choi bound when the closed form fails to verify.
        end
    end
    v = sum(svd(qrobustness.lindblad.choi_matrix(S)));
end
