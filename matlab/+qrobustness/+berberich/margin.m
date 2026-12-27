% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = margin(H_list, dH_list, dt, FT, varargin)
%MARGIN Margin implied by the Berberich et al. bound for one controller.
%   H_list  - cell array of interval Hamiltonians H^(k)
%   dH_list - cell array of perturbation structures dH^(k)/dmu
%   dt      - interval length
%   FT      - fidelity threshold F_T
%   r       - struct with fields m, uncertainty, s_T, a, b, w_max, w_mean,
%             gamma, magnus_ok, vacuous, shift, shift_family
%
%   Name-value options:
%     'nominal_error' - nominal error 1 - F(mu0), absorbed as theta_0 (default 0)
%     'uncertainty'   - 'independent' (default) or 'systematic'
%     'rates'         - precomputed qrobustness.kosut.uncertainty_rates
%                       (systematic only; default []); centred when
%                       'centred' is true
%     'centred'       - bound Hhat^(k) - c_k I (default false). F_B is
%                       invariant under the shift's global phase, so w_k
%                       is the half-spread of Hhat^(k)
%     'shift'         - [] (default) or d: subtract d*I from every
%                       structure (after centring)
%
%   Peer of python/src/qrobustness/berberich.py:margin.

    p = inputParser;
    addParameter(p, 'nominal_error', 0);
    addParameter(p, 'uncertainty', 'independent');
    addParameter(p, 'rates', []);
    addParameter(p, 'centred', false);
    addParameter(p, 'shift', []);
    parse(p, varargin{:});
    centred = logical(p.Results.centred);
    shift = p.Results.shift;
    unc = lower(char(p.Results.uncertainty));
    eps0 = p.Results.nominal_error;
    rates = p.Results.rates;

    if ~any(strcmp(unc, {'independent', 'systematic'}))
        error('qrobustness:berberich:uncertainty', ...
            'Unknown uncertainty=%s.', unc);
    end
    if ~(FT > 0 && FT < 1)
        error('qrobustness:berberich:FT', 'FT must satisfy 0 < FT < 1');
    end
    if ~(eps0 >= 0 && eps0 <= 1)
        error('qrobustness:berberich:nominal_error', ...
            'nominal_error must satisfy 0 <= nominal_error <= 1');
    end

    if ~isempty(rates)
        r_centred = isfield(rates, 'centred') && logical(rates.centred);
        r_shift = NaN;
        if isfield(rates, 'shift')
            r_shift = rates.shift;
        end
        same_shift = (isempty(shift) && isnan(r_shift)) || (~isempty(shift) && r_shift == shift);
        if r_centred ~= centred || ~same_shift
            error('qrobustness:berberich:centred', ...
                'rates and the requested shift disagree');
        end
    end
    if centred
        dH_list = qrobustness.kosut.centre_structures(dH_list);
    end
    if ~isempty(shift)
        for k = 1:numel(dH_list)
            dH_list{k} = dH_list{k} - shift * eye(size(dH_list{k}, 1));
        end
    end
    tau = numel(H_list);
    w = zeros(1, tau);
    for k = 1:tau
        w(k) = norm(dH_list{k}, 2);
    end
    w_max = max(w);
    w_mean = mean(w);

    theta_0 = acos(min(1.0, 1.0 - eps0));
    budget = acos(FT) - theta_0;
    if budget <= 0 || w_max <= 0
        % As Python: a vacuous result records no shift.
        r = struct('m', 0, 'uncertainty', unc, 's_T', 0, 'a', NaN, ...
                   'b', NaN, 'w_max', w_max, 'w_mean', w_mean, ...
                   'gamma', NaN, 'magnus_ok', true, 'vacuous', true, ...
                   'shift', NaN, 'shift_family', '');
        return
    end
    s_T = sin(budget);

    % X(m) = tau*((tau-1)/2 * delta(m)^2 + Gbar(m)), delta(m) = dt*m*w_max.
    a_depth = tau * (tau - 1) / 2 * (dt * w_max)^2;
    if strcmp(unc, 'independent')
        a = a_depth;
        b = tau * dt * w_mean;
    else
        if isempty(rates)
            w_avg = norm(qrobustness.kosut.time_averaged_structure(H_list, dH_list, dt), 2);
        else
            w_avg = rates.w_avg;
        end
        T = tau * dt;
        a = a_depth + dt^2 * sum(w.^2) / 2;
        b = T * w_avg;
    end
    m = 2 * s_T / (b + sqrt(b * b + 4 * a * s_T));
    delta = dt * m * w_max;
    if delta > 0
        gamma = (b * m + (a - a_depth) * m * m) / (tau * delta);
    else
        gamma = NaN;
    end

    magnus_ok = delta < pi;
    % Both forms read each interval error through the principal logarithm.
    if ~magnus_ok
        error('qrobustness:berberich:Magnus', ...
            'Magnus (principal-logarithm) condition failed for %s uncertainty', unc);
    end
    r = struct('m', m, 'uncertainty', unc, 's_T', s_T, 'a', a, 'b', b, ...
               'w_max', w_max, 'w_mean', w_mean, 'gamma', gamma, ...
               'magnus_ok', magnus_ok, 'vacuous', false, ...
               'shift', shift_value(shift), 'shift_family', family(centred, shift));
end

function v = shift_value(shift)
%SHIFT_VALUE Shift as a number (NaN when none).
    v = NaN;
    if ~isempty(shift)
        v = shift;
    end
end

function f = family(centred, shift)
%FAMILY 'mid', 'const' or '' (see kosut.shifted_rates).
    f = '';
    if centred
        f = 'mid';
    elseif ~isempty(shift)
        f = 'const';
    end
end
