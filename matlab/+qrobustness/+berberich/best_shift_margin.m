% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function r = best_shift_margin(H_list, dH_list, dt, FT, nominal_error, uncertainty)
%BEST_SHIFT_MARGIN M^B at the scalar shift of the structures that maximises it.
%   r = qrobustness.berberich.best_shift_margin(H_list, dH_list, dt, FT,
%       nominal_error, uncertainty)
%
%   Each interval is a gate, so a shift c_k I is a global phase and
%   every choice is valid. 'independent' (default): a and b grow with
%   max_k w_k and mean_k w_k; per-interval centring minimises every w_k
%   and is optimal. 'systematic': b = T ||<Htil> - cbar I||_2 need not
%   be minimised by centring, so constant d of Hhat^(k) - d I is searched
%   with maximise_scalar; if spectral centres differ, the search uses
%   the centred structures. d = 0 and the centring are candidates, so
%   the result is never worse than either.
%
%   Peer of python/src/qrobustness/berberich.py:best_shift_margin.

    if nargin < 5 || isempty(nominal_error); nominal_error = 0; end
    if nargin < 6 || isempty(uncertainty);   uncertainty = 'independent'; end
    unc = lower(char(uncertainty));
    if strcmp(unc, 'independent')
        r = qrobustness.berberich.margin(H_list, dH_list, dt, FT, ...
            'nominal_error', nominal_error, 'uncertainty', unc, 'centred', true);
        return
    end
    if ~strcmp(unc, 'systematic')
        error('qrobustness:berberich:uncertainty', 'Unknown uncertainty=%s.', unc);
    end
    if ~(nominal_error >= 0 && nominal_error <= 1)
        error('qrobustness:berberich:nominal_error', ...
            'nominal_error must satisfy 0 <= nominal_error <= 1');
    end
    budget = acos(FT) - acos(min(1.0, 1.0 - nominal_error));
    tau = numel(H_list);
    mids = zeros(1, tau);
    for k = 1:tau
        mids(k) = qrobustness.kosut.spectral_centre(dH_list{k});
    end
    uniform = all(mids == mids(1));
    names = {'const'};
    flags = false;
    if ~uniform
        names{end + 1} = 'mid';
        flags(end + 1) = true;
    end
    best_m = -Inf;
    for f = 1:numel(names)
        S = dH_list;
        if flags(f)
            S = qrobustness.kosut.centre_structures(dH_list);
        end
        model = qrobustness.kosut.shift_model(H_list, S, dt, NaN, [], [], false);
        value = @(d) qrobustness.berberich.systematic_margin_value(model, d, budget, tau, dt);
        extra = 0;
        if strcmp(names{f}, 'const') && uniform
            extra = [0, mids(1)];
        end
        [d, m] = qrobustness.kosut.maximise_scalar(value, ...
            min(min(model.lo), model.avg_lo), max(max(model.hi), model.avg_hi), extra);
        if m > best_m
            best_m = m;
            best_f = f;
            best_d = d;
        end
    end
    r = qrobustness.berberich.margin(H_list, dH_list, dt, FT, ...
        'nominal_error', nominal_error, 'uncertainty', 'systematic', ...
        'centred', flags(best_f), 'shift', best_d);
    r.shift_family = names{best_f};
end
