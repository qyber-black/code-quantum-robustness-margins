% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function out = shifted_rates(H_list, dH_list, dt, FT, nominal_error, absorption, gram_pieces, dual_grid, classes)
%SHIFTED_RATES Rates at the scalar shift that maximises M^K, per uncertainty class.
%   out = qrobustness.kosut.shifted_rates(H_list, dH_list, dt, FT,
%         nominal_error, absorption, gram_pieces, dual_grid, classes)
%
%   Any scalar shift is a global phase, so every choice is valid; the
%   largest margin is the fair one. Families: Hhat^(k) - d I ('const';
%   raw structure d = 0 and, when spectral centres agree on every
%   interval, mid-spectrum centring) and otherwise
%   Hhat^(k) - c_k I - d I ('mid'). Margin maximised over d on the
%   shift model (w_dev invariant). Rates recomputed at the chosen d;
%   recomputed w_dev matches the unshifted one to 1e-9. out.constant
%   and out.trajectory hold rates with shift and shift_family.
%   classes (default {'constant', 'trajectory'}) selects which.
%
%   Peer of python/src/qrobustness/kosut.py:shifted_rates.

    if nargin < 5 || isempty(nominal_error); nominal_error = 0; end
    if nargin < 6 || isempty(absorption);    absorption = 'angular'; end
    if nargin < 7 || isempty(gram_pieces);   gram_pieces = 8; end
    if nargin < 8 || isempty(dual_grid);     dual_grid = 64; end
    if nargin < 9 || isempty(classes);       classes = {'constant', 'trajectory'}; end
    y = qrobustness.kosut.threshold_time_bandwidth(FT, nominal_error, absorption);
    tau = numel(dH_list);
    mids = zeros(1, tau);
    for k = 1:tau
        mids(k) = qrobustness.kosut.spectral_centre(dH_list{k});
    end
    uniform = all(mids == mids(1));
    names = {'const'};
    lists = {dH_list};
    if ~uniform
        names{end + 1} = 'mid';
        lists{end + 1} = qrobustness.kosut.centre_structures(dH_list);
    end
    base = cell(size(names));
    models = cell(size(names));
    for f = 1:numel(names)
        base{f} = qrobustness.kosut.uncertainty_rates(H_list, lists{f}, dt, ...
            [], [], [], [], [], [], false, gram_pieces, dual_grid, 0);
        models{f} = qrobustness.kosut.shift_model(H_list, lists{f}, dt, ...
            base{f}.w_dev, gram_pieces, dual_grid);
    end
    out = struct();
    for c = 1:numel(classes)
        if ~any(strcmp(classes{c}, {'constant', 'trajectory'}))
            error('qrobustness:kosut:selectRates', ...
                'uncertainty must be ''constant'' or ''trajectory''');
        end
    end
    for c = 1:numel(classes)
        best_f = 0;
        best_d = 0;
        best_m = -Inf;
        for f = 1:numel(names)
            extra = [];
            if strcmp(names{f}, 'const') && uniform
                extra = mids(1);
            end
            [d, m] = qrobustness.kosut.choose_shift(models{f}, y, classes{c}, extra);
            if m > best_m
                best_f = f;
                best_d = d;
                best_m = m;
            end
        end
        rates = qrobustness.kosut.uncertainty_rates(H_list, lists{best_f}, dt, ...
            [], [], [], [], [], [], false, gram_pieces, dual_grid, best_d);
        ref = base{best_f};
        tol = 1e-9 * max([ref.w_dev, ref.w_unc, rates.w_unc]);
        if abs(rates.w_dev - ref.w_dev) > tol
            error('qrobustness:kosut:ShiftDev', ...
                'w_dev changed under a constant shift: %.17g -> %.17g', ref.w_dev, rates.w_dev);
        end
        rates.shift_family = names{best_f};
        out.(classes{c}) = rates;
    end
end
