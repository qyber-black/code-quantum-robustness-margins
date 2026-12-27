% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function out = trajectory_margin_brackets(H_list, dH_list, dt, FT, nominal_errors, absorption, gram_pieces, dual_grid, ...
                                          pieces, pieces_max, phase)
%TRAJECTORY_MARGIN_BRACKETS Both ends of the KLR trajectory radius M^K_tv, per nominal error.
%   out = qrobustness.kosut.trajectory_margin_brackets(H_list, dH_list, dt,
%         FT, nominal_errors, absorption, gram_pieces, dual_grid, pieces,
%         pieces_max, phase)
%
%   out{i} for nominal_errors(i) (default 0) has the fields
%     lo           - shifted_rates trajectory margin (upper bounds on the
%                    measures), a LOWER end
%     hi           - UPPER bound, for every constant shift of 'const' and
%                    'mid', on the radius Theorem 1 certifies with the
%                    exact trajectory measures
%     hi_at_shift  - that upper bound at the lower end's shift alone
%     shift, family - lower end's shift and family
%     d_hi, family_hi, gap - where hi is attained and relative slack of
%                    the supremum search
%     w_avg_traj_lo, w_dev_traj_lo - lower bounds on the trajectory
%                    measures of the ascent's sign pattern at shift;
%                    pieces its pieces
%     rates        - lower end's rates (sampled w_dev, not adaptive)
%     models, sups - per family (struct fields const, mid)
%   Families and shift models are built once and shared.
%
%   Peer of python/src/qrobustness/kosut.py:trajectory_margin_brackets.

    if nargin < 5 || isempty(nominal_errors); nominal_errors = 0; end
    if nargin < 6 || isempty(absorption);     absorption = 'angular'; end
    if nargin < 7 || isempty(gram_pieces);    gram_pieces = 8; end
    if nargin < 8 || isempty(dual_grid);      dual_grid = 64; end
    if nargin < 9 || isempty(pieces);         pieces = 16; end
    if nargin < 10 || isempty(pieces_max);    pieces_max = 256; end
    if nargin < 11 || isempty(phase);         phase = 0.125; end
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
    shift_models = cell(size(names));
    for f = 1:numel(names)
        base = qrobustness.kosut.uncertainty_rates(H_list, lists{f}, dt, ...
            [], [], [], [], false, [], false, gram_pieces, dual_grid, 0);
        shift_models{f} = qrobustness.kosut.shift_model(H_list, lists{f}, dt, ...
            base.w_dev, gram_pieces, dual_grid);
    end
    out = cell(1, numel(nominal_errors));
    for n = 1:numel(nominal_errors)
        eps0 = nominal_errors(n);
        y = qrobustness.kosut.threshold_time_bandwidth(FT, eps0, absorption);
        chosen = zeros(size(names));
        best_f = 0;
        best_m = -Inf;
        for f = 1:numel(names)
            extra = [];
            if strcmp(names{f}, 'const') && uniform
                extra = mids(1);
            end
            [chosen(f), m] = qrobustness.kosut.choose_shift(shift_models{f}, y, 'trajectory', extra);
            if m > best_m
                best_f = f;
                best_m = m;
            end
        end
        d0 = chosen(best_f);
        rates = qrobustness.kosut.uncertainty_rates(H_list, lists{best_f}, dt, ...
            [], [], [], [], false, [], false, gram_pieces, dual_grid, d0);
        rates.shift_family = names{best_f};
        lo = qrobustness.kosut.margin(rates, FT, eps0, absorption, 'trajectory');
        models = struct();
        sups = struct();
        hi = -1;
        d_hi = d0;
        fam_hi = names{best_f};
        gap = 0;
        for f = 1:numel(names)
            [model, sup] = qrobustness.kosut.trajectory_upper_model(H_list, lists{f}, dt, ...
                chosen(f), y, names{f}, pieces, pieces_max, phase);
            models.(names{f}) = model;
            sups.(names{f}) = sup;
            if sup.upper > hi
                hi = sup.upper;
                d_hi = sup.d_best;
                fam_hi = names{f};
                if sup.best > 0
                    gap = sup.upper / sup.best - 1;
                else
                    gap = Inf;
                end
            end
        end
        m0 = models.(names{best_f});
        [om0, dev0] = qrobustness.kosut.trajectory_measures(m0, m0.candidates{2}, d0);
        rates.w_avg_traj_lo = om0;
        rates.w_dev_traj_lo = dev0;
        out{n} = struct('lo', lo, 'hi', hi, ...
            'hi_at_shift', qrobustness.kosut.trajectory_point(m0, d0, y), ...
            'shift', d0, 'family', names{best_f}, 'd_hi', d_hi, 'family_hi', fam_hi, ...
            'gap', gap, 'w_avg_traj_lo', om0, 'w_dev_traj_lo', dev0, 'pieces', m0.q, ...
            'rates', rates, 'models', models, 'sups', sups);
    end
end
