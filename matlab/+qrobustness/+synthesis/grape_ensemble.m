% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function kept = grape_ensemble(H0, H_ctrls, Uf, tf, tau, varargin)
%GRAPE_ENSEMBLE Synthesise an ensemble, keeping controllers with eps_0 <= max_error.
%   H0, H_ctrls, Uf, tf, tau - as qrobustness.synthesis.grape
%
%   Name-value options:
%     'n_attempts' - number of runs; run i uses seed seed0 + i (default 100)
%     'max_error'  - largest nominal error kept (default 1e-4)
%     'seed0'      - first seed (default 0)
%     'maxiter'    - as grape (default 500)
%     'verbose'    - print one line per attempt (default false)
%
%   kept - cell array of grape results, in seed order
%
%   Peer of python/src/qrobustness/synthesis.py:grape_ensemble.

    p = inputParser;
    addParameter(p, 'n_attempts', 100);
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'seed0', 0);
    addParameter(p, 'maxiter', 500);
    addParameter(p, 'verbose', false);
    parse(p, varargin{:});
    opt = p.Results;

    kept = {};
    for i = 0:(opt.n_attempts - 1)
        r = qrobustness.synthesis.grape(H0, H_ctrls, Uf, tf, tau, opt.seed0 + i, ...
                                        'maxiter', opt.maxiter);
        if r.error <= opt.max_error
            kept{end + 1} = r; %#ok<AGROW>
        end
        if opt.verbose
            status = 'dropped';
            if r.error <= opt.max_error; status = 'kept'; end
            fprintf('attempt %d/%d: eps0=%.3e %s\n', i + 1, opt.n_attempts, r.error, status);
        end
    end
end
