function run_berberich_comparison(varargin)
%RUN_BERBERICH_COMPARISON Margins M^B from the Berberich et al. bound
%   (arXiv:2509.08481, Thm 2.1).
%
%   Every main-ensemble controller and structure H0, H1, H2: margins from
%   the algorithm-level bound in both uncertainty classes at the scalar
%   shift that maximises each margin
%   (qrobustness.berberich.best_shift_margin: centring for the trajectory
%   class, searched constant shift for the constant class).
%   'attack' N attacks MB_ind with the multi-start adversary
%   (qrobustness.timevarying.adversarial_fidelity, L-BFGS-B peer, NumPy
%   seeded starts, mixed starts) on the control grid and x4, x16
%   refinements for the first N controllers, as a spot check. An error is
%   raised on a violation (F < F_T - 1e-10); Python exits 1.
%
%   Writes berberich_comparison_<FT>.csv, columns and order as Python.
%   Fmin_attack is NaN where no attack ran.
%
%   Name-value options (Python flags; numbers may be text, as Makefile
%   MFLAGS pass them):
%     'root', 'out'    - repository root, output directory (default
%                        results/time-bandwidth-bound-<engine>)
%     'FT'             - threshold (default 0.999)
%     'controller_dir' - default data/controllers/problem9_tf15_K32_quasi-newton
%     'max_error'      - nominal error filter (default 1e-4)
%     'attack'         - attack MB_ind for the first N controllers (default 0)
%     'n_starts'       - starts per attack (default 12)
%     'maxiter'        - L-BFGS-B iterations per start (default 400)
%     'seed'           - base seed (default 20260801)
%
%   Peer of scripts/run_berberich_comparison.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controller_dir', '');
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'attack', 0);
    addParameter(p, 'n_starts', 12);
    addParameter(p, 'maxiter', 400);
    addParameter(p, 'seed', 20260801);
    parse(p, varargin{:});
    opt = p.Results;
    for f = {'FT', 'max_error', 'attack', 'n_starts', 'maxiter', 'seed'}
        if ischar(opt.(f{1}))
            opt.(f{1}) = str2double(opt.(f{1}));
        end
    end
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', ['time-bandwidth-bound-' engine_name()]);
    end
    if isempty(opt.controller_dir)
        opt.controller_dir = fullfile(opt.root, 'data', 'controllers', ...
            'problem9_tf15_K32_quasi-newton');
    end
    ft = opt.FT;
    tags = {'H0', 'H1', 'H2'};
    % Python seed strides: 300 per controller covers 3 structures x 100;
    % 100 per structure covers the refinement index.
    stride_ctrl = 300;
    stride_structure = 100;
    refinements = [1, 4, 16];
    violation_tol = 1e-10;

    problem = qrobustness.load_problem(fullfile(opt.controller_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers( ...
        fullfile(opt.controller_dir, 'controllers.csv'), opt.max_error);

    headers = {'controller', 'structure', 'fid', 'err', 'MB_ind', 'MB_sys', ...
        'gamma_ind', 'gamma_sys', 'magnus_ok', 'Fmin_attack', 'shift_sys', 'family_sys'};
    rows = cell(0, numel(headers));
    n_viol = 0;
    for i = 1:numel(controllers)
        c = controllers{i};
        dt = c.tf / c.tau;
        for t = 1:numel(tags)
            tag = tags{t};
            H_list = qrobustness.perturbed_hamiltonians(problem.H0, problem.H1, ...
                problem.H2, c.u1, c.u2, tag, 0);
            dH = qrobustness.dH_structure(problem.H0, problem.H1, problem.H2, ...
                c.u1, c.u2, tag);
            mb_i = qrobustness.berberich.best_shift_margin(H_list, dH, dt, ft, ...
                c.error, 'independent');
            mb_s = qrobustness.berberich.best_shift_margin(H_list, dH, dt, ft, ...
                c.error, 'systematic');
            fmin = NaN;
            if i <= opt.attack && mb_i.m > 0
                fmin = Inf;
                for g = 1:numel(refinements)
                    q = refinements(g);
                    [Hg, Hhatg] = qrobustness.lengthspace.refine(H_list, dH, q);
                    seed = opt.seed + stride_ctrl * (i - 1) + stride_structure * (t - 1) ...
                        + (g - 1);
                    Fq = qrobustness.timevarying.adversarial_fidelity(Hg, Hhatg, dt / q, ...
                        problem.Uf, mb_i.m, 'n_starts', opt.n_starts, ...
                        'maxiter', opt.maxiter, 'seed', seed, 'starts', 'mixed');
                    fmin = min(fmin, Fq);
                end
                if fmin < ft - violation_tol
                    n_viol = n_viol + 1;
                end
            end
            rows(end + 1, :) = {i, tag, c.fid, c.error, mb_i.m, mb_s.m, ...
                mb_i.gamma, mb_s.gamma, double(mb_i.magnus_ok && mb_s.magnus_ok), ...
                fmin, mb_s.shift, mb_s.shift_family}; %#ok<AGROW>
        end
        fprintf('ctrl %2d/%d done\n', i, numel(controllers));
    end
    path = fullfile(opt.out, sprintf('berberich_comparison_%g.csv', ft));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s; attack violations: %d\n', path, n_viol);
    if n_viol > 0
        error('run_berberich_comparison:Violation', '%d attack violations', n_viol);
    end
end

function name = engine_name()
%ENGINE_NAME 'octave' under Octave, 'matlab' under MATLAB.
    if qrobustness.compat.is_octave()
        name = 'octave';
    else
        name = 'matlab';
    end
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
