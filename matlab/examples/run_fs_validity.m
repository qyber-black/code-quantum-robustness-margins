% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_fs_validity(varargin)
%RUN_FS_VALIDITY Compute the Fubini-Study trajectory margin r_FS and attack it.
%   Writes fs_validity_<FT>.csv: every ensemble controller and structure
%   H0, H1, H2; r_FS = (arccos F_T - theta_0)/s_j; least multi-start
%   adversary fidelity at budgets r_FS and 1.05 r_FS on the control grid
%   and x4, x16 refinements. Columns, rows and order as Python.
%   Errors after writing if an r_FS attack violates F_T by more than 1e-10
%   (Python exits 1).
%
%   Name-value options:
%     'root'           - repository root (default: detected)
%     'out'            - output directory (default results/time-bandwidth-bound-<engine>)
%     'FT'             - threshold F_T (default 0.999)
%     'controller_dir' - ensemble directory (default shipped three-qubit)
%     'max_error'      - nominal error filter (default 1e-4)
%     'n_starts'       - adversary starts (default 6)
%     'maxiter'        - L-BFGS-B iterations per start (default 5000)
%     'ftol', 'gtol'   - L-BFGS-B stopping (default 1e-15, 1e-12; run to the
%                        vertex, scripts/_drivers.py ADV_*)
%     'seed'           - base seed (default 20260801)
%     'starts'         - 'legacy' (default) or 'mixed'
%     'first'          - first N controllers (default 0 = all)
%     'structures'     - subset of {'H0', 'H1', 'H2'} (default all); seeds
%                        keep full-run values
%     'part'           - [k n]: controllers k, k + n, ... (default [] = all)
%     'merge_from'     - part directories: merge tables in controller order
%                        into 'out' (no attacks)
%   Python --jobs splits attacks; the Makefile runs Octave in parts and
%   merges them (merge_part_tables).
%
%   Attack seed: seed + 300 i + 100 s + 10 g + b (controller i, structure
%   s, refinement g, budget b, from 0), as Python.
%   qrobustness.timevarying.adversarial_fidelity draws NumPy's stream:
%   both engines start from the same trajectories.
%
%   Peer of scripts/run_fs_validity.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controller_dir', '');
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'n_starts', 6);
    addParameter(p, 'maxiter', 5000);
    addParameter(p, 'ftol', 1e-15);
    addParameter(p, 'gtol', 1e-12);
    addParameter(p, 'seed', 20260801);
    addParameter(p, 'starts', 'legacy');
    addParameter(p, 'first', 0);
    addParameter(p, 'structures', {'H0', 'H1', 'H2'});
    addParameter(p, 'part', []);
    addParameter(p, 'merge_from', {});
    parse(p, varargin{:});
    opt = p.Results;
    for name = {'FT', 'max_error', 'n_starts', 'maxiter', 'ftol', 'gtol', 'seed', 'first'}
        if ischar(opt.(name{1})); opt.(name{1}) = str2double(opt.(name{1})); end
    end
    ft = opt.FT;
    refinements = [1, 4, 16];
    factors = [1.0, 1.05];
    violation_tol = 1e-10;
    tags = {'H0', 'H1', 'H2'};

    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        engine = 'matlab';
        if qrobustness.compat.is_octave(); engine = 'octave'; end
        opt.out = fullfile(opt.root, 'results', ['time-bandwidth-bound-' engine]);
    end
    if ischar(opt.part); opt.part = str2num(opt.part); end %#ok<ST2NM>
    name = sprintf('fs_validity_%g.csv', ft);
    if ~isempty(opt.merge_from)
        lines = merge_part_tables(fullfile(opt.out, name), ...
            cellfun(@(d) fullfile(d, name), opt.merge_from, 'UniformOutput', false));
        n_violations = sum(cellfun(@(s) s(end) == '1', lines));
        fprintf('Merged %d parts into %s\n', numel(opt.merge_from), fullfile(opt.out, name));
        if n_violations > 0
            error('qrobustness:examples:violation', '%d attacks at r_FS violated F_T', n_violations);
        end
        return
    end
    if isempty(opt.controller_dir)
        opt.controller_dir = fullfile(opt.root, 'data', 'controllers', ...
            'problem9_tf15_K32_quasi-newton');
    end
    problem = qrobustness.load_problem(fullfile(opt.controller_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers(fullfile(opt.controller_dir, 'controllers.csv'), ...
        opt.max_error);
    if opt.first > 0
        controllers = controllers(1:min(opt.first, numel(controllers)));
    end

    headers = {'controller', 'structure', 'fid', 'err', 'r_fs', 'speed'};
    for q = refinements
        headers = [headers, {sprintf('Fmin_m1_x%d', q), sprintf('Fmin_m105_x%d', q)}]; %#ok<AGROW>
    end
    headers{end + 1} = 'violated';
    rows = cell(0, numel(headers));
    n_violations = 0;
    idx = 0:(numel(controllers) - 1);
    if ~isempty(opt.part)
        idx = idx(opt.part(1):opt.part(2):end);
    end
    for i = idx
        c = controllers{i + 1};
        dt = c.tf / c.tau;
        H_list = qrobustness.perturbed_hamiltonians(problem.H0, problem.H1, problem.H2, ...
            c.u1, c.u2, 'H0', 0.0);
        F0 = qrobustness.gate_fidelity(qrobustness.propagator(H_list, dt), problem.Uf);
        for s = find(ismember(tags, cellstr(opt.structures))) - 1
            dH = qrobustness.dH_structure(problem.H0, problem.H1, problem.H2, c.u1, c.u2, tags{s + 1});
            res = qrobustness.timevarying.fs_margin(dH, dt, F0, ft);
            row = {i + 1, tags{s + 1}, F0, c.error, res.r_fs, res.speed};
            violated = false;
            for g = 0:(numel(refinements) - 1)
                q = refinements(g + 1);
                [Hg, Hhatg] = qrobustness.lengthspace.refine(H_list, dH, q);
                for b = 0:(numel(factors) - 1)
                    Fmin = qrobustness.timevarying.adversarial_fidelity(Hg, Hhatg, dt / q, ...
                        problem.Uf, factors(b + 1) * res.r_fs, 'n_starts', opt.n_starts, ...
                        'maxiter', opt.maxiter, 'ftol', opt.ftol, 'gtol', opt.gtol, ...
                        'starts', opt.starts, ...
                        'seed', opt.seed + 300 * i + 100 * s + 10 * g + b);
                    row{end + 1} = Fmin; %#ok<AGROW>
                    if factors(b + 1) == 1.0 && Fmin < ft - violation_tol
                        violated = true;
                    end
                end
            end
            row{end + 1} = double(violated); %#ok<AGROW>
            rows(end + 1, :) = row; %#ok<AGROW>
            n_violations = n_violations + violated;
            fprintf('ctrl %2d/%d %s: r_fs=%.3e Fmin@r_fs(x16)=%.6f %s\n', i + 1, ...
                numel(controllers), tags{s + 1}, res.r_fs, row{end - 2}, ...
                ternary(violated, 'VIOLATED', 'ok'));
        end
    end
    path = fullfile(opt.out, name);
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('%d attacks, %d violations (FT=%g, starts=%s)\nWrote %s\n', ...
        size(rows, 1) * numel(refinements) * numel(factors), n_violations, ft, opt.starts, path);
    if n_violations > 0
        error('qrobustness:examples:violation', '%d attacks at r_FS violated F_T', n_violations);
    end
end

function v = ternary(cond, a, b)
    if cond; v = a; else; v = b; end
end
