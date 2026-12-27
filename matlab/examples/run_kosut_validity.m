function run_kosut_validity(varargin)
%RUN_KOSUT_VALIDITY Adversarial check of Kosut et al. margin M^K (arXiv:2507.01215).
%
%   Every main-ensemble controller and structure H0, H1, H2: M^K (constant)
%   or M^K_tv ('uncertainty', 'trajectory'), with angular absorption of
%   nominal error 1 - F0 (F0 recomputed from the controls) at the
%   margin-maximising scalar shift (qrobustness.kosut.shifted_rates).
%   Multi-start adversary (qrobustness.timevarying.adversarial_fidelity,
%   L-BFGS-B peer, NumPy seeded starts) finds the least fidelity over
%   piecewise-constant trajectories with ||delta||_inf <= m, for m = M^K
%   and 1.05 M^K, on the control grid and its refinements.
%   Violation: F < F_T - 1e-10 at m = M^K. Error unless 'allow_violations'.
%
%   Writes validity_<FT>[_tv].csv (constant class or 'witness_out': also
%   the violating rows), columns and order as Python.
%
%   Name-value options (Python flags; numbers may be text, as Makefile
%   MFLAGS pass them):
%     'root', 'out'      - repository root, output directory (default
%                          results/time-bandwidth-bound-<engine>)
%     'FT'               - threshold (default 0.999)
%     'controller_dir'   - default data/controllers/problem9_tf15_K32_quasi-newton
%     'max_error'        - nominal error filter (default 1e-4)
%     'n_starts'         - starts per attack (default 6)
%     'maxiter'          - L-BFGS-B iterations per start (default 5000)
%     'ftol', 'gtol'     - L-BFGS-B stopping (default 1e-15, 1e-12; run to the
%                          vertex, scripts/_drivers.py ADV_*)
%     'seed'             - base seed (default 20260731)
%     'refinements'      - sub-intervals per control interval (default [1 4 16])
%     'starts'           - 'legacy' (default) or 'mixed'
%     'allow_violations' - record violations without failing (default false)
%     'first'            - first N controllers (default [] = all)
%     'controller'       - one 1-based controller (default [])
%     'structure'        - one structure (default '' = all)
%     'witness_out'      - file for violating rows (default '')
%     'uncertainty'      - 'constant' (default) or 'trajectory'
%     'part'             - [k n]: controllers k, k + n, ... (default [] =
%                          all), for a run split into n processes
%     'merge_from'       - part directories: merge tables in controller
%                          order into 'out' (witness file from violated
%                          rows) and attack nothing
%
%   Peer of scripts/run_kosut_validity.py.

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
    addParameter(p, 'seed', 20260731);
    addParameter(p, 'refinements', [1, 4, 16]);
    addParameter(p, 'starts', 'legacy');
    addParameter(p, 'allow_violations', false);
    addParameter(p, 'first', []);
    addParameter(p, 'controller', []);
    addParameter(p, 'structure', '');
    addParameter(p, 'witness_out', '');
    addParameter(p, 'uncertainty', 'constant');
    addParameter(p, 'part', []);
    addParameter(p, 'merge_from', {});
    parse(p, varargin{:});
    opt = p.Results;
    for f = {'FT', 'max_error', 'n_starts', 'maxiter', 'ftol', 'gtol', 'seed', 'refinements', ...
             'first', 'controller', 'part'}
        if ischar(opt.(f{1}))
            opt.(f{1}) = str2num(opt.(f{1})); %#ok<ST2NM>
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
    refinements = opt.refinements(:).';
    suffix = '';
    if strcmp(opt.uncertainty, 'trajectory')
        suffix = '_tv';
    end
    name = sprintf('validity_%g%s.csv', ft, suffix);
    witness = opt.witness_out;
    if isempty(witness) && strcmp(opt.uncertainty, 'constant')
        witness = fullfile(opt.out, sprintf('validity_witness_%g.csv', ft));
    end
    if ~isempty(opt.merge_from)
        merge_parts(fullfile(opt.out, name), witness, ...
            cellfun(@(d) fullfile(d, name), opt.merge_from, 'UniformOutput', false));
        return
    end

    problem = qrobustness.load_problem(fullfile(opt.controller_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers( ...
        fullfile(opt.controller_dir, 'controllers.csv'), opt.max_error);
    if ~isempty(opt.first)
        controllers = controllers(1:min(opt.first, numel(controllers)));
    end
    if ~isempty(opt.controller)
        idx = opt.controller;
    else
        idx = 1:numel(controllers);
    end
    if ~isempty(opt.part)
        idx = idx(opt.part(1):opt.part(2):end);
    end
    if isempty(opt.structure)
        stags = tags;
    else
        stags = {opt.structure};
    end

    headers = {'controller', 'structure', 'fid', 'err', 'KM'};
    for q = refinements
        headers = [headers, strcat({'Fmin_m1_', 'Fmin_m105_'}, grid_label(q))]; %#ok<AGROW>
    end
    headers = [headers, {'violated', 'omega_avg_traj', 'omega_unc_traj', ...
        'omega_avg_excess'}];
    rows = cell(0, numel(headers));
    n_attacks = 0;
    for i = idx
        for s = 1:numel(stags)
            [row, na] = attack_one(i, controllers{i}, stags{s}, problem, ft, opt, ...
                refinements, headers);
            rows(end + 1, :) = row; %#ok<AGROW>
            n_attacks = n_attacks + na;
            fprintf('ctrl %2d/%d %s: KM=%.3e %s\n', i, numel(controllers), stags{s}, ...
                row{5}, ternary(row{strcmp(headers, 'violated')}, 'VIOLATED', 'ok'));
        end
    end
    viol = cell2mat(rows(:, strcmp(headers, 'violated')));
    path = fullfile(opt.out, name);
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('\n%d attacks, %d violations (%s uncertainty class, starts=%s)\nWrote %s\n', ...
        n_attacks, sum(viol), opt.uncertainty, opt.starts, path);
    if ~isempty(witness) && isempty(opt.part)
        qrobustness.compat.write_table_csv(witness, headers, rows(viol == 1, :));
        fprintf('Wrote %s\n', witness);
    end
    if any(viol) && ~opt.allow_violations
        error('run_kosut_validity:Violation', '%d violations', sum(viol));
    end
end

function merge_parts(path, witness, parts)
%MERGE_PARTS Merge the part tables; the witness file holds the violated rows.
    lines = merge_part_tables(path, parts);
    fprintf('Wrote %s\n', path);
    if isempty(witness)
        return
    end
    header = strtok(fileread(path), sprintf('\n'));
    col = find(strcmp(strsplit(header, ','), 'violated'));
    keep = false(size(lines));
    for i = 1:numel(lines)
        fields = strsplit(lines{i}, ',');
        keep(i) = strcmp(fields{col}, '1');
    end
    fid = fopen(witness, 'w');
    fprintf(fid, '%s\n', header, lines{keep});
    fclose(fid);
    fprintf('Wrote %s\n', witness);
end

function [row, n_attacks] = attack_one(i, c, tag, problem, ft, opt, refinements, headers)
%ATTACK_ONE Attack one (controller, structure) pair; the CSV row as a cell.
    stride_ctrl = 300;
    stride_structure = 100;
    stride_refinement = 10;
    violation_tol = 1e-10;
    factors = [1.0, 1.05];
    dt = c.tf / c.tau;
    H_list = qrobustness.perturbed_hamiltonians(problem.H0, problem.H1, problem.H2, ...
        c.u1, c.u2, tag, 0);
    dH = qrobustness.dH_structure(problem.H0, problem.H1, problem.H2, c.u1, c.u2, tag);
    eps0 = 1 - qrobustness.gate_fidelity(qrobustness.propagator(H_list, dt), problem.Uf);
    klr = qrobustness.kosut.shifted_rates(H_list, dH, dt, ft, eps0, 'angular', [], [], ...
        {opt.uncertainty});
    rates = klr.(opt.uncertainty);
    KM = qrobustness.kosut.margin(rates, ft, eps0, 'angular', opt.uncertainty);
    % The structure the shifted rates were computed with.
    if strcmp(rates.shift_family, 'mid')
        S = qrobustness.kosut.centre_structures(dH);
    else
        S = dH;
    end
    S = cellfun(@(A) A - rates.shift * eye(size(A, 1)), S, 'UniformOutput', false);

    row = cell(1, numel(headers));
    row(1:5) = {i, tag, c.fid, c.error, KM};
    row(end - 2:end) = {[], [], []};
    violated = false;
    n_attacks = 0;
    ti = find(strcmp({'H0', 'H1', 'H2'}, tag)) - 1;
    for g = 1:numel(refinements)
        q = refinements(g);
        if ~(KM > 0)
            row{strcmp(headers, ['Fmin_m1_' grid_label(q)])} = NaN;
            row{strcmp(headers, ['Fmin_m105_' grid_label(q)])} = NaN;
            continue
        end
        [Hg, Hhatg] = qrobustness.lengthspace.refine(H_list, dH, q);
        [~, Sg] = qrobustness.lengthspace.refine(H_list, S, q);
        dtg = dt / q;
        for b = 1:numel(factors)
            m = factors(b) * KM;
            seed = opt.seed + stride_ctrl * (i - 1) + stride_structure * ti ...
                + stride_refinement * (g - 1) + (b - 1);
            [Fmin, delta] = qrobustness.timevarying.adversarial_fidelity(Hg, Hhatg, ...
                dtg, problem.Uf, m, 'n_starts', opt.n_starts, 'maxiter', opt.maxiter, ...
                'ftol', opt.ftol, 'gtol', opt.gtol, 'seed', seed, 'starts', opt.starts);
            if b == 1
                key = 'm1';
            else
                key = 'm105';
            end
            row{strcmp(headers, sprintf('Fmin_%s_%s', key, grid_label(q)))} = Fmin;
            n_attacks = n_attacks + 1;
            if b == 1 && Fmin < ft - violation_tol
                violated = true;
                traj = cell(size(Sg));
                for k = 1:numel(Sg)
                    traj{k} = delta(k) * Sg{k};
                end
                rt = qrobustness.kosut.uncertainty_rates(Hg, traj, dtg);
                denom = m * rates.w_avg;
                excess = NaN;
                if denom > 0
                    excess = rt.w_avg / denom;
                end
                row(end - 2:end) = {rt.w_avg, rt.w_unc, excess};
            end
        end
    end
    row{strcmp(headers, 'violated')} = double(violated);
end

function s = grid_label(q)
%GRID_LABEL Column suffix of a refinement level; the control grid is 'grid'.
    if q == 1
        s = 'grid';
    else
        s = sprintf('x%d', q);
    end
end

function out = ternary(c, a, b)
%TERNARY a if c, else b.
    if c
        out = a;
    else
        out = b;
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
