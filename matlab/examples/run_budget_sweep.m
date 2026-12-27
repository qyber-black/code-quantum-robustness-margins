function run_budget_sweep(varargin)
%RUN_BUDGET_SWEEP Adversarial minimum fidelity against the sup-norm budget.
%
%   One main-ensemble controller and structure: least fidelity the
%   multi-start adversary finds over ||delta||_inf <= m.
%   Adversary: qrobustness.timevarying.adversarial_fidelity, L-BFGS-B peer,
%   NumPy seeded random starts. Geometric budgets m from r_0/2 to 1.4 M^K,
%   control grid and x4, x16 refinements.
%   M^K and M^K_tv as in the paper tables: nominal error 1 - F0 (F0
%   recomputed), angular absorption, margin-maximising scalar shift,
%   smallest trajectory bound.
%
%   Writes budget_sweep_ctrl<i>_<tag>.csv; columns, rows and trailing
%   comment line (r0, rfs, KMtv, KM, FT) as Python.
%
%   Name-value options:
%     'root', 'out' - repository root, output directory (default
%                     results/time-bandwidth-bound-<engine>)
%     'FT'          - threshold (default 0.999)
%     'controller'  - 1-based controller (default 16)
%     'structure'   - 'H0', 'H1' (default) or 'H2'
%     'n_budgets'   - budgets (default 14)
%     'n_starts'    - starts per attack (default 6)
%     'maxiter'     - L-BFGS-B iterations per start (default 400)
%     'seed'        - base seed (default 20260803)
%
%   Peer of scripts/run_budget_sweep.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controller', 16);
    addParameter(p, 'structure', 'H1');
    addParameter(p, 'n_budgets', 14);
    addParameter(p, 'n_starts', 6);
    addParameter(p, 'maxiter', 400);
    addParameter(p, 'seed', 20260803);
    parse(p, varargin{:});
    opt = p.Results;
    for f = {'FT', 'controller', 'n_budgets', 'n_starts', 'maxiter', 'seed'}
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
    ft = opt.FT;
    tag = opt.structure;
    refinements = [1, 4, 16];
    stride_budget = 100;

    ctrl_dir = fullfile(opt.root, 'data', 'controllers', 'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl_dir, 'problem9.mat'));
    controllers = qrobustness.load_controllers(fullfile(ctrl_dir, 'controllers.csv'), 1e-4);
    c = controllers{opt.controller};
    dt = c.tf / c.tau;
    H_list = qrobustness.perturbed_hamiltonians(problem.H0, problem.H1, problem.H2, ...
        c.u1, c.u2, tag, 0);
    dH = qrobustness.dH_structure(problem.H0, problem.H1, problem.H2, c.u1, c.u2, tag);

    eps0 = 1 - qrobustness.gate_fidelity(qrobustness.propagator(H_list, dt), problem.Uf);
    klr = qrobustness.kosut.shifted_rates(H_list, dH, dt, ft, eps0);
    KM = qrobustness.kosut.margin(klr.constant, ft, eps0);
    KMtv = qrobustness.kosut.margin(klr.trajectory, ft, eps0, 'angular', 'trajectory');
    specs = {{'drift', problem.H0}, {'control', problem.H1, c.u1}, ...
             {'control', problem.H2, c.u2}};
    [~, L] = qrobustness.multiparam.structure_constants(specs, dt, c.tau, ft, problem.dim);
    j = find(strcmp({'H0', 'H1', 'H2'}, tag));
    r0 = qrobustness.timevarying.uniform_margin(L(j), c.fid, ft);
    fs = qrobustness.timevarying.fs_margin(dH, dt, c.fid, ft);
    rfs = fs.r_fs;

    % numpy.geomspace step for step: 10 .^ linspace(log10(lo), log10(hi)),
    % with the end points set exactly.
    lo = 0.5 * r0;
    hi = 1.4 * KM;
    a = log10(lo);
    step = (log10(hi) - a) / (opt.n_budgets - 1);
    y = (0:opt.n_budgets - 1) * step + a;
    y(end) = log10(hi);
    budgets = 10.^y;
    budgets(1) = lo;
    budgets(end) = hi;
    headers = [{'m'}, arrayfun(@(q) sprintf('Fmin_x%d', q), refinements, ...
        'UniformOutput', false)];
    rows = cell(numel(budgets), numel(headers));
    for bi = 1:numel(budgets)
        m = budgets(bi);
        rows{bi, 1} = m;
        for g = 1:numel(refinements)
            q = refinements(g);
            [Hr, dHr] = qrobustness.lengthspace.refine(H_list, dH, q);
            rows{bi, g + 1} = qrobustness.timevarying.adversarial_fidelity(Hr, dHr, ...
                dt / q, problem.Uf, m, 'n_starts', opt.n_starts, 'maxiter', ...
                opt.maxiter, 'seed', opt.seed + stride_budget * (bi - 1) + (g - 1));
        end
        fprintf('budget %d/%d m=%.3e: x1=%.6f x4=%.6f x16=%.6f\n', bi, ...
            numel(budgets), m, rows{bi, 2:end});
    end
    path = fullfile(opt.out, sprintf('budget_sweep_ctrl%d_%s.csv', opt.controller, tag));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fid = fopen(path, 'a');
    fprintf(fid, '# r0=%s rfs=%s KMtv=%s KM=%s FT=%g\n', sci6(r0), sci6(rfs), ...
        sci6(KMtv), sci6(KM), ft);
    fclose(fid);
    fprintf('Wrote %s\n', path);
end

function s = sci6(x)
%SCI6 Python's '{:.6e}': two-digit exponent at least.
    s = regexprep(sprintf('%.6e', x), 'e([+-])0*(\d\d+)', 'e$1$2');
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
