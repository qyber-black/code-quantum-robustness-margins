% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_adversarial_witnesses(varargin)
%RUN_ADVERSARIAL_WITNESSES Adversarial trajectory witnesses for the three ensembles.
%   Writes trajectory_witnesses_<FT>.csv and .json: every controller and
%   structure of three-qubit (H0, H1, H2), CNOT (H0, X1, X2) and
%   four-qubit (H0, X1..X4); smallest-amplitude violating waveform from
%   qrobustness.adversary.trajectory_witness; average case, then worst case
%   (from the average-case witness); settings.refine = 4 sub-steps per
%   control interval. Rows, columns and order as Python. NaN if none found.
%
%   Name-value options:
%     'root'      - repository root (default: detected)
%     'out'       - output directory (default results/adversarial-witnesses-<engine>)
%     'FT'        - threshold F_T (default 0.999)
%     'first'     - first N controllers per ensemble (default 0 = all)
%     'ensembles' - subset of {'threeq', 'cnot', 'fourq'} (default all)
%     'jobs'      - MATLAB parfor workers (default 1; Octave serial)
%     'part'      - [k n]: searches k, k + n, ...; write
%                   <stem>.part<k>of<n>.csv/.json (parallel Octave)
%     'merge'     - n: merge n part files into final outputs and remove
%                   them (no search)
%
%   Peer of scripts/run_adversarial_witnesses.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'first', 0);
    addParameter(p, 'ensembles', {'threeq', 'cnot', 'fourq'});
    addParameter(p, 'jobs', 1);
    addParameter(p, 'part', []);
    addParameter(p, 'merge', 0);
    parse(p, varargin{:});
    opt = p.Results;
    if ischar(opt.ensembles)
        opt.ensembles = {opt.ensembles};
    end

    % Search settings; same values as SETTINGS in the Python driver.
    settings = struct('refine', 4, 'm_cap', 1.0, 'rel_tol', 5e-3, 'maxiter', 100, 'margin', 1e-10, ...
                      'n_gram', 2, 'n_square', 6);

    if isempty(opt.root)
        here = fileparts(mfilename('fullpath'));
        opt.root = fileparts(fileparts(here));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        engine = 'matlab';
        if qrobustness.compat.is_octave()
            engine = 'octave';
        end
        opt.out = fullfile(opt.root, 'results', ['adversarial-witnesses-' engine]);
    end
    if ~exist(opt.out, 'dir'); mkdir(opt.out); end
    stem = fullfile(opt.out, sprintf('trajectory_witnesses_%g', opt.FT));

    if opt.merge > 0
        merge_parts(stem, opt.merge);
        return
    end

    % Job list in the Python order: ensemble, controller, structure.
    jobs = {};
    models = struct();
    for e = 1:numel(opt.ensembles)
        name = opt.ensembles{e};
        models.(name) = load_ensemble(opt.root, name);
        n = numel(models.(name).seeds);
        if opt.first > 0
            n = min(n, opt.first);
        end
        for ci = 1:n
            for t = 1:numel(models.(name).tags)
                jobs{end + 1} = {name, ci, models.(name).tags{t}}; %#ok<AGROW>
            end
        end
    end
    idx = 1:numel(jobs);
    if ~isempty(opt.part)
        idx = opt.part(1):opt.part(2):numel(jobs);
        stem = sprintf('%s.part%dof%d', stem, opt.part(1), opt.part(2));
    end

    results = cell(1, numel(idx));
    use_pool = opt.jobs > 1 && ~qrobustness.compat.is_octave() ...
        && license('test', 'Distrib_Computing_Toolbox');
    if use_pool && isempty(gcp('nocreate'))
        parpool(opt.jobs);
    end
    t_all = tic;
    if use_pool
        parfor (i = 1:numel(idx), opt.jobs)
            results{i} = search_job(models, jobs{idx(i)}, opt.FT, settings);
        end
    else
        for i = 1:numel(idx)
            results{i} = search_job(models, jobs{idx(i)}, opt.FT, settings);
        end
    end
    items = [results{:}];
    write_outputs(stem, items, opt.FT, settings);
    fprintf('%d searches, %d witnesses, %.0f s\n', numel(items), sum([items.found]), toc(t_all));
end

function m = load_ensemble(root, name)
    data = fullfile(root, 'data', 'controllers');
    if strcmp(name, 'threeq')
        ctrl = fullfile(data, 'problem9_tf15_K32_quasi-newton');
        problem = qrobustness.load_problem(fullfile(ctrl, 'problem9.mat'));
        controllers = qrobustness.load_controllers(fullfile(ctrl, 'controllers.csv'), 1e-4);
        m.H0 = problem.H0;
        m.X = {problem.H1, problem.H2};
        m.Uf = problem.Uf;
        m.tags = {'H0', 'H1', 'H2'};
        m.seeds = nan(1, numel(controllers));
        m.u = cell(1, numel(controllers));
        for ci = 1:numel(controllers)
            m.u{ci} = [controllers{ci}.u1; controllers{ci}.u2];
        end
        m.tf = controllers{1}.tf;
        m.tau = controllers{1}.tau;
        return
    end
    if strcmp(name, 'cnot')
        folder = 'cnot_tf4_K20_lbfgs';
        n_ctrl = 2;
    else
        folder = 'chain4q_tf24_K96_lbfgs';
        n_ctrl = 4;
    end
    s = qrobustness.compat.read_npz(fullfile(data, folder, 'problem.npz'));
    m.H0 = s.H0;
    m.X = cell(1, n_ctrl);
    m.tags = {'H0'};
    for j = 1:n_ctrl
        m.X{j} = s.(sprintf('X%d', j));
        m.tags{end + 1} = sprintf('X%d', j);
    end
    m.Uf = s.Uf;
    m.tf = s.tf;
    m.tau = s.tau;
    csv_path = fullfile(data, folder, 'controllers.csv');
    if qrobustness.compat.is_octave()
        rows = dlmread(csv_path, ',', 1, 0);
    else
        rows = readmatrix(csv_path, 'NumHeaderLines', 1);
    end
    m.seeds = rows(:, 1).';
    m.u = cell(1, size(rows, 1));
    for ci = 1:size(rows, 1)
        m.u{ci} = reshape(rows(ci, 4:3 + n_ctrl * m.tau), m.tau, n_ctrl).';
    end
end

function [H, S, dt] = model(m, ci, tag)
    u = m.u{ci};
    tau = m.tau;
    H = cell(1, tau);
    S = cell(1, tau);
    for k = 1:tau
        Hk = m.H0;
        for j = 1:numel(m.X)
            Hk = Hk + u(j, k) * m.X{j};
        end
        H{k} = Hk;
    end
    if strcmp(tag, 'H0')
        S(:) = {m.H0};
    else
        j = str2double(tag(2:end));
        for k = 1:tau
            S{k} = u(j, k) * m.X{j};
        end
    end
    dt = m.tf / tau;
end

function out = search_job(models, job, FT, settings)
    name = job{1};
    ci = job{2};
    tag = job{3};
    m = models.(name);
    [H, S, dt] = model(m, ci, tag);
    q = settings.refine;
    H = reshape(repmat(H, q, 1), 1, []);
    S = reshape(repmat(S, q, 1), 1, []);
    dt = dt / q;
    gram = qrobustness.adversary.sensitivity_gram(H, S, dt);
    kinds = {'avg', 'wc'};
    warm = [];
    out = struct([]);
    for c = 1:2
        t0 = tic;
        w = qrobustness.adversary.trajectory_witness(H, S, dt, m.Uf, FT, kinds{c}, ...
            'warm', warm, 'gram', gram, 'm_cap', settings.m_cap, 'rel_tol', settings.rel_tol, ...
            'maxiter', settings.maxiter, 'margin', settings.margin, ...
            'n_gram', settings.n_gram, 'n_square', settings.n_square);
        if c == 1 && w.found
            warm = w.delta;
        end
        r = struct('ensemble', name, 'controller', ci, 'seed', m.seeds(ci), 'structure', tag, ...
                   'case', kinds{c}, 'steps', numel(H), 'F0', w.F0, 'found', double(w.found), ...
                   'm_adv', w.m_adv, 'F_adv', w.F_adv, 'm_ray', w.m_ray, 'm_const', w.m_const, ...
                   'start', w.start, 'levels', w.levels, 'evaluations', w.evaluations, ...
                   'seconds', toc(t0), 'delta', [], 'psi', []);
        if w.found
            r.delta = w.delta;
            r.psi = w.psi;
        end
        if isempty(out)
            out = r;
        else
            out(end + 1) = r; %#ok<AGROW>
        end
    end
end

function write_outputs(stem, items, FT, settings)
    fid = fopen([stem '.csv'], 'w');
    fprintf(fid, ['ensemble,controller,seed,structure,case,steps,F0,found,m_adv,F_adv,' ...
                  'm_ray,m_const,start,levels,evaluations,seconds\n']);
    for i = 1:numel(items)
        r = items(i);
        seed = '';
        if ~isnan(r.seed)
            seed = sprintf('%d', r.seed);
        end
        fprintf(fid, '%s,%d,%s,%s,%s,%d,%s,%d,%s,%s,%s,%s,%s,%d,%d,%.1f\n', r.ensemble, ...
                r.controller, seed, r.structure, r.case, r.steps, num(r.F0), r.found, ...
                num(r.m_adv), num(r.F_adv), num(r.m_ray), num(r.m_const), r.start, ...
                r.levels, r.evaluations, r.seconds);
    end
    fclose(fid);
    fprintf('Wrote %s.csv\n', stem);

    fid = fopen([stem '.json'], 'w');
    fprintf(fid, '{\n "threshold": "%g",\n "settings": {', FT);
    names = fieldnames(settings);
    for i = 1:numel(names)
        sep = ', ';
        if i == numel(names); sep = ''; end
        fprintf(fid, '"%s": %s%s', names{i}, num(settings.(names{i})), sep);
    end
    fprintf(fid, '},\n "witnesses": [\n');
    for i = 1:numel(items)
        r = items(i);
        fprintf(fid, '  {"ensemble": "%s", "controller": %d, "structure": "%s", "case": "%s", ', ...
                r.ensemble, r.controller, r.structure, r.case);
        fprintf(fid, '"delta": %s, "psi_re": %s, "psi_im": %s}', vec(r.delta), ...
                vec(real(r.psi)), vec(imag(r.psi)));
        if i < numel(items)
            fprintf(fid, ',\n');
        else
            fprintf(fid, '\n');
        end
    end
    fprintf(fid, ' ]\n}\n');
    fclose(fid);
    fprintf('Wrote %s.json\n', stem);
end

function s = num(x)
    if isnan(x)
        s = 'NaN';
    else
        s = sprintf('%.17g', x);
    end
end

function s = vec(x)
    if isempty(x)
        s = 'null';
        return
    end
    parts = arrayfun(@(v) sprintf('%.17g', v), x(:).', 'UniformOutput', false);
    s = ['[' strjoin(parts, ', ') ']'];
end

function merge_parts(stem, n)
    % Part k holds searches k, k + n, ...: interleave them back.
    lines = cell(1, n);
    traj = cell(1, n);
    header = '';
    jhead = '';
    for k = 1:n
        part = sprintf('%s.part%dof%d', stem, k, n);
        text = fileread([part '.csv']);
        l = regexp(text, '\n', 'split');
        l = l(~cellfun(@isempty, l));
        header = l{1};
        lines{k} = l(2:end);
        text = fileread([part '.json']);
        l = regexp(text, '\n', 'split');
        jhead = strjoin(l(1:4), sprintf('\n'));
        w = l(5:end);
        w = w(strncmp(w, '  {', 3));
        traj{k} = regexprep(w, ',$', '');
    end
    % Two rows (avg, wc) per search.
    rows = {};
    trows = {};
    pending = true;
    i = 0;
    while pending
        pending = false;
        for k = 1:n
            if 2 * i + 2 <= numel(lines{k})
                rows = [rows, lines{k}(2 * i + 1:2 * i + 2)]; %#ok<AGROW>
                trows = [trows, traj{k}(2 * i + 1:2 * i + 2)]; %#ok<AGROW>
                pending = true;
            end
        end
        i = i + 1;
    end
    fid = fopen([stem '.csv'], 'w');
    fprintf(fid, '%s\n', header, rows{:});
    fclose(fid);
    fid = fopen([stem '.json'], 'w');
    fprintf(fid, '%s\n%s\n ]\n}\n', jhead, strjoin(trows, sprintf(',\n')));
    fclose(fid);
    for k = 1:n
        part = sprintf('%s.part%dof%d', stem, k, n);
        delete([part '.csv']);
        delete([part '.json']);
    end
    fprintf('Merged %d parts into %s.csv and .json\n', n, stem);
end
