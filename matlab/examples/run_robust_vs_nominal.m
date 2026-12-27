% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_robust_vs_nominal(varargin)
%RUN_ROBUST_VS_NOMINAL Certified margins of robustified and nominal CNOT controllers.
%
%   Synthesises n_each plain GRAPE and n_each ensemble-robust CNOT
%   controllers (seeds 20260810, 20260811, ...). A seed is kept if nominal
%   error <= 1e-4 and fidelity > FT.
%   Writes robust_vs_nominal_<FT>.csv, as Python:
%   M, M_upper, r_FS, toggling-frame cancellation per H0, X1, X2, sampled
%   C_joint gauge inradius, and with 'adversary' the witness m_adv for X1
%   and X2.
%
%   Name-value options:
%     'root'      - repository root (default: detected)
%     'out'       - output directory (default results/cnot-<engine>)
%     'FT'        - threshold F_T (default 0.999)
%     'adversary' - also run the adversarial witness search (default false)
%     'evidence'  - false (default), true (write <out>/cnot_evidence_<FT>.json)
%                   or a path: replay inputs, as the Python driver writes
%     'n_each'    - controllers kept per family (default 20); fewer give a
%                   prefix of the full run
%     'controls'  - '' (default: synthesise) or a cnot_evidence_<FT>.json
%                   path: certify its controllers, in its order
%
%   Nominal GRAPE converges and reproduces Python controllers to about
%   1e-9. Robust runs stop at the 500-iteration limit on a rounding-steered
%   path: in Python a 1e-15 relative start change moves final controls by
%   O(1). Each engine synthesises its own robust controllers of the same
%   kind. 'controls' certifies the Python ones for parity.
%
%   Peer of scripts/run_robust_vs_nominal.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'adversary', false);
    addParameter(p, 'evidence', false);
    addParameter(p, 'n_each', 20);
    addParameter(p, 'controls', '');
    parse(p, varargin{:});
    opt = p.Results;

    if isempty(opt.root)
        here = fileparts(mfilename('fullpath'));
        opt.root = fileparts(fileparts(here));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        engine = 'matlab';
        if qrobustness.compat.is_octave(); engine = 'octave'; end
        opt.out = fullfile(opt.root, 'results', ['cnot-' engine]);
    end
    ft = opt.FT;
    evidence_path = '';
    if ischar(opt.evidence)
        evidence_path = opt.evidence;
    elseif opt.evidence
        evidence_path = fullfile(opt.out, sprintf('cnot_evidence_%s.json', shortest(ft)));
    end

    seed0 = 20260810;
    max_error = 1e-4;
    attempts_per_kept = 3;
    delta0 = 0.01;
    [H0, X1, X2, CNOT] = cnot_model();
    model = struct('H0', H0, 'X1', X1, 'X2', X2, 'CNOT', CNOT, 'tf', 4.0, 'tau', 20);
    samples = zeros(1, 3);
    for a = [-1, 1]
        for b = [-1, 1]
            for c = [-1, 1]
                samples(end + 1, :) = delta0 * [a, b, c]; %#ok<AGROW>
            end
        end
    end
    given = [];
    if ~isempty(opt.controls)
        given = read_evidence_controls(opt.controls);
    end

    headers = {'kind', 'seed', 'err', 'fid', 'budget', 'area_X1', 'area_X2'};
    for tag = {'H0', 'X1', 'X2'}
        headers = [headers, {['M_' tag{1}], ['Mupper_' tag{1}], ['rfs_' tag{1}]}]; %#ok<AGROW>
        if opt.adversary && ~strcmp(tag{1}, 'H0')
            headers = [headers, {['madv_' tag{1}], ['madvF_' tag{1}]}]; %#ok<AGROW>
        end
    end
    headers = [headers, {'cancel_H0', 'cancel_X1', 'cancel_X2', 'inradius_gauge'}];

    rows = cell(0, numel(headers));
    evidence_rows = {};
    for kind = {'nominal', 'robust'}
        kept = 0;
        i = 0;
        while kept < opt.n_each && i < attempts_per_kept * opt.n_each
            seed = seed0 + i;
            i = i + 1;
            if ~isempty(given)
                pick = find(strcmp({given.kind}, kind{1}) & [given.seed] == seed, 1);
                if isempty(pick); continue; end
                u = given(pick).controls;
                F_nom = qrobustness.synthesis.fidelity_and_control_gradient( ...
                    H0, {X1, X2}, u, model.tf / model.tau, CNOT);
                r = struct('u', u, 'error', 1 - F_nom);
            elseif strcmp(kind{1}, 'nominal')
                r = qrobustness.synthesis.grape(H0, {X1, X2}, CNOT, model.tf, model.tau, seed);
            else
                r = qrobustness.synthesis.grape_robust(H0, {X1, X2}, CNOT, model.tf, model.tau, ...
                                                       seed, samples);
            end
            if r.error > max_error
                continue
            end
            [m, ev] = margins_for(r.u, ft, opt.adversary, seed, model);
            if isempty(m)
                continue
            end
            kept = kept + 1;
            row = cell(1, numel(headers));
            row{1} = kind{1};
            row{2} = seed;
            row{3} = r.error;
            for j = 4:numel(headers)
                row{j} = m.(headers{j});
            end
            rows(end + 1, :) = row; %#ok<AGROW>
            evidence_rows{end + 1} = struct('kind', kind{1}, 'seed', seed, 'controls', r.u, ...
                                            'channels', ev); %#ok<AGROW>
            fprintf('%s %d/%d: eps0=%.2e M_X1=%.3e gauge_inr=%.3e\n', kind{1}, kept, ...
                    opt.n_each, r.error, m.M_X1, m.inradius_gauge);
        end
    end
    path = fullfile(opt.out, sprintf('robust_vs_nominal_%s.csv', shortest(ft)));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
    if ~isempty(evidence_path)
        write_evidence(evidence_path, ft, evidence_rows);
        fprintf('Wrote %s\n', evidence_path);
    end
end

function [out, evidence] = margins_for(u, ft, adversary, seed, model)
    % Certificates for one controller; empty if it misses FT.
    tags = {'H0', 'X1', 'X2'};
    tau = model.tau;
    dt = model.tf / tau;
    dim = 4;
    H_list = cell(1, tau);
    dHs = struct('H0', {repmat({model.H0}, 1, tau)}, 'X1', {cell(1, tau)}, 'X2', {cell(1, tau)});
    for k = 1:tau
        H_list{k} = model.H0 + u(1, k) * model.X1 + u(2, k) * model.X2;
        dHs.X1{k} = u(1, k) * model.X1;
        dHs.X2{k} = u(2, k) * model.X2;
    end
    out = [];
    evidence = struct();
    F0 = qrobustness.gate_fidelity(qrobustness.propagator(H_list, dt), model.CNOT);
    if F0 <= ft
        return
    end
    C = [qrobustness.structure_constant('drift', model.H0, dt, tau), ...
         qrobustness.structure_constant('control', model.X1, dt, tau, u(1, :)), ...
         qrobustness.structure_constant('control', model.X2, dt, tau, u(2, :))];
    out = struct('fid', F0, 'budget', acos(ft) - acos(min(F0, 1)), ...
                 'area_X1', sum(abs(u(1, :))), 'area_X2', sum(abs(u(2, :))));
    for j = 1:3
        tag = tags{j};
        dH = dHs.(tag);
        fid_fn = @(mu) structure_fidelity(H_list, dH, mu, dt, model.CNOT);
        L = qrobustness.lipschitz_constant(ft, dim, C(j));
        res = qrobustness.iterative_margin(fid_fn, L, ft, 'mu0', 0, 'eta', 1e-6, ...
                                           'margin_tol', 1e-8);
        out.(['M_' tag]) = res.M;
        if res.M_minus <= res.M_plus
            out.(['Mupper_' tag]) = res.M_upper_minus;
        else
            out.(['Mupper_' tag]) = res.M_upper_plus;
        end
        witnesses = [];
        uppers = [res.M_upper_minus, res.M_upper_plus];
        signs = [-1, 1];
        for s = 1:2
            if isfinite(uppers(s)) && fid_fn(signs(s) * uppers(s)) < ft
                witnesses(end + 1) = signs(s) * uppers(s); %#ok<AGROW>
            end
        end
        evidence.(tag) = struct('static_prefix', res.M, 'static_witnesses', witnesses, ...
                                'trajectory_witness', []);
        fs = qrobustness.timevarying.fs_margin(dH, dt, F0, ft);
        out.(['rfs_' tag]) = fs.r_fs;
        if adversary && j > 1
            br = qrobustness.timevarying.adversarial_upper_bound( ...
                H_list, dH, dt, model.CNOT, ft, fs.r_fs, 2 * res.M, 'rel_tol', 5e-2, ...
                'seed', seed + 1000 * (j - 1), 'n_starts', 4, 'starts', 'legacy', 'maxiter', 200);
            out.(['madv_' tag]) = NaN;
            out.(['madvF_' tag]) = NaN;
            if ~isempty(br.delta_adv)
                Hp = cell(1, tau);
                for k = 1:tau
                    Hp{k} = H_list{k} + br.delta_adv(k) * dH{k};
                end
                F = qrobustness.gate_fidelity(qrobustness.propagator(Hp, dt), model.CNOT);
                if F < ft
                    out.(['madv_' tag]) = br.m_adv;
                    out.(['madvF_' tag]) = F;
                    evidence.(tag).trajectory_witness = br.delta_adv(:).';
                end
            end
        end
    end
    for j = 1:3
        T = qrobustness.timevarying.toggling_frame_integral(H_list, dHs.(tags{j}), dt);
        out.(['cancel_' tags{j}]) = norm(T, 'fro');
    end
    G = qrobustness.multiparam.joint_gauge({dHs.H0, dHs.X1, dHs.X2}, dt);
    sphere = qrobustness.multiparam.sphere_directions(3, 100, 0);
    r = Inf;
    for i = 1:size(sphere, 1)
        Ld = qrobustness.multiparam.joint_gauge_L_dir(G, sphere(i, :).', ft, dim);
        if Ld > 0
            r = min(r, (F0 - ft) / Ld);
        end
    end
    out.inradius_gauge = r;
end

function F = structure_fidelity(H_list, dH, mu, dt, Uf)
    Hp = cell(1, numel(H_list));
    for k = 1:numel(H_list)
        Hp{k} = H_list{k} + mu * dH{k};
    end
    F = qrobustness.gate_fidelity(qrobustness.propagator(Hp, dt), Uf);
end

function given = read_evidence_controls(path)
    % kind, seed and controls of every evidence-file controller.
    % Numbers parsed with str2double: Octave jsondecode is not correctly
    % rounded.
    text = fileread(path);
    tok = regexp(text, ['"kind":"(\w+)","seed":(\d+),"controls":\[\[([^\]]*)\],\[([^\]]*)\]\]'], ...
                 'tokens');
    given = struct('kind', {}, 'seed', {}, 'controls', {});
    for i = 1:numel(tok)
        t = tok{i};
        u = [str2double(strsplit(t{3}, ',')); str2double(strsplit(t{4}, ','))];
        given(end + 1) = struct('kind', t{1}, 'seed', str2double(t{2}), 'controls', u); %#ok<AGROW>
    end
    if isempty(given)
        error('run_robust_vs_nominal:controls', 'no controllers found in %s', path);
    end
end

function write_evidence(path, ft, rows)
    % Replay inputs in the Python json.dumps(separators=(',', ':')) layout
    % and key order; every float written exactly.
    parts = cell(1, numel(rows));
    for i = 1:numel(rows)
        r = rows{i};
        ch = {};
        for tag = {'H0', 'X1', 'X2'}
            e = r.channels.(tag{1});
            traj = 'null';
            if ~isempty(e.trajectory_witness)
                traj = num_list(e.trajectory_witness);
            end
            ch{end + 1} = sprintf('"%s":{"static_prefix":%s,"static_witnesses":%s,"trajectory_witness":%s}', ...
                                  tag{1}, shortest(e.static_prefix), num_list(e.static_witnesses), traj); %#ok<AGROW>
        end
        parts{i} = sprintf('{"kind":"%s","seed":%d,"controls":[%s,%s],"channels":{%s}}', ...
                           r.kind, r.seed, num_list(r.controls(1, :)), num_list(r.controls(2, :)), ...
                           strjoin(ch, ','));
    end
    folder = fileparts(path);
    if ~isempty(folder) && ~exist(folder, 'dir'); mkdir(folder); end
    fid = fopen(path, 'w');
    if fid < 0
        error('run_robust_vs_nominal:write', 'cannot write %s', path);
    end
    closer = onCleanup(@() fclose(fid));
    fprintf(fid, '{"model":"xqrm-cnot-v1","threshold":"%s","controllers":[%s]}\n', ...
            shortest(ft), strjoin(parts, ','));
end

function s = num_list(v)
    items = arrayfun(@shortest, v, 'UniformOutput', false);
    s = ['[' strjoin(items, ',') ']'];
end

function s = shortest(x)
    % The shortest decimal that reads back as x, as Python's repr writes it.
    if ~isfinite(x)
        error('run_robust_vs_nominal:nonfinite', 'evidence values must be finite');
    end
    for digits = 1:17
        s = sprintf('%.*g', digits, x);
        if str2double(s) == x
            break
        end
    end
    s = regexprep(s, 'e([+-])0*(\d\d)', 'e$1$2');
    if isempty(regexp(s, '[.e]', 'once'))
        s = [s '.0'];
    end
end
