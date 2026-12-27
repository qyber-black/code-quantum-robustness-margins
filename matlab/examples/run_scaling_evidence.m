% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_scaling_evidence(varargin)
%RUN_SCALING_EVIDENCE Gauge cost versus qubit count: Pauli coefficients against matrices.
%
%   Writes scaling_evidence.csv, scaling_fits.csv and
%   scaling_evidence_environment.json; columns, families, caps and timing
%   protocol as Python. Values: gauge cost given the budget. A certificate
%   also needs F(U_0) or F_wc(U_0), not computed here.
%
%   Name-value options:
%     'root'      - repository root (default: detected)
%     'out'       - output directory (default results/scaling-evidence-<engine>)
%     'n_max'     - largest n (default 50)
%     'dense_max' - cap on n for every dense part (default 10)
%     'repeats'   - timed samples for both routes (default 7 Pauli, 3 dense)
%
%   Peer of scripts/run_scaling_evidence.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'n_max', 50);
    addParameter(p, 'dense_max', 10);
    addParameter(p, 'repeats', []);
    parse(p, varargin{:});
    opt = p.Results;

    if isempty(opt.root)
        here = fileparts(mfilename('fullpath'));
        opt.root = fileparts(fileparts(here));
    end
    addpath(fullfile(opt.root, 'matlab'));
    engine = 'matlab';
    if qrobustness.compat.is_octave(); engine = 'octave'; end
    if strcmp(engine, 'matlab')
        % MATLAB ignores SERIAL_BLAS thread variables; one computational
        % thread, as Python (Octave follows them).
        previous = maxNumCompThreads(1);
        restore = onCleanup(@() maxNumCompThreads(previous)); %#ok<NASGU>
    end
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', ['scaling-evidence-', engine]);
    end
    if ~exist(opt.out, 'dir'); mkdir(opt.out); end

    load_start = loadavg();
    cfg = config();
    cfg.repeats = cfg.pauli_repeats;
    cfg.dense_repeats_used = cfg.dense_repeats;
    if ~isempty(opt.repeats)
        cfg.repeats = opt.repeats;
        cfg.dense_repeats_used = opt.repeats;
    end
    cfg.dense_max = opt.dense_max;

    names = {};
    rows = [];
    families = {};
    for f = 1:numel(cfg.families)
        for n = cfg.n_values
            if n > opt.n_max; continue; end
            [names, row] = evaluate(cfg, cfg.families{f}, n);
            rows = [rows; row]; %#ok<AGROW>
            families{end + 1} = cfg.families{f}; %#ok<AGROW>
        end
    end
    write_table(fullfile(opt.out, 'scaling_evidence.csv'), ['family', names], families, rows);
    [fnames, ffam, fquant, fvals] = fits(cfg, names, families, rows);
    write_fits(fullfile(opt.out, 'scaling_fits.csv'), fnames, ffam, fquant, fvals);
    write_environment(fullfile(opt.out, 'scaling_evidence_environment.json'), engine, load_start);
end

function cfg = config()
    % Same constants as the Python driver.
    cfg.families = {'chain', 'leakage'};
    cfg.tau = 4;
    cfg.dt = 0.25;
    cfg.q_chord = 8;
    cfg.n_values = [2:12, 14, 16, 20, 24, 28, 32, 40, 50];
    cfg.dense_gram_max = 9;
    cfg.dense_hs_max = 10;
    cfg.dense_chord_max = 9;
    cfg.pauli_repeats = 7;
    cfg.dense_repeats = 3;
    cfg.pauli_batch = 10;
    cfg.fit_pauli_min = 8;
    cfg.fit_dense_min = 6;
    cfg.times = {'pauli', 'gram_dense', 'hs_dense', 'joint_dense', 'chord', 'chord_wc'};
end

function s = label(n, qubits, letters)
    % Pauli label with letters(i) on qubit qubits(i) and I elsewhere.
    s = repmat('I', 1, n);
    s(qubits) = letters;
end

function v = u_ctrl(q, k)
    v = (1 + mod(3 * q + 5 * k, 7)) / 4;
end

function v = h_field(q)
    v = (1 + mod(q, 3)) / 4;
end

function [S, H] = family(cfg, name, n)
    % Structures S{j}{k} and nominal H{k} as Pauli sums, as Python.
    tau = cfg.tau;
    zz = arrayfun(@(q) label(n, [q, q + 1], 'ZZ'), 1:n - 1, 'UniformOutput', false);
    z = arrayfun(@(q) label(n, q, 'Z'), 1:n, 'UniformOutput', false);
    x = arrayfun(@(q) label(n, q, 'X'), 1:n, 'UniformOutput', false);
    drift = qrobustness.paulisum.pauli_sum([zz, z], [ones(1, n - 1), arrayfun(@h_field, 1:n)]);
    H = cell(1, tau);
    for k = 1:tau
        H{k} = qrobustness.paulisum.pauli_sum([drift.labels, x], ...
            [drift.coeffs, arrayfun(@(q) u_ctrl(q, k), 1:n)]);
    end
    S = {};
    if strcmp(name, 'chain')
        S{end + 1} = repmat({drift}, 1, tau);
        for q = 1:n
            S{end + 1} = arrayfun(@(k) qrobustness.paulisum.pauli_sum(x(q), u_ctrl(q, k)), ...
                1:tau, 'UniformOutput', false); %#ok<AGROW>
        end
        for q = 1:n - 1
            lab = {label(n, [q, q + 1], 'ZX')};
            S{end + 1} = arrayfun(@(k) qrobustness.paulisum.pauli_sum(lab, u_ctrl(q, k)), ...
                1:tau, 'UniformOutput', false); %#ok<AGROW>
        end
        S{end + 1} = arrayfun(@(k) qrobustness.paulisum.pauli_sum(x, arrayfun(@(q) u_ctrl(q, k), 1:n)), ...
            1:tau, 'UniformOutput', false);
    else
        for q = 1:n - 1
            S{end + 1} = repmat({qrobustness.paulisum.pauli_sum(zz(q), 1)}, 1, tau); %#ok<AGROW>
        end
        for q = 1:n
            nbrs = [q - 1, q + 1];
            nbrs = nbrs(nbrs >= 1 & nbrs <= n);
            labs = [x(q), x(nbrs)];
            S{end + 1} = arrayfun(@(k) qrobustness.paulisum.pauli_sum(labs, ...
                [u_ctrl(q, k), repmat(u_ctrl(q, k) / 4, 1, numel(nbrs))]), 1:tau, 'UniformOutput', false); %#ok<AGROW>
        end
    end
end

function [lk, pr] = formula_counts(cfg, name, n)
    % Closed-form lookups and products of interval_grams for the family.
    if strcmp(name, 'chain')
        lk = cfg.tau * (2 * n * n + 7 * n - 3);
        pr = cfg.tau * (6 * n - 2);
    else
        lk = cfg.tau * (n * (n - 1) / 2 + n * (n - 1) + 2 * (2 * n - 1) + 3 * (n - 2) * (n - 1) / 2);
        pr = cfg.tau * (7 * n - 7);
    end
end

function out = pauli_route(cfg, S, d)
    out.grams = qrobustness.paulisum.interval_grams(S);
    g = qrobustness.lengthspace.path_gauge(out.grams, cfg.dt);
    out.C = qrobustness.lengthspace.path_gauge_C(g, d);
    out.alpha = qrobustness.lengthspace.path_gauge_alpha_cs(g);
    [out.w, out.s, out.exact] = qrobustness.paulisum.separable_weights(S, cfg.dt);
end

function [out, samples] = timed(fn, repeats, batch, warm)
    % First result and per-call wall times of repeats samples.
    out = [];
    if warm; out = fn(); end
    samples = zeros(1, repeats);
    for r = 1:repeats
        t0 = tic;
        for b = 1:batch
            v = fn();
        end
        samples(r) = toc(t0) / batch;
        if r == 1 && ~warm; out = v; end
    end
end

function q = percentile(x, pc)
    % Linear interpolation between order statistics, as numpy.percentile.
    x = sort(x(:));
    pos = (numel(x) - 1) * pc / 100 + 1;
    lo = floor(pos);
    hi = min(lo + 1, numel(x));
    q = x(lo) + (pos - lo) * (x(hi) - x(lo));
end

function st = stats(samples)
    st = [median(samples), percentile(samples, 75) - percentile(samples, 25)];
end

function e = relerr(a, b)
    e = max(abs(a(:) - b(:))) / max(max(abs(b(:))), 1e-300);
end

function [names, row] = evaluate(cfg, name, n)
    [S, H] = family(cfg, name, n);
    p = numel(S);
    N = 2^n;
    tau = cfg.tau;
    q = cfg.q_chord;
    d = ones(p, 1) / sqrt(p);
    [pr, t_pauli] = timed(@() pauli_route(cfg, S, d), cfg.repeats, cfg.pauli_batch, true);
    cost = qrobustness.paulisum.gram_cost(S);
    [lk, prod_f] = formula_counts(cfg, name, n);
    if lk ~= cost.lookups || prod_f ~= cost.products
        error('run_scaling_evidence:Counts', '%s n=%d: counts disagree with the closed form.', name, n);
    end
    names = {'n', 'p', 'tau', 'q_chord', 'N', 'terms', 'gram_entries', 'lookups', 'products', ...
        'stored_pauli', 'lookups_formula', 'products_formula', 'ops_gauge', 'ops_alpha', ...
        'dense_entries', 'ops_gram_dense', 'ops_gram_dense_min', 'ops_hs_dense', ...
        'ops_joint_dense', 'ops_box_dense', 'ops_chord_dense', 'C_avg_d', 'alpha_cs', ...
        'sep_avg_d', 'sep_wc_d', 'n_exact', 'dense_gram', 'dense_hs', 'dense_chord', ...
        'gram_relerr', 'C_avg_d_relerr', 'w_relerr', 's_exact_relerr', 's_bound_ratio', ...
        'sep_wc_d_dense', 'C_wc_d_dense', 'chord_path', 'chord_a', 'chord_b', ...
        'chord_wc_path', 'chord_wc_a', 'chord_wc_b'};
    for t = 1:numel(cfg.times)
        names = [names, {['t_', cfg.times{t}, '_med'], ['t_', cfg.times{t}, '_iqr']}]; %#ok<AGROW>
    end
    row = [n, p, tau, q, N, cost.terms, cost.entries, cost.lookups, cost.products, ...
        cost.stored, lk, prod_f, tau * p * p, p^3, tau * p * N^2, ...
        tau * p * (p + 1) / 2 * N^3, tau * p * (p + 1) / 2 * N^2, tau * p * N^3, ...
        tau * N^3, tau * 2^p * N^3, tau * q * N^3, pr.C, pr.alpha, ...
        abs(d).' * pr.w(:), abs(d).' * pr.s(:), sum(pr.exact)];
    flags = [0, 0, 0];
    dense = nan(1, 13);
    times = nan(1, 2 * numel(cfg.times));
    times(1:2) = stats(t_pauli);
    reps = cfg.dense_repeats_used;
    if n <= min(cfg.dense_hs_max, cfg.dense_max)
        Sm = cell(1, p);
        for j = 1:p
            Sm{j} = cellfun(@(op) qrobustness.paulisum.to_matrix(op, n), S{j}, 'UniformOutput', false);
        end
        gauge = qrobustness.worstcase.worst_case_gauge(Sm, cfg.dt);
        [speeds, t] = timed(@() dense_speeds(cfg, Sm), reps, 1, false);
        times(5:6) = stats(t);
        [Cwc, t] = timed(@() qrobustness.worstcase.worst_case_gauge_C(gauge, d), reps, 1, false);
        times(7:8) = stats(t);
        w_dense = zeros(1, p);
        for j = 1:p
            for k = 1:tau
                w_dense(j) = w_dense(j) + cfg.dt * norm(qrobustness.traceless(Sm{j}{k}), 'fro') / sqrt(N);
            end
        end
        dense(3) = relerr(pr.w, w_dense);
        ex = logical(pr.exact);
        if any(ex); dense(4) = relerr(pr.s(ex), speeds(ex)); end
        if any(~ex); dense(5) = max(pr.s(~ex) ./ speeds(~ex)); end
        dense(6) = abs(d).' * speeds(:);
        dense(7) = Cwc;
        flags(2) = 1;
        if n <= min(cfg.dense_gram_max, cfg.dense_max)
            [gd, t] = timed(@() qrobustness.lengthspace.interval_grams(Sm, true, true), reps, 1, false);
            times(3:4) = stats(t);
            e = 0;
            for k = 1:tau
                e = max(e, relerr(pr.grams{k}, gd{k}));
            end
            dense(1) = e;
            dense(2) = relerr(pr.C, qrobustness.lengthspace.path_gauge_C( ...
                qrobustness.lengthspace.path_gauge(gd, cfg.dt), d));
            flags(1) = 1;
        end
        if n <= min(cfg.dense_chord_max, cfg.dense_max)
            Hm = cellfun(@(op) qrobustness.paulisum.to_matrix(op, n), H, 'UniformOutput', false);
            [ch, t] = timed(@() qrobustness.lengthspace.chord_ray_coefficients(Hm, Sm, cfg.dt, d, q), reps, 1, false);
            times(9:10) = stats(t);
            [cw, t] = timed(@() qrobustness.worstcase.worst_case_ray_coefficients(Hm, Sm, cfg.dt, d, q), reps, 1, false);
            times(11:12) = stats(t);
            dense(8:13) = [ch.path, ch.a, ch.b, cw.path, cw.a, cw.b];
            flags(3) = 1;
        end
    end
    row = [row, flags, dense, times];
    fprintf('%s n=%d p=%d C_avg=%.6g sep_wc=%.6g dense=[%d %d %d] t_pauli=%.3gs\n', ...
        name, n, p, pr.C, row(25), flags, times(1));
end

function s = dense_speeds(cfg, Sm)
    % Exact separable half-spread weights sum_k dt ||H_j^(k)||_c.
    s = zeros(1, numel(Sm));
    for j = 1:numel(Sm)
        for k = 1:numel(Sm{j})
            s(j) = s(j) + cfg.dt * qrobustness.states.half_spread(Sm{j}{k});
        end
    end
end

function [names, fam, quant, vals] = fits(cfg, cols, families, rows)
    % Least-squares exponents: counts and Pauli time vs log n; dense times
    % as log2 vs n.
    names = {'family', 'quantity', 'model', 'n_min', 'n_max', 'exponent', 't_exponent'};
    fam = {};
    quant = {};
    vals = zeros(0, 4);
    col = @(c) find(strcmp(cols, c));
    nn = rows(:, col('n'));
    for f = 1:numel(cfg.families)
        in = strcmp(families, cfg.families{f}).';
        big = in & nn >= cfg.fit_pauli_min;
        if nnz(big) >= 2
            ln = log(nn(big));
            for qn = {'lookups', 'products', 'stored_pauli', 'gram_entries'}
                c = polyfit(ln, log(rows(big, col(qn{1}))), 1);
                fam{end + 1} = cfg.families{f}; %#ok<AGROW>
                quant{end + 1} = [qn{1}, ',power']; %#ok<AGROW>
                vals(end + 1, :) = [min(nn(big)), max(nn(big)), c(1), NaN]; %#ok<AGROW>
            end
            c = polyfit(ln, log(rows(big, col('t_pauli_med'))), 1);
            fam{end + 1} = cfg.families{f}; %#ok<AGROW>
            quant{end + 1} = 't_pauli_med,power'; %#ok<AGROW>
            vals(end + 1, :) = [min(nn(big)), max(nn(big)), NaN, c(1)]; %#ok<AGROW>
        end
        for t = 2:numel(cfg.times)
            name = ['t_', cfg.times{t}, '_med'];
            v = rows(:, col(name));
            pts = in & nn >= cfg.fit_dense_min & isfinite(v);
            if nnz(pts) < 2; continue; end
            c = polyfit(nn(pts), log2(v(pts)), 1);
            fam{end + 1} = cfg.families{f}; %#ok<AGROW>
            quant{end + 1} = [name, ',exp2']; %#ok<AGROW>
            vals(end + 1, :) = [min(nn(pts)), max(nn(pts)), NaN, c(1)]; %#ok<AGROW>
        end
    end
end

function write_table(path, headers, families, values)
    % CSV with a text first column, LF line ends and 16 significant digits.
    fid = fopen(path, 'w');
    cleaner = onCleanup(@() fclose(fid));
    fprintf(fid, '%s\n', strjoin(headers, ','));
    fmt = [repmat('%.16g,', 1, size(values, 2) - 1), '%.16g\n'];
    for r = 1:size(values, 1)
        fprintf(fid, '%s,', families{r});
        fprintf(fid, fmt, values(r, :));
    end
    fprintf('Wrote %s\n', path);
end

function write_fits(path, headers, fam, quant, vals)
    fid = fopen(path, 'w');
    cleaner = onCleanup(@() fclose(fid));
    fprintf(fid, '%s\n', strjoin(headers, ','));
    for r = 1:size(vals, 1)
        fprintf(fid, '%s,%s,%.16g,%.16g,%.16g,%.16g\n', fam{r}, quant{r}, vals(r, :));
    end
    fprintf('Wrote %s\n', path);
end

function v = loadavg()
    % 1, 5 and 15 minute load averages from /proc/loadavg (NaN if unreadable).
    v = nan(1, 3);
    fid = fopen('/proc/loadavg', 'r');
    if fid >= 0
        v = fscanf(fid, '%f', 3).';
        fclose(fid);
    end
end

function write_environment(path, engine, load_start)
    % Engine, version, CPU and thread settings of the timing run.
    cpu = 'unknown';
    fid = fopen('/proc/cpuinfo', 'r');
    if fid >= 0
        line = fgetl(fid);
        while ischar(line)
            if strncmp(line, 'model name', 10)
                cpu = strtrim(line(strfind(line, ':') + 1:end));
                break
            end
            line = fgetl(fid);
        end
        fclose(fid);
    end
    keys = {'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'};
    threads = cell(1, numel(keys));
    for k = 1:numel(keys)
        v = getenv(keys{k});
        if isempty(v); v = 'unset'; end
        threads{k} = sprintf('  "%s": "%s"', keys{k}, v);
    end
    if strcmp(engine, 'matlab')
        threads{end + 1} = sprintf('  "maxNumCompThreads": "%d"', maxNumCompThreads());
    end
    fid = fopen(path, 'w');
    cleaner = onCleanup(@() fclose(fid));
    fprintf(fid, '{\n "engine": "%s",\n "version": "%s",\n "cpu": "%s",\n "platform": "%s",\n', ...
        engine, escape(version()), escape(cpu), escape(computer()));
    fprintf(fid, ' "threads": {\n%s\n },\n', strjoin(threads, sprintf(',\n')));
    fprintf(fid, ' "timing": "serial, one process; absolute times are specific to this machine",\n');
    fprintf(fid, ' "loadavg_start": [%g, %g, %g],\n "loadavg_end": [%g, %g, %g]\n}\n', load_start, loadavg());
    fprintf('Wrote %s\n', path);
end

function s = escape(s)
    s = strrep(strrep(s, '\', '\\'), '"', '\"');
end
