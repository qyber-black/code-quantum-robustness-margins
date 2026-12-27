% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_dnorm_certificates(varargin)
%RUN_DNORM_CERTIFICATES Diagnostics for every certificate diamond norm.
%
%   Certified diamond norm, floating objective, verified feasibility shift
%   and upward-evaluation inflation. Families: local dephasing and
%   amplitude-damping dissipators on 1, 2 and 3 qubits (closed form 2n),
%   and coherent superoperators of main-ensemble H0, H1, H2.
%   Bound: verified solver-free qrobustness.lindblad.diamond_norm.
%   No SDP solver here: Python's default Watrous SDP has no counterpart.
%   Peer of the Python driver with --solver free.
%
%   Writes dnorm_certificates.csv, columns as Python: generator, n_qubits,
%   dim, raw, certified, gap, rel_inflation, feas_shift, status, solver,
%   closed_form, dev_closed_form (last two empty for coherent rows).
%
%   Name-value options:
%     'root'      - repository root (default: detected)
%     'out'       - output directory (default results/lindblad-margin-matlab)
%     'max_error' - nominal error filter (default 1e-4)
%     'solver'    - 'free' (only choice here)
%
%   Peer of scripts/run_dnorm_certificates.py --solver free.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'max_error', 1e-4);
    addParameter(p, 'solver', 'free');
    parse(p, varargin{:});
    opt = p.Results;
    if ~strcmp(opt.solver, 'free')
        error('qrobustness:examples:NoSolver', ...
              'solver=%s needs an SDP solver; only ''free'' is available here', opt.solver);
    end
    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        opt.out = fullfile(opt.root, 'results', 'lindblad-margin-matlab');
    end

    % FAMILY_SIZES of the Python driver.
    family_sizes = [1, 2, 3];
    families = {'dephasing', [1, 0; 0, -1]; 'amp_damping', [0, 0; 1, 0]};
    headers = {'generator', 'n_qubits', 'dim', 'raw', 'certified', 'gap', ...
        'rel_inflation', 'feas_shift', 'status', 'solver', 'closed_form', ...
        'dev_closed_form'};
    rows = cell(0, numel(headers));
    for n = family_sizes
        for f = 1:size(families, 1)
            ops = qrobustness.lindblad.local_ops(families{f, 2}, n);
            G = qrobustness.lindblad.dissipator(ops{1});
            for q = 2:numel(ops)
                G = G + qrobustness.lindblad.dissipator(ops{q});
            end
            rows(end + 1, :) = certificate_row(families{f, 1}, n, G, 2 * n); %#ok<AGROW>
            print_row(rows(end, :));
        end
    end

    ctrl_dir = fullfile(opt.root, 'data', 'controllers', ...
        'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl_dir, 'problem9.mat'));
    names = {'H0', 'H1', 'H2'};
    for k = 1:numel(names)
        S = qrobustness.lindblad.hamiltonian_superop(problem.(names{k}));
        rows(end + 1, :) = certificate_row(['coherent_' names{k}], ...
            problem.n_qubits, S, []); %#ok<AGROW>
        print_row(rows(end, :));
    end

    path = fullfile(opt.out, 'dnorm_certificates.csv');
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
end

function row = certificate_row(name, n_qubits, S, closed_form)
    % One certified norm and the numbers that describe it; closed_form [] for none.
    d = qrobustness.lindblad.diamond_norm(S);
    if isempty(closed_form)
        dev = [];
    else
        dev = abs(d.value_certified - closed_form);
    end
    row = {name, n_qubits, size(S, 1), d.raw, d.value_certified, d.gap, ...
        d.gap / d.raw, d.feas_shift, d.status, d.solver, closed_form, dev};
end

function print_row(row)
    % One progress line per certified norm.
    fprintf('%13s n=%d  certified=%.9f  rel_inflation=%.3e  shift=%.3e  (%s)\n', ...
        row{1}, row{2}, row{5}, row{7}, row{8}, row{9});
end
