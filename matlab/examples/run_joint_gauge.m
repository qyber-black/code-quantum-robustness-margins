% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_joint_gauge(varargin)
%RUN_JOINT_GAUGE Combined-structure gauge region against the weighted cross-polytope.
%   Writes joint_gauge_<FT>.csv: per main-ensemble controller, C_joint
%   gauge radii versus the separable cross-polytope on eight diagonals;
%   Euclidean inradii (certified, and sampled over 200 directions);
%   equal-budget trajectory box of joint r_FS versus its separable sum;
%   angular gains over the joint gauge. Columns, rows and order as Python.
%   No fidelity evaluations.
%
%   Name-value options:
%     'root' - repository root (default: detected)
%     'out'  - output directory (default results/multiparameter-margin-<engine>)
%     'FT'   - threshold F_T (default 0.999)
%
%   Sampled directions: qrobustness.multiparam.sphere_directions(3, 200, 0),
%   NumPy stream, so the sampled estimate is the same sample.
%
%   Peer of scripts/run_joint_gauge.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    parse(p, varargin{:});
    opt = p.Results;
    if ischar(opt.FT); opt.FT = str2double(opt.FT); end
    ft = opt.FT;
    n_sphere = 200;
    sphere_seed = 0;

    if isempty(opt.root)
        opt.root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    end
    addpath(fullfile(opt.root, 'matlab'));
    if isempty(opt.out)
        engine = 'matlab';
        if qrobustness.compat.is_octave(); engine = 'octave'; end
        opt.out = fullfile(opt.root, 'results', ['multiparameter-margin-' engine]);
    end
    ctrl = fullfile(opt.root, 'data', 'controllers', 'problem9_tf15_K32_quasi-newton');
    problem = qrobustness.load_problem(fullfile(ctrl, 'problem9.mat'));
    controllers = qrobustness.load_controllers(fullfile(ctrl, 'controllers.csv'), 1e-4);
    dim = problem.dim;

    diagonals = qrobustness.multiparam.diagonal_directions(3);
    sphere = qrobustness.multiparam.sphere_directions(3, n_sphere, sphere_seed);
    tags = {'H0', 'H1', 'H2'};
    headers = {'controller', 'fid', 'diag_gain_min', 'diag_gain_med', 'diag_gain_max', ...
        'inradius_gauge_est', 'inradius_gauge_cert', 'inradius_poly', ...
        'inradius_gain_est', 'inradius_gain_cert', 'traj_box_joint', 'traj_box_sep', ...
        'traj_gain', 'ang_diag_gain', 'ang_inradius_cert', 'ang_inradius_gain'};
    rows = cell(numel(controllers), numel(headers));
    for i = 1:numel(controllers)
        c = controllers{i};
        dt = c.tf / c.tau;
        dHs = cell(1, 3);
        for j = 1:3
            dHs{j} = qrobustness.dH_structure(problem.H0, problem.H1, problem.H2, ...
                c.u1, c.u2, tags{j});
        end
        G = qrobustness.multiparam.joint_gauge(dHs, dt);
        A = qrobustness.multiparam.angular_gauge(dHs, dt);
        specs = {{'drift', problem.H0}, {'control', problem.H1, c.u1}, ...
                 {'control', problem.H2, c.u2}};
        [~, L] = qrobustness.multiparam.structure_constants(specs, dt, c.tau, ft, dim);
        L = L(:);
        surplus = c.fid - ft;
        gauge_radius = @(d) qrobustness.lengthspace.margin_from(surplus, ...
            qrobustness.multiparam.joint_gauge_L_dir(G, d(:), ft, dim));

        nd = size(diagonals, 1);
        diag_gain = zeros(nd, 1);
        ang_gain = zeros(nd, 1);
        for k = 1:nd
            d = diagonals(k, :);
            sep = surplus / (abs(d) * L);
            diag_gain(k) = gauge_radius(d) / sep;
            ang_gain(k) = qrobustness.multiparam.angular_gauge_boundary_radius( ...
                A, d(:), c.fid, ft) / gauge_radius(d);
        end
        % Trajectory class: vertex Gram gauge against the separable sum for
        % the equal-budget box m (1, ..., 1).
        [ell, budget] = qrobustness.timevarying.fs_margin_joint(dHs, dt, c.fid, ft);
        s_sep = 0;
        for j = 1:3
            fsm = qrobustness.timevarying.fs_margin(dHs{j}, dt, c.fid, ft);
            s_sep = s_sep + fsm.speed;
        end
        m_joint = budget / ell(ones(3, 1));
        m_sep = budget / s_sep;

        r_gauge_est = Inf;
        r_poly = Inf;
        for k = 1:size(sphere, 1)
            d = sphere(k, :);
            r_gauge_est = min(r_gauge_est, gauge_radius(d));
            r_poly = min(r_poly, surplus / (abs(d) * L));
        end
        r_gauge_cert = qrobustness.multiparam.joint_gauge_inradius_certified(G, surplus, ft, dim);
        r_ang_cert = qrobustness.multiparam.angular_gauge_inradius_certified(A, c.fid, ft);
        rows(i, :) = {i, c.fid, min(diag_gain), median(diag_gain), max(diag_gain), ...
            r_gauge_est, r_gauge_cert, r_poly, r_gauge_est / r_poly, r_gauge_cert / r_poly, ...
            m_joint, m_sep, m_joint / m_sep, median(ang_gain), r_ang_cert, ...
            r_ang_cert / r_gauge_cert};
        fprintf('ctrl %2d/%d: diag gain %.3f  inradius gain cert %.3f (est %.3f)\n', ...
            i, numel(controllers), median(diag_gain), r_gauge_cert / r_poly, r_gauge_est / r_poly);
    end
    path = fullfile(opt.out, sprintf('joint_gauge_%g.csv', ft));
    qrobustness.compat.write_table_csv(path, headers, rows);
    fprintf('Wrote %s\n', path);
end
