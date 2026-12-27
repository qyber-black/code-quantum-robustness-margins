% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function run_slice_scan(varargin)
%RUN_SLICE_SCAN Fidelity scan of the (mu_1, mu_2) control-structure plane.
%   Writes slice_ctrl<i>_<FT>.npz for one main-ensemble controller: gate
%   fidelity on a grid of the (H1, H2) plane (mu_0 = 0); on 257 in-plane
%   directions, boundary radii of the C_joint gauge and C^stat_FS angular
%   regions. Grid half-width is 'span' times the larger of the H1 and H2
%   axis margins from multiparam_<FT>.csv in 'out', so
%   run_multiparameter_case_study must run first.
%   Arrays (mu1, mu2, F, L, fid, FT, theta, r_joint, r_angular), shapes
%   and values as Python numpy.savez.
%
%   Name-value options:
%     'root'       - repository root (default: detected)
%     'out'        - output directory (default results/multiparameter-margin-<engine>)
%     'FT'         - threshold F_T (default 0.999)
%     'controller' - 1-based controller (default 1)
%     'n'          - grid points per axis (default 121)
%     'span'       - half-width in units of the larger axis margin (default 2.5)
%
%   Peer of scripts/run_slice_scan.py.

    p = inputParser;
    addParameter(p, 'root', '');
    addParameter(p, 'out', '');
    addParameter(p, 'FT', 0.999);
    addParameter(p, 'controller', 1);
    addParameter(p, 'n', 121);
    addParameter(p, 'span', 2.5);
    parse(p, varargin{:});
    opt = p.Results;
    for name = {'FT', 'controller', 'n', 'span'}
        if ischar(opt.(name{1})); opt.(name{1}) = str2double(opt.(name{1})); end
    end
    ft = opt.FT;
    n_theta = 257;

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
    c = controllers{opt.controller};
    tau = c.tau;
    dt = c.tf / tau;
    specs = {{'drift', problem.H0}, {'control', problem.H1, c.u1}, ...
             {'control', problem.H2, c.u2}};
    [~, L] = qrobustness.multiparam.structure_constants(specs, dt, tau, ft, problem.dim);
    dH1 = cell(1, tau);
    dH2 = cell(1, tau);
    H_list = cell(1, tau);
    for k = 1:tau
        dH1{k} = c.u1(k) * problem.H1;
        dH2{k} = c.u2(k) * problem.H2;
        H_list{k} = problem.H0 + c.u1(k) * problem.H1 + c.u2(k) * problem.H2;
    end

    mp_path = fullfile(opt.out, sprintf('multiparam_%g.csv', ft));
    if ~exist(mp_path, 'file')
        error('qrobustness:examples:missing', ...
            'missing %s; run run_multiparameter_case_study with FT %g first', mp_path, ft);
    end
    [~, cols] = qrobustness.compat.read_table_csv(mp_path);
    M = @(name) value_at(cols(name), opt.controller);
    half = opt.span * max(min(M('M_+e1'), M('M_-e1')), min(M('M_+e2'), M('M_-e2')));
    ax = np_linspace(-half, half, opt.n);
    F = zeros(opt.n);
    for i = 1:opt.n
        for j = 1:opt.n
            Hp = cell(1, tau);
            for k = 1:tau
                Hp{k} = H_list{k} + ax(i) * dH1{k} + ax(j) * dH2{k};
            end
            F(i, j) = qrobustness.gate_fidelity(qrobustness.propagator(Hp, dt), problem.Uf);
        end
        fprintf('row %d/%d\n', i, opt.n);
    end

    % In-plane boundary radii of the joint gauge and the angular gauge.
    dHs = {repmat({problem.H0}, 1, tau), dH1, dH2};
    G = qrobustness.multiparam.joint_gauge(dHs, dt);
    AG = qrobustness.multiparam.angular_gauge(dHs, dt);
    surplus = c.fid - ft;
    ang_budget = qrobustness.multiparam.angular_gauge_budget(c.fid, ft);
    thetas = np_linspace(0, 2 * pi, n_theta);
    r_joint = zeros(1, n_theta);
    r_ang = zeros(1, n_theta);
    for t = 1:n_theta
        d = [0; cos(thetas(t)); sin(thetas(t))];
        Lg = qrobustness.lipschitz_constant(ft, problem.dim, qrobustness.lengthspace.path_gauge_C(G, d));
        r_joint(t) = Inf;
        if Lg > 0; r_joint(t) = surplus / Lg; end
        Ca = qrobustness.lengthspace.path_gauge_C(AG, d);
        r_ang(t) = Inf;
        if Ca > 0; r_ang(t) = ang_budget / Ca; end
    end

    path = fullfile(opt.out, sprintf('slice_ctrl%d_%g.npz', opt.controller, ft));
    qrobustness.compat.write_npz(path, ...
        {'mu1', 'mu2', 'F', 'L', 'fid', 'FT', 'theta', 'r_joint', 'r_angular'}, ...
        {ax, ax, F, L(:), c.fid, ft, thetas, r_joint, r_ang});
    fprintf('Wrote %s\n', path);
end

function v = value_at(column, i)
    v = column(i);
end

function y = np_linspace(a, b, n)
    % numpy.linspace(a, b, n): (0:n-1)*step + a, end set to b.
    y = (0:(n - 1)) * ((b - a) / (n - 1)) + a;
    y(end) = b;
end
