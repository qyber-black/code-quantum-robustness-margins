% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function test_peer_functions()
%TEST_PEER_FUNCTIONS Last library peers match the Python reference values.
%   Values from python/tests/test_peer_functions_reference.py.
%   Covered: kosut.gram_model, dual_model; lindblad frechet_derivative,
%   choi_roundtrip_exact, coherence times, open_structure_constants,
%   make_open_fidelity_fn, diamond_norm_free;
%   multiparam.make_multiparam_fidelity_fn; safe_union, safe_union_add,
%   safe_union_contains, joint_gauge_contains, angular_gauge_contains,
%   berberich.circuit_trajectory_certifies; pack_controls, unpack_controls;
%   alias timevarying.tv_bracket; save_fig.
%   eig/expm values: 1e-12 relative; entries of order 1e-2: 1e-14 absolute.
%   open_structure_constants: 1e-7 relative, the solver-free diamond-norm
%   agreement across engines.

    rtol = 1e-12;
    X = [0, 1; 1, 0];
    Y = [0, -1i; 1i, 0];
    Z = diag([1, -1]);
    SM = [0, 1; 0, 0];
    u = [0.3, -0.7, 1.2, 0.5];
    dt = 0.3;
    H = cell(1, 4);
    dH = cell(1, 4);
    for k = 1:4
        H{k} = 1.1 * X + u(k) * Z;
        dH{k} = u(k) * X + 0.1 * eye(2) + 0.4 * Z;
    end

    % kosut.gram_model, qubit and qutrit
    g = qrobustness.kosut.gram_model(H, dH, dt);
    assert(g.q == 8 && g.N == 2, 'gram_model q, N');
    close_rel(g.h, 0.0375, 1e-15, 'gram h');
    close_rel(g.s_b, 944.800617010959, rtol, 'gram s_b');
    close_rel(g.corr, 0.034466879211289075, rtol, 'gram corr');
    close_rel(g.value(0), 0.787965182743786, rtol, 'gram value(0)');
    close_rel(g.value(0.37), 0.9579651827437862, rtol, 'gram value(0.37)');
    assert(qrobustness.kosut.trajectory_gram_bound(H, dH, dt) == g.value(0), ...
        'trajectory_gram_bound is gram_model value(0)');
    A = [1, 0.2, 0; 0.2, -0.5, 0.3i; 0, -0.3i, 0.1];
    B = [0, 1, 0; 1, 0, 1; 0, 1, 0];
    C = diag([0.5, 0.2, -0.4]);
    H3 = cell(1, 4);
    dH3 = cell(1, 4);
    for k = 1:4
        H3{k} = A + u(k) * B;
        dH3{k} = C + u(k) * B;
    end
    g3 = qrobustness.kosut.gram_model(H3, dH3, dt, 4);
    assert(g3.N == 3, 'gram_model N');
    close_rel(g3.s_b, 453.06805822912463, rtol, 'gram3 s_b');
    close_rel(g3.value(0), 1.2165299646766157, rtol, 'gram3 value(0)');
    close_rel(g3.value(-0.2), 1.3951431370438985, rtol, 'gram3 value(-0.2)');

    % kosut.dual_model
    d = qrobustness.kosut.dual_model(H, dH, dt);
    close_rel(d.lo, 0.679055615442562, rtol, 'dual lo');
    close_rel(d.cos_rho, 0.9997558295653994, 1e-15, 'dual cos_rho');
    close_rel(d.value(0), 0.7792214612419435, rtol, 'dual value(0)');
    close_rel(d.value(0.37), 0.9492214612419435, rtol, 'dual value(0.37)');
    [lo, hi] = qrobustness.kosut.trajectory_dual_bound(H, dH, dt);
    assert(lo == d.lo && hi == d.value(0), 'trajectory_dual_bound is dual_model');

    % lindblad.frechet_derivative and choi_roundtrip_exact
    G = qrobustness.lindblad.generator(0.5 * Z + 0.2 * X, {SM}, 0.3);
    E = qrobustness.lindblad.dissipator(Z);
    D = qrobustness.lindblad.frechet_derivative(G, E, 0.7);
    close_rel(norm(D, 'fro'), 1.7763541329012789, rtol, 'frechet norm');
    assert(abs(real(D(1, 4)) + 0.006783602143033485) < 1e-14, 'frechet D(1,4)');
    assert(abs(real(D(2, 3)) + 0.015177536281963137) < 1e-14, 'frechet D(2,3)');
    assert(abs(imag(D(1, 4))) < 1e-15 && abs(imag(D(2, 3))) < 1e-15, 'frechet imag');
    h = 1e-6;
    fd = (qrobustness.lindblad.channel({G + h * E}, 0.7) ...
        - qrobustness.lindblad.channel({G - h * E}, 0.7)) / (2 * h);
    assert(max(abs(fd(:) - D(:))) < 1e-8, 'frechet against a central difference');
    assert(qrobustness.lindblad.choi_roundtrip_exact(qrobustness.lindblad.channel({G}, 0.7)), ...
        'choi round trip');

    % coherence times
    assert(qrobustness.lindblad.relaxation_time(0.25) == 4, 'T1');
    assert(isinf(qrobustness.lindblad.relaxation_time(0)), 'T1 of a zero rate');
    assert(qrobustness.lindblad.dephasing_time(0.25) == 2, 'T_phi');
    assert(isinf(qrobustness.lindblad.dephasing_time(0)), 'T_phi of a zero rate');
    close_rel(qrobustness.lindblad.coherence_time(0.1, 0.2), 10 / 3, 1e-15, 'T2');
    assert(isinf(qrobustness.lindblad.coherence_time(0)), 'T2 of zero rates');
    [gz, gm] = qrobustness.lindblad.rates_from_times(4, 6);
    close_rel(gz, 0.02083333333333333, 1e-15, 'gamma_z');
    assert(gm == 0.25, 'gamma_minus');
    [gz, gm] = qrobustness.lindblad.rates_from_times(Inf, Inf);
    assert(gz == 0 && gm == 0, 'rates of infinite times');
    [gz, gm] = qrobustness.lindblad.rates_from_times(4, 8);
    assert(gz == 0 && gm == 0.25, 'rates at T2 = 2 T1');
    assert_error(@() qrobustness.lindblad.relaxation_time(-1), 'qrobustness:lindblad:Rate', 'negative rate');
    assert_error(@() qrobustness.lindblad.dephasing_time(-1), 'qrobustness:lindblad:Rate', 'negative rate');
    assert_error(@() qrobustness.lindblad.coherence_time(0.1, -0.1), 'qrobustness:lindblad:Rate', 'negative rate');
    assert_error(@() qrobustness.lindblad.rates_from_times(0, 1), 'qrobustness:lindblad:Times', 'zero T1');
    assert_error(@() qrobustness.lindblad.rates_from_times(1, 2.5), 'qrobustness:lindblad:Times', 'T2 > 2 T1');

    % lindblad.open_structure_constants (solver-free) and diamond_norm_free
    Gd = qrobustness.lindblad.dissipator(Z);
    Ga = qrobustness.lindblad.dissipator(SM);
    [L, diags] = qrobustness.lindblad.open_structure_constants({{Gd, Gd}, {Ga, Ga}}, [0.2, 0.3]);
    assert(numel(diags) == 2 && numel(diags{1}) == 2, 'open_structure_constants diags');
    close_rel(L(1), 0.5000000000349275, 1e-7, 'L dephasing');
    close_rel(L(2), 0.5000000000479854, 1e-7, 'L damping');
    assert(all(L >= 0.5), 'L is an upper bound');
    r = qrobustness.lindblad.diamond_norm_free(Gd);
    assert(r.value == diags{1}{1}.value, 'diamond_norm_free is diamond_norm');
    assert_error(@() qrobustness.lindblad.open_structure_constants({{Gd, Gd}}, [0.1, 0.2, 0.3]), ...
        'qrobustness:lindblad:Dt', 'dt of the wrong length');

    % lindblad.make_open_fidelity_fn
    Hs = cell(1, 3);
    for k = 1:3
        Hs{k} = 0.5 * Z + 0.2 * X + 0.3 * (k - 1) * X;
    end
    build = @(mu) cellfun(@(Hk) qrobustness.lindblad.generator(Hk, {SM, Z}, [mu(1), mu(2)]), ...
        Hs, 'UniformOutput', false);
    fn = qrobustness.lindblad.make_open_fidelity_fn(build, 0.4, eye(2));
    close_rel(fn([0.1, 0.05]), 0.4130789031417833, rtol, 'open fidelity, identity target');
    fn = qrobustness.lindblad.make_open_fidelity_fn(build, 0.4, qrobustness.propagator(Hs, 0.4));
    close_rel(fn([0.1; 0.05]), 0.8892883197785043, rtol, 'open fidelity');
    assert(abs(fn([0, 0]) - 1) < 1e-14, 'open fidelity at zero rates');

    % multiparam.make_multiparam_fidelity_fn
    u1 = [0.4, -0.3, 0.8, 0.1, -0.6];
    u2 = [-0.2, 0.5, 0.3, -0.7, 0.9];
    H0 = 0.5 * Z;
    Hn = cell(1, 5);
    for k = 1:5
        Hn{k} = H0 + u1(k) * X + u2(k) * Y;
    end
    Uf = qrobustness.propagator(Hn, 0.25);
    fn = qrobustness.multiparam.make_multiparam_fidelity_fn(H0, X, Y, u1, u2, Uf, 0.25);
    close_rel(fn([0.01, -0.02, 0.03]), 0.9999693877432794, rtol, 'multiparam fidelity');
    assert(abs(fn([0, 0, 0]) - 1) < 1e-14, 'multiparam fidelity at mu = 0');
    fn = qrobustness.multiparam.make_multiparam_fidelity_fn(H0, X, Y, u1, u2, Uf, 0.25, {'H2', 'H0'});
    close_rel(fn([0.05, -0.04]), 0.9996930671755402, rtol, 'multiparam fidelity, two structures');

    % membership just inside and outside the certified boundaries
    lists = {{Z, Z, Z, Z}, cellfun(@(a) a * X, num2cell(u), 'UniformOutput', false)};
    dv = [0.6; 0.8];
    g = qrobustness.multiparam.joint_gauge(lists, dt);
    r = 5e-4 / qrobustness.multiparam.joint_gauge_L_dir(g, dv, 0.999, 2);
    close_rel(r, 0.011227577639955997, rtol, 'joint gauge radius');
    assert(qrobustness.multiparam.joint_gauge_contains(g, 0.99 * r * dv, 5e-4, 0.999, 2), 'joint gauge inside');
    assert(~qrobustness.multiparam.joint_gauge_contains(g, 1.01 * r * dv, 5e-4, 0.999, 2), 'joint gauge outside');
    g = qrobustness.multiparam.angular_gauge(lists, dt);
    r = qrobustness.multiparam.angular_gauge_boundary_radius(g, dv, 0.9999, 0.999);
    close_rel(r, 0.030704369424754557, rtol, 'angular gauge radius');
    assert(qrobustness.multiparam.angular_gauge_contains(g, 0.99 * r * dv, 0.9999, 0.999), 'angular gauge inside');
    assert(~qrobustness.multiparam.angular_gauge_contains(g, 1.01 * r * dv, 0.9999, 0.999), 'angular gauge outside');
    tr = qrobustness.berberich.circuit_trajectory_coefficients(H, lists{2}, dt);
    m = qrobustness.berberich.circuit_trajectory_margin(tr, 0.04, 'spectral');
    close_rel(m, 0.04977396577447493, rtol, 'trajectory circuit margin');
    assert(qrobustness.berberich.circuit_trajectory_certifies(tr, 0.99 * m, 0.04, 'spectral'), 'certified inside');
    assert(~qrobustness.berberich.circuit_trajectory_certifies(tr, 1.01 * m, 0.04, 'spectral'), 'not certified outside');
    S = qrobustness.multiparam.safe_union([0.5, 0.2]);
    S = qrobustness.multiparam.safe_union_add(S, [0; 0], 0.9995, 0.999, 'a');
    S = qrobustness.multiparam.safe_union_add(S, [0.01; 0], 0.9999, 0.999, 'b');
    assert(qrobustness.multiparam.safe_union_contains(S, [0.0005, 0]), 'union contains');
    assert(qrobustness.multiparam.safe_union_contains(S, [0.011, 0]), 'union contains second');
    assert(~qrobustness.multiparam.safe_union_contains(S, [0.002, 0]), 'union excludes');
    assert(isequal(S.provenance, {'a', 'b'}), 'union provenance');

    % pack_controls, unpack_controls
    x = qrobustness.pack_controls([1, 2, 3], [4, 5, 6]);
    assert(isequal(x, [1; 4; 2; 5; 3; 6]), 'pack_controls');
    [a, b] = qrobustness.unpack_controls(0:5, 3);
    assert(isequal(a, [0, 2, 4]) && isequal(b, [1, 3, 5]), 'unpack_controls');
    assert_error(@() qrobustness.pack_controls([1, 2], 1), 'qrobustness:pack_controls:Length', 'unequal lengths');

    % timevarying.tv_bracket is adversarial_upper_bound
    Ht = H(1:3);
    dHt = {Z, Z, Z};
    Uft = qrobustness.propagator(Ht, dt);
    opts = {'seed', 3, 'n_starts', 2, 'maxiter', 30};
    br1 = qrobustness.timevarying.tv_bracket(Ht, dHt, dt, Uft, 0.999, 0.01, 0.5, opts{:});
    br2 = qrobustness.timevarying.adversarial_upper_bound(Ht, dHt, dt, Uft, 0.999, 0.01, 0.5, opts{:});
    assert(isequaln(br1, br2), 'tv_bracket is adversarial_upper_bound');

    % save_fig writes the file and creates its directory
    folder = tempname();
    path = fullfile(folder, 'sub', 'fig.png');
    fig = figure('Visible', 'off');
    plot(1:3, [1, 4, 9]);
    qrobustness.save_fig(fig, path, 72);
    close(fig);
    assert(exist(path, 'file') == 2, 'save_fig wrote no file');
    delete(path);
    rmdir(folder, 's');
end

function close_rel(got, want, rtol, what)
%CLOSE_REL Assert |got - want| <= rtol |want|.
    assert(abs(got - want) <= rtol * abs(want), '%s: got %.17g, want %.17g', what, got, want);
end
