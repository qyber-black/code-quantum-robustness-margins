function results = run_all_tests()
%RUN_ALL_TESTS Run every MATLAB unit test for +qrobustness.
%   All tests run; failures reported together, then raised.
%   Returns passed, failed and total.

    this_dir = fileparts(mfilename('fullpath'));
    root_dir = fileparts(fileparts(this_dir));
    addpath(fullfile(root_dir, 'matlab'));

    tests = {
        @test_propagator_fidelity
        @test_lipschitz_structure
        @test_perfect_fidelity_zeta
        @test_iterative_margin_synthetic
        @test_margin_solvers_selectable
        @test_margin_refinement
        @test_threshold_error
        @test_load_case_study_smoke
        @test_compat_csv
        @test_compat_graphics
        @test_plotting
        @test_iterative_margin_case_study
        @test_optimize_controller
        @test_dU_dmu_exact
        @test_error_control
        @test_kosut_bound
        @test_berberich
        @test_traceless_and_status
        @test_lengthspace
        @test_lindblad
        @test_multiparam
        @test_timevarying
        @test_states
        @test_openstates
        @test_evaluation_band
        @test_plot_ranges
        @test_sensitivity_and_input
        @test_worst_case
        @test_adversary
        @test_paulisum
        @test_nprandom
        @test_lbfgsb
        @test_verify
        @test_synthesis
        @test_peer_functions
    };

    n = numel(tests);
    passed = 0;
    failures = {};
    for k = 1:n
        name = func2str(tests{k});
        try
            tests{k}();
            fprintf('PASS  %s\n', name);
            passed = passed + 1;
        catch ME
            fprintf('FAIL  %s\n  %s\n', name, ME.message);
            failures{end + 1} = sprintf('%s: %s', name, ME.message); %#ok<AGROW>
        end
    end

    failed = numel(failures);
    fprintf('\n%d passed, %d failed of %d tests\n', passed, failed, n);
    if failed > 0
        fprintf('\nFailed:\n');
        for k = 1:failed
            fprintf('  %s\n', failures{k});
        end
    end
    results = struct('passed', passed, 'failed', failed, 'total', n);
    if failed > 0
        error('qrobustness:test:Failures', '%d of %d tests failed', failed, n);
    end
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
