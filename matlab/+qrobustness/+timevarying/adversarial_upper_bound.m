% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function br = adversarial_upper_bound(H_list, Hhat_list, dt, Uf, FT, r0, m_hi, varargin)
%ADVERSARIAL_UPPER_BOUND Bracket the trajectory margin M_tv by bisection on the adversary's budget.
%   H_list, Hhat_list - cell arrays of tau interval Hamiltonians and structures
%   dt                - interval length
%   Uf                - target unitary
%   FT                - fidelity threshold F_T
%   r0                - certified lower end (r_0 or r_FS)
%   m_hi              - search ceiling (heuristic, not a bound)
%
%   Name-value options:
%     'rel_tol'                       - stop when (hi - lo)/hi <= rel_tol (default 1e-2)
%     'seed', 'n_starts', 'starts', 'maxiter' - passed to
%                                       qrobustness.timevarying.adversarial_fidelity
%                                       (defaults 0, 4, 'legacy', 200)
%
%   br - r0, m_adv (budget of a violating trajectory, else ceiling
%        m_hi), F_at_adv, n_evals, delta_adv (violating trajectory, []
%        when none)
%
%   Peer of python/src/qrobustness/timevarying.py:adversarial_upper_bound.

    p = inputParser;
    addParameter(p, 'rel_tol', 1e-2);
    addParameter(p, 'seed', 0);
    addParameter(p, 'n_starts', 4);
    addParameter(p, 'starts', 'legacy');
    addParameter(p, 'maxiter', 200);
    parse(p, varargin{:});
    opt = p.Results;
    adv = {'n_starts', opt.n_starts, 'seed', opt.seed, 'maxiter', opt.maxiter, ...
           'starts', opt.starts};

    lo = r0;
    hi = m_hi;
    [F_hi, d_hi, nfev] = qrobustness.timevarying.adversarial_fidelity( ...
        H_list, Hhat_list, dt, Uf, hi, adv{:});
    if F_hi >= FT
        br = struct('r0', r0, 'm_adv', hi, 'F_at_adv', F_hi, 'n_evals', nfev, ...
                    'delta_adv', []);
        return
    end
    F_at = F_hi;
    d_at = d_hi;
    while (hi - lo) / max(hi, 1e-300) > opt.rel_tol
        mid = 0.5 * (lo + hi);
        [F_mid, d_mid, n_mid] = qrobustness.timevarying.adversarial_fidelity( ...
            H_list, Hhat_list, dt, Uf, mid, adv{:});
        nfev = nfev + n_mid;
        if F_mid < FT
            % hi moves only to a budget with an exhibited violation.
            hi = mid;
            F_at = F_mid;
            d_at = d_mid;
        else
            lo = mid;
        end
    end
    br = struct('r0', r0, 'm_adv', hi, 'F_at_adv', F_at, 'n_evals', nfev, ...
                'delta_adv', d_at);
end
