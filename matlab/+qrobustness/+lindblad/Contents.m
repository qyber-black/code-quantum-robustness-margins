% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +LINDBLAD  Open-system (Lindblad) robustness margins on the process fidelity F^pro.
%   Column-stacked superoperators, piecewise-constant channel, F^pro,
%   Choi conversions, verified diamond-norm upper bounds (solver-free
%   and closed form), L_j = 0.5 t_f ||G||_diamond, and scalar
%   open-system margins. diamond_norm is the solver-free bound; the
%   Python SDP variant is absent here.
%
%   Superoperators
%     hamiltonian_superop   - superoperator of -1i*[H, .]
%     dissipator            - Lindblad dissipator D[V] at unit rate
%     local_ops             - single-qubit operator embedded on each site
%     local_dephasing_ops   - sigma_z on each site
%     generator             - -1i*[H, .] + sum_l gamma_l D[V_l]
%     unitary_superop       - superoperator of the conjugation U . U'
%     channel               - ordered product over the intervals
%     choi_matrix           - Choi matrix, output kron input
%     superop_from_choi     - inverse of choi_matrix (exact reindexing)
%     choi_roundtrip_exact  - Choi reindexing reproduces S bit for bit
%     frechet_derivative    - d/ds expm(dt*(G + s E)) at s = 0 (block expm)
%
%   Fidelity and margins
%     process_fidelity      - F^pro = Tr(Sf' S)/N^2 against a unitary target
%     average_gate_fidelity - (N F^pro + 1)/(N + 1)
%     diamond_norm          - verified solver-free diamond-norm upper bound
%     diamond_norm_free     - the same bound under its Python name
%     hamiltonian_part      - B with S = -1i*[B, .], or [] otherwise
%     hamiltonian_dnorm     - verified lambda_max(B) - lambda_min(B) for -1i*[B, .]
%     common_rate_local_dnorm - closed form 2n, common-rate local dephasing or damping
%     rate_lipschitz        - L = 0.5 t_f dnorm, constant-rate case
%     open_structure_constants - L_j = 0.5 sum_k Delta ||G_j^(k)||_diamond
%     make_open_fidelity_fn - F^pro as a function of mu
%     open_margin           - margin for a scalar rate on [0, Inf)
%
%   Coherence times
%     relaxation_time       - T_1 = 1/gamma_-
%     dephasing_time        - T_phi = 1/(2 gamma_z)
%     coherence_time        - T_2 with 1/T_2 = 2 gamma_z + gamma_-/2
%     rates_from_times      - (gamma_z, gamma_-) from T_1, T_2
%
%   Input-specific and time-local certificates
%     input_gauge           - (1/2) int ||(G_delta - G_0)(rho_0(t))||_1 dt
%     input_radius_fn       - input-specific radius recomputed at each centre
%     integrated_negativity - Gamma = sum_l int (-gamma_l)_+ dt
%     time_local_factor     - amplification exp(2 Gamma)
%     time_local_mean_factor - log-mean amplification, at most exp(2 max)
%
%   Peer of python/src/qrobustness/lindblad.py.
