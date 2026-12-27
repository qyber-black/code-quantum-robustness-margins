% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +STATES  State-fidelity margins for pure states under structured Hamiltonian perturbations.
%   Half spread ||X||_c, state speed C^st and its joint gauge,
%   preparation speed C_prep of a gapped eigenvector, state propagation,
%   fidelity and Fubini-Study angle, angular (or Lipschitz) state
%   margin, and uniform trajectory radii.
%
%   Functions
%     half_spread                 - ||X||_c = (lambda_max - lambda_min)/2
%     state_speed                 - state speed C^st
%     state_speed_joint           - joint gauge of several structures
%     propagate_state             - piecewise-constant evolution of a state
%     state_fidelity              - |<chi|psi>|
%     fs_angle                    - Fubini-Study angle, accurate for small angles
%     state_lipschitz_constant    - sqrt(1 - F_T^2) C^st
%     state_angular_margin        - state-fidelity margin
%     trajectory_radius           - radius for time-varying perturbations
%     nondegenerate_eigenvector   - eigenvector, eigenvalue and gap
%     preparation_speed           - sigma/gap or ||dH||_c/gap on C_prep
%     gapped_preparation_radius   - gapped preparation radius
%     integrated_preparation_radius - radius from integrated gap speed
%     eigen_link_angle            - two-point bound on one link
%     preparation_chain_angle     - chained bound, no eigenvector branch
%     symmetry_sector             - symmetry eigenspace of a level
%     restrict_to_sector          - W' A W on an invariant subspace
%
%   Peer of python/src/qrobustness/states.py.
