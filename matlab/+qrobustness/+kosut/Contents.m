% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +KOSUT  Kosut-Lidar-Rabitz time-bandwidth bound (arXiv:2507.01215, Theorem 1).
%   Closed-system scalar model H_unc = delta \hat H: rates w_unc, w_avg,
%   w_dev, fidelity lower bound F_lb, and margin M^K (constant delta) or
%   M^K_tv (trajectories |delta(t)| <= m), with angular absorption of the
%   nominal error. M^K certifies constant delta only; use uncertainty
%   'trajectory' for a sup-norm time-varying margin.
%
%   Functions
%     uncertainty_rates        - per-unit rates w_unc, w_avg, w_dev and T
%     time_bandwidth           - T*Omega_bnd at a given delta
%     fidelity_bound           - F_lb from T*Omega_bnd
%     fidelity_bound_at        - F_lb at a given delta
%     effective_threshold      - achieved-gate threshold implied by F_T
%     threshold_time_bandwidth - T*Omega_bnd where F_lb equals the threshold
%     select_rates             - (w_avg, w_dev) for an uncertainty class
%     margin                   - implied margin M^K or M^K_tv
%     t_omega_max              - largest T*Omega_bnd with F_lb > 0
%     spectral_centre          - spectral centre of a structure
%     centre_structures        - structures shifted to a centred spectrum
%     trajectory_gram_bound    - Gram bound on trajectory Omega_avg
%     trajectory_dual_bound    - qubit dual-grid bracket on trajectory Omega_avg
%     gram_model               - Gram-bound data, evaluable at a shift
%     dual_model               - qubit dual-grid data, evaluable at a shift
%     time_averaged_structure  - closed-form time average <Htil>
%     shift_model              - Kosut measures versus a constant shift
%     shift_model_margin       - margin of a shift model at a shift
%     maximise_scalar          - grid and golden-section maximiser
%     choose_shift             - margin-maximising constant shift
%     shifted_rates            - rates at the margin-maximising shift
%     klr_radius_fn            - KLR safe radius recomputed at each ray centre
%     margin_value             - M^K from the rates and T*Omega_bnd
%     margin_upper             - upper end of M^K_tv at the rates' shift
%     trajectory_pieces        - interaction-picture data on pieces
%     trajectory_forms         - piece integrals and midpoints of <w|A(t)|w>
%     trajectory_x_matrix      - averaged structure of a sign pattern
%     trajectory_mid_matrices  - A(t) at piece midpoints of one interval
%     trajectory_ascent        - ascent over unit vectors and sign patterns
%     trajectory_starts        - deterministic ascent starts
%     trajectory_reference_vectors - fixed unit vectors for projection
%     trajectory_extreme_vectors - engine-independent extreme vectors
%     trajectory_best          - best ascent over the starts
%     trajectory_piece_count   - pieces per interval from the Bohr phase
%     trajectory_refined       - ascent at a shift on data-determined pieces
%     trajectory_dev_vectors   - eigenvectors of the deviation lower bound
%     trajectory_candidate     - one upper-end sign pattern and its vectors
%     trajectory_measures      - lower bounds on Omega_avg and Omega_avg^dev
%     trajectory_point         - upper bound on the trajectory radius at one shift
%     trajectory_sup           - upper bound on the trajectory radius over shifts
%     trajectory_upper_model   - upper-end model of one shift family
%     trajectory_margin_brackets - both ends of M^K_tv, per nominal error
%     trajectory_margin_bracket  - both ends of M^K_tv
%
%   Peer of python/src/qrobustness/kosut.py.
