% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +TIMEVARYING  Certified margins for time-varying structured uncertainty.
%   Lipschitz radius r_0 and Choi-Fubini-Study radius r_FS certify every
%   measurable trajectory. Iterated margin M certifies constant
%   perturbations only. The m_adv search runs L-BFGS-B
%   (qrobustness.lbfgsb) from NumPy seeded starts (qrobustness.nprandom).
%
%   Functions
%     uniform_margin   - Lipschitz radius r_0
%     fs_margin        - Fubini-Study radius r_FS
%     fs_margin_joint  - Choi-speed certificate for a joint box
%     toggling_frame_integral - toggling-frame integral of a structure
%
%   Adversarial search (heuristic upper witnesses)
%     tv_fidelity_and_gradient - fidelity and exact gradient of a trajectory
%     adversarial_fidelity     - multi-start L-BFGS-B minimum of the fidelity
%     adversarial_upper_bound  - bisection on the budget for m_adv
%     tv_bracket               - alias of adversarial_upper_bound (the Python name)
%
%   Sensitivity-aware bound for a box of trajectories
%     chord_box        - A_tv, B_tv and the path gauge
%     chord_box_bound  - min(path, A + B) on the Choi angle
%     chord_box_radius - largest certified scaling of the box
%     traceless_hermitian_basis - orthonormal basis for the dual grid
%
%   Peer of python/src/qrobustness/timevarying.py.
