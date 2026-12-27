% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +WORSTCASE  Certificates for the worst case over input states.
%   Other packages bound the trace amplitude |Tr(Uf' U)|/N. This package
%   bounds F_wc = min_psi |<psi| Uf' U |psi>| and theta_wc = arccos F_wc,
%   and for channels
%   F_wcch(Phi) = min_psi <psi|(Uf kron I)' (Phi kron id)(psi psi') (Uf kron I)|psi>
%   over pure states with an ancilla, threshold F_T^2. F_wcch = F_wc^2
%   for a unitary channel. The speed of theta_wc is
%   ||H||_c = (lambda_max - lambda_min)/2.
%
%   Amplitude and angle
%     worst_case_amplitude  - F_wc, distance from 0 to the eigenvalue hull
%     worst_case_angle      - theta_wc from the shortest spectral arc
%
%   Path gauge
%     worst_case_gauge      - C_wc(x) = sum_k dt_k ||sum_j x_j H_j||_c
%     worst_case_gauge_C    - gauge value C_wc(x)
%     worst_case_gauge_C_box - supremum over |delta_j| <= m_j
%     worst_case_gauge_separable - separable bound sum_j m_j sum_k dt_k ||H_j||_c
%     worst_case_gauge_budget - arccos F_T - arccos F_nu
%     worst_case_gauge_contains - membership of the certified region
%     worst_case_gauge_boundary_radius - certified radius along d
%     worst_case_gauge_alpha - upper bound on C_wc over the unit sphere
%     worst_case_gauge_inradius - certified Euclidean inradius
%     worst_case_gauge_L_dir - sqrt(1 - F_T^2) C_wc(d)
%     worst_case_gauge_lipschitz_radius - (F_nu - F_T)/L_dir(d)
%     worst_case_fs_margin  - single-structure trajectory radius
%
%   Sensitivity-aware bound
%     worst_case_ray_coefficients - path, a and b along a static ray
%     worst_case_box        - A_sep, A_gram, B and path for a trajectory box
%     worst_case_box_bound  - min(path, A + B)
%     worst_case_box_radius - largest certified scaling of the box
%     worst_case_radius_fn  - radius recomputed at each centre of a ray
%
%   Channels
%     worst_case_channel_fidelity  - F_wcch of a unitary channel, F_wc^2
%     worst_case_channel_value     - channel fidelity at an explicit input
%     worst_case_channel_witness   - floating input search (upper bound)
%     worst_case_channel_lower     - F_wc(U0)^2 - (1/2) ||Phi o U0^-1 - id||_dia
%     worst_case_rate_radius       - one-step radius (F_wcch(Phi_0) - F_T^2)/L
%     worst_case_channel_radius_fn - radius recomputed at each centre
%     worst_case_diamond_gauge     - (1/2) sum_k dt_k ||sum_j x_j K_j||_dia, or box
%     worst_case_channel_error     - upper bound on (1/2) ||Phi - Uf . Uf'||_dia
%     worst_case_channel_budget    - deprecated: sqrt(1 - F_T^2) - e(Phi_0)
%     worst_case_open_margin       - deprecated: margin on e against sqrt(1 - F_T^2)
%
%   Peer of python/src/qrobustness/worstcase.py.
