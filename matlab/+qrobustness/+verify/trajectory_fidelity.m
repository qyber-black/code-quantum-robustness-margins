% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function F = trajectory_fidelity(H_list, Hhat_lists, deltas, dt, Uf)
%TRAJECTORY_FIDELITY Gate fidelity under joint trajectories delta_j on p structures.
%   H_list     - cell array of tau nominal interval Hamiltonians
%   Hhat_lists - cell array of p cell arrays of tau structures
%   deltas     - cell array of p trajectories (tau values each)
%   dt         - interval length
%   Uf         - target gate
%   F          - fidelity of prod_k exp(-i dt (H^(k) + sum_j delta_j(k) Hhat_j^(k)))
%
%   Sum accumulated in Python's order. Internal to qrobustness.verify
%   (inner F of check_lipschitz_pairs and check_tv_slope).

    tau = numel(H_list);
    p = numel(Hhat_lists);
    Hp = cell(1, tau);
    for k = 1:tau
        s = deltas{1}(k) * Hhat_lists{1}{k};
        for j = 2:p
            s = s + deltas{j}(k) * Hhat_lists{j}{k};
        end
        Hp{k} = H_list{k} + s;
    end
    F = qrobustness.gate_fidelity(qrobustness.propagator(Hp, dt), Uf);
end
