% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
% +ADVERSARY  Adversarial trajectory witnesses: upper ends of the uniform margin M_tv.
%   Class |delta(t)| <= m: every measurable waveform. A piecewise-constant
%   waveform with fidelity below F_T gives M_tv <= max_k |delta_k|. The
%   search is deterministic (no random starts) and follows Python step
%   for step, in the average case (trace amplitude) and the worst case
%   over inputs (with the minimising state). It proves no lower bound.
%   Waveform and state are enclosed in Arb separately.
%
%   Values and gradients
%     trajectory_value              - fidelity of a waveform (and arc state)
%     trajectory_value_and_gradient - fidelity and its gradient in delta
%     arc_state                     - worst-case value and minimising state of W
%     segments                      - interval eigendecompositions and prefixes
%     sensitivity_gram              - toggling-frame Gram matrix at delta = 0
%
%   Search
%     witness_directions - fixed sign directions, in the shared order
%     descend_box        - projected gradient descent with Armijo backtracking
%     ray_crossing       - shrink a violating point along its ray
%     trajectory_witness - smallest-amplitude violating waveform found
%
%   Peer of python/src/qrobustness/adversary.py.
