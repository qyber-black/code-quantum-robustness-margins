% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [L, diags] = open_structure_constants(G_structs, dt, varargin)
%OPEN_STRUCTURE_CONSTANTS Per-parameter constants L_j = 0.5 sum_k Delta_k ||G_j^(k)||_diamond.
%   [L, diags] = qrobustness.lindblad.open_structure_constants(G_structs, dt)
%
%   G_structs - G_structs{j} is the cell of structure generators
%               G_j^(k) of parameter j over the intervals
%   dt        - interval length Delta, or one per interval (for a
%               single time-independent generator pass t_f, giving
%               0.5 t_f ||G_j||_diamond)
%   L         - 1 x p vector of L_j, from verified diamond-norm upper bounds
%   diags     - 1 x p; diags{j} holds the diamond_norm results of
%               parameter j
%   Further arguments are passed to qrobustness.lindblad.diamond_norm.
%
%   Diamond norm is the solver-free bound (Python diamond_norm_free).
%   Python's function verifies a Watrous SDP instead. Both are verified
%   upper bounds. For D[Z] (norm 2) Python gives 2 + 1.4e-10 solver-free
%   and 2 + 6.7e-8 from the SDP, so L agrees to the gaps of the two
%   bounds.
%
%   Peer of python/src/qrobustness/lindblad.py:open_structure_constants.

    p = numel(G_structs);
    L = zeros(1, p);
    diags = cell(1, p);
    for j = 1:p
        structs = G_structs{j};
        n = numel(structs);
        dts = double(dt(:)).';
        if isscalar(dts)
            dts = repmat(dts, 1, n);
        end
        if numel(dts) ~= n
            error('qrobustness:lindblad:Dt', 'dt must be a scalar or one length per interval');
        end
        norms = cell(1, n);
        total = 0;
        for k = 1:n
            norms{k} = qrobustness.lindblad.diamond_norm(structs{k}, varargin{:});
            total = total + dts(k) * norms{k}.value;
        end
        diags{j} = norms;
        L(j) = 0.5 * total;
    end
end
