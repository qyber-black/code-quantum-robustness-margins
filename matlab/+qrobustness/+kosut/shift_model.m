% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function model = shift_model(H_list, dH_list, dt, w_dev, gram_pieces, dual_grid, bounds)
%SHIFT_MODEL Kosut measures of Hhat^(k) - d I as functions of a constant d.
%   model = qrobustness.kosut.shift_model(H_list, dH_list, dt, w_dev,
%           gram_pieces, dual_grid, bounds)
%
%   Fields: T; lo, hi (per-interval extreme eigenvalues, so
%   ||Hhat^(k) - d I||_2 = max(hi_k - d, d - lo_k)); avg_lo, avg_hi
%   (those of <Htil>); w_dev (supplied; invariant under constant
%   shift); gram, dual (trajectory-bound handles at d, or [] when bounds
%   is false or, for dual, the system is not a qubit). Evaluate with
%   shift_model_margin.
%
%   Peer of python/src/qrobustness/kosut.py:shift_model.

    if nargin < 5 || isempty(gram_pieces); gram_pieces = 8; end
    if nargin < 6 || isempty(dual_grid);   dual_grid = 64;  end
    if nargin < 7 || isempty(bounds);      bounds = true;   end
    tau = numel(H_list);
    lo = zeros(1, tau);
    hi = zeros(1, tau);
    for k = 1:tau
        lam = real(eig((dH_list{k} + dH_list{k}') / 2));
        lo(k) = min(lam);
        hi(k) = max(lam);
    end
    avg = qrobustness.kosut.time_averaged_structure(H_list, dH_list, dt);
    lam = real(eig((avg + avg') / 2));
    gram = [];
    dual = [];
    if bounds
        [~, gram] = qrobustness.kosut.trajectory_gram_bound(H_list, dH_list, dt, gram_pieces);
        if isequal(size(H_list{1}), [2 2])
            [~, ~, dual] = qrobustness.kosut.trajectory_dual_bound(H_list, dH_list, dt, dual_grid);
        end
    end
    model = struct('T', tau * dt, 'lo', lo, 'hi', hi, 'avg_lo', min(lam), ...
        'avg_hi', max(lam), 'w_dev', w_dev);
    model.gram = gram;
    model.dual = dual;
end
