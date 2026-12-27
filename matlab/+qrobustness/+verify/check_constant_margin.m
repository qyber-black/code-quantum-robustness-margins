% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function rep = check_constant_margin(fid_fn, M, FT, n, tol)
%CHECK_CONSTANT_MARGIN Constant margin: F(mu) >= F_T on a uniform grid over [-M, M].
%   fid_fn - handle mu -> F for the scalar perturbation mu
%   M      - margin under test
%   FT     - threshold F_T
%   n      - grid points, endpoints included (default 201)
%   tol    - allowance on the slack (default 1e-12)
%   rep    - qrobustness.verify.check_report; argmin is the grid point
%
%   Grid is NumPy linspace (start + i step, last point exactly M).
%
%   Peer of python/src/qrobustness/verify.py:check_constant_margin.

    if nargin < 4 || isempty(n); n = 201; end
    if nargin < 5 || isempty(tol); tol = 1e-12; end
    grid = qrobustness.verify.np_linspace(-M, M, n);
    vals = zeros(1, n);
    for i = 1:n
        vals(i) = fid_fn(grid(i));
    end
    [vmin, i] = min(vals);
    rep = qrobustness.verify.check_report('constant_margin', n, vmin - FT, tol, grid(i));
end
