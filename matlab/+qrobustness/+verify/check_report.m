% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function rep = check_report(name, n_checks, min_slack, tol, argmin, details)
%CHECK_REPORT Result of one certificate check.
%   name      - check identifier
%   n_checks  - number of probes evaluated
%   min_slack - smallest slack (certified quantity minus bound;
%               nonnegative means satisfied)
%   tol       - numerical allowance on the slack
%   argmin    - identifier of the probe attaining min_slack (default [])
%   details   - struct of check-specific values (default struct())
%   rep       - these fields and passed = n_checks > 0 and
%               min_slack >= -tol (a run with no probes fails)
%
%   Peer of python/src/qrobustness/verify.py:CheckReport.

    if nargin < 5; argmin = []; end
    if nargin < 6 || isempty(details); details = struct(); end
    rep = struct('name', name, 'n_checks', n_checks, 'min_slack', min_slack, ...
                 'tol', tol, 'argmin', [], 'details', details, ...
                 'passed', n_checks > 0 && min_slack >= -tol);
    rep.argmin = argmin;
end
