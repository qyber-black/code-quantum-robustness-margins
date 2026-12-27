% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function y = np_linspace(start, stop, n)
%NP_LINSPACE n evenly spaced points as numpy.linspace(start, stop, n).
%   start, stop - interval ends; n - number of points (endpoints included)
%   y           - 1-by-n: start + i (stop - start)/(n - 1), last point
%                 set to stop (NumPy rounding). MATLAB linspace differs
%                 in the last bit
%
%   Peer of numpy.linspace.

    if n == 1
        y = start;
        return
    end
    step = (stop - start) / (n - 1);
    y = (0:(n - 1)) * step + start;
    y(end) = stop;
end
