% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function save_fig(fig, path, dpi)
%SAVE_FIG Save a figure with a white background, creating parent directories.
%   qrobustness.save_fig(fig, path, dpi)
%
%   fig  - figure handle
%   path - output file (PNG)
%   dpi  - resolution (default 300)
%
%   Written by compat.export_figure (print in Octave, exportgraphics in
%   MATLAB). Python strips matplotlib's PNG version stamp; the engines'
%   own metadata is left as is.
%
%   Peer of python/src/qrobustness/plotting.py:save_fig.

    if nargin < 3 || isempty(dpi); dpi = 300; end
    folder = fileparts(path);
    if ~isempty(folder) && ~exist(folder, 'dir')
        mkdir(folder);
    end
    set(fig, 'Color', 'white');
    qrobustness.compat.export_figure(fig, path, dpi);
end
