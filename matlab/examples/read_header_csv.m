function [headers, data] = read_header_csv(path)
%READ_HEADER_CSV Read an all-numeric CSV with one header row.
%   [headers, data] = read_header_csv(path)
%
%   path    - CSV from a Python driver (one header line, then numeric rows)
%   headers - 1 x m cell of column names
%   data    - n x m double matrix
%
%   Used by CNOT, four-qubit and KLR-continuation peers to read frozen
%   data/controllers/ ensembles by column name.

    fid = fopen(path, 'r');
    if fid < 0
        error('read_header_csv:MissingFile', 'cannot open %s', path);
    end
    line = fgetl(fid);
    fclose(fid);
    headers = strsplit(strtrim(line), ',');
    data = dlmread(path, ',', 1, 0);
    if size(data, 2) ~= numel(headers)
        error('read_header_csv:Width', '%s: %d columns for %d headers', ...
            path, size(data, 2), numel(headers));
    end
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
