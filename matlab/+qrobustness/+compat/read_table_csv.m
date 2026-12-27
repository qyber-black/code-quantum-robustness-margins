% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function [headers, columns] = read_table_csv(path)
%READ_TABLE_CSV Read a CSV with a header row, numbers and text, by column name.
%   path    - CSV as the drivers write it (header row, no quoting)
%   headers - 1 x m cell array of column names
%   columns - containers.Map from name to a column: double vector when
%             every field parses as a number ('inf', 'nan'; empty as
%             NaN), otherwise a cell column of text.
%
%   Numbers go through str2double (correct rounding). Octave textscan
%   and jsondecode can move the last bit; a peer reading another
%   driver's table therefore reads exactly what was written.

    text = fileread(path);
    lines = regexp(text, '\r?\n', 'split');
    lines = lines(~cellfun(@isempty, lines));
    if isempty(lines)
        error('qrobustness:compat:Empty', '%s is empty', path);
    end
    headers = strsplit(lines{1}, ',');
    cells = cell(numel(lines) - 1, numel(headers));
    for i = 2:numel(lines)
        fields = strsplit(lines{i}, ',');
        if numel(fields) ~= numel(headers)
            error('qrobustness:compat:Width', '%s line %d: %d fields for %d headers', ...
                path, i, numel(fields), numel(headers));
        end
        cells(i - 1, :) = fields;
    end
    columns = containers.Map();
    for j = 1:numel(headers)
        col = cells(:, j);
        num = str2double(col);
        if all(~isnan(num) | strcmpi(col, 'nan') | cellfun(@isempty, col))
            columns(headers{j}) = num;
        else
            columns(headers{j}) = col;
        end
    end
end
