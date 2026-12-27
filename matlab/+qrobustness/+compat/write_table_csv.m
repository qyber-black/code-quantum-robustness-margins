% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function write_table_csv(path, headers, rows)
%WRITE_TABLE_CSV Write a table of numbers and strings in the shared CSV format.
%   path    - output file; its directory is created if missing
%   headers - 1 x m cell array of column names
%   rows    - n x m cell array; a numeric or logical scalar is written with
%             '%.16g', a char row as is, and an empty value as an empty field
%
%   LF, no quoting, as scripts/_drivers.write_rows. Parity reads columns
%   by name. Errors when a row has the wrong width or the file cannot
%   be opened.

    if size(rows, 2) ~= numel(headers) && ~isempty(rows)
        error('qrobustness:compat:WriteFail', ...
              '%s: %d columns for %d headers', path, size(rows, 2), numel(headers));
    end
    folder = fileparts(path);
    if ~isempty(folder) && ~exist(folder, 'dir')
        mkdir(folder);
    end
    fid = fopen(path, 'w');
    if fid < 0
        error('qrobustness:compat:WriteFail', 'Cannot write %s', path);
    end
    cleaner = onCleanup(@() fclose(fid));
    fprintf(fid, '%s\n', strjoin(headers, ','));
    for i = 1:size(rows, 1)
        fields = cell(1, numel(headers));
        for j = 1:numel(headers)
            fields{j} = format_field(rows{i, j});
        end
        fprintf(fid, '%s\n', strjoin(fields, ','));
    end
end

function s = format_field(v)
    % One CSV field: '%.16g' for a number, the text for a char row.
    if ischar(v)
        s = v;
    elseif isempty(v)
        s = '';
    elseif islogical(v)
        s = sprintf('%d', v);
    else
        s = sprintf('%.16g', v);
    end
end
