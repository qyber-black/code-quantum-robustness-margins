function lines = merge_part_tables(out_path, part_paths)
%MERGE_PART_TABLES Merge part CSV tables of a driver run, in controller order.
%   lines = merge_part_tables(out_path, part_paths)
%
%   out_path   - merged CSV to write
%   part_paths - part CSVs with the same header; each holds its controllers
%                (k, k + n, ...) with the controller index in column 1
%   lines      - merged data lines (without the header)
%
%   Stable order by controller, so one controller keeps its row order:
%   the Python driver order. Used by run_klr_continuation and
%   run_kosut_validity peers; the Makefile splits Octave into JOBS.

    header = '';
    lines = {};
    for i = 1:numel(part_paths)
        text = strsplit(strtrim(fileread(part_paths{i})), sprintf('\n'));
        if isempty(header)
            header = text{1};
        elseif ~strcmp(header, text{1})
            error('merge_part_tables:Header', 'header of %s differs', part_paths{i});
        end
        lines = [lines, text(2:end)]; %#ok<AGROW>
    end
    ctrl = cellfun(@(s) str2double(strtok(s, ',')), lines);
    [~, order] = sort(ctrl);
    lines = lines(order);
    folder = fileparts(out_path);
    if ~isempty(folder) && ~exist(folder, 'dir')
        mkdir(folder);
    end
    fid = fopen(out_path, 'w');
    if fid < 0
        error('merge_part_tables:Write', 'cannot write %s', out_path);
    end
    fprintf(fid, '%s\n', header, lines{:});
    fclose(fid);
end

% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
