% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function write_npz(path, names, values)
%WRITE_NPZ Write real double arrays as a NumPy .npz archive, as numpy.savez.
%   path   - output file; its directory is created if missing
%   names  - 1 x m cell array of member names (without .npy)
%   values - 1 x m real double arrays. Scalar as 0-d, vector as 1-d,
%            matrix as 2-d in C order, so numpy.load matches numpy.savez
%            of the same Python values.
%
%   Version 1.0 .npy ('<f8'), MATLAB or Octave zip (deflated;
%   numpy.load reads either). Peer of numpy.savez for driver results
%   (slice_ctrl<i>_<FT>.npz).

    folder = fileparts(path);
    if ~isempty(folder) && ~exist(folder, 'dir')
        mkdir(folder);
    end
    tmp = tempname();
    mkdir(tmp);
    cleanup = onCleanup(@() rmdir(tmp, 's'));
    files = cell(1, numel(names));
    for i = 1:numel(names)
        files{i} = [names{i} '.npy'];
        write_npy(fullfile(tmp, files{i}), values{i});
    end
    target = path;
    if exist(target, 'file'); delete(target); end
    zip(target, files, tmp);
    % zip appends .zip if the name lacks that extension.
    if ~exist(target, 'file') && exist([target '.zip'], 'file')
        movefile([target '.zip'], target);
    end
end

function write_npy(file, a)
    if ~isreal(a) || ~isa(a, 'double')
        error('qrobustness:compat:Npy', 'only real double arrays are supported');
    end
    if isscalar(a)
        shape = '()';
        data = a;
    elseif isvector(a)
        shape = sprintf('(%d,)', numel(a));
        data = a(:);
    else
        shape = sprintf('(%d, %d)', size(a, 1), size(a, 2));
        data = reshape(a.', [], 1);
    end
    header = sprintf('{''descr'': ''<f8'', ''fortran_order'': False, ''shape'': %s, }', shape);
    % Pad so magic, version, length and header end on a 64-byte boundary.
    total = 10 + numel(header) + 1;
    header = [header, repmat(' ', 1, mod(-total, 64)), sprintf('\n')];
    fid = fopen(file, 'w', 'ieee-le');
    if fid < 0
        error('qrobustness:compat:Npy', 'cannot write %s', file);
    end
    closer = onCleanup(@() fclose(fid));
    fwrite(fid, [147, double('NUMPY'), 1, 0], 'uint8');
    fwrite(fid, numel(header), 'uint16');
    fwrite(fid, double(header), 'uint8');
    fwrite(fid, data, 'float64');
end
