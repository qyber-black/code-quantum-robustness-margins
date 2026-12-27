% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
% SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
% SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
% SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
% SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
%
% SPDX-License-Identifier: AGPL-3.0-or-later
function s = read_npz(npz_path)
%READ_NPZ Read the arrays of an uncompressed or deflated NumPy .npz archive.
%   s = qrobustness.compat.read_npz(npz_path)
%
%   npz_path - archive written by numpy.savez
%   s        - struct with one field per member (name without .npy)
%
%   Little-endian float64 ('<f8'), complex128 ('<c16') and int64 ('<i8'),
%   0 to 2 dimensions, C or Fortran order: the arrays in problem.npz.
%   Integers returned as double. Members extracted to a temporary
%   directory, then removed.

    if ~exist(npz_path, 'file')
        error('qrobustness:compat:MissingFile', 'npz not found: %s', npz_path);
    end
    tmp = tempname();
    mkdir(tmp);
    cleanup = onCleanup(@() rmdir(tmp, 's'));
    files = unzip(npz_path, tmp);
    s = struct();
    for i = 1:numel(files)
        f = files{i};
        if ~exist(f, 'file')
            f = fullfile(tmp, f);
        end
        [~, name] = fileparts(f);
        s.(name) = read_npy(f);
    end
end

function a = read_npy(path)
    fid = fopen(path, 'r', 'ieee-le');
    if fid < 0
        error('qrobustness:compat:Npy', 'cannot open %s', path);
    end
    closer = onCleanup(@() fclose(fid));
    magic = fread(fid, 6, 'uint8=>uint8').';
    if ~isequal(magic, uint8([147, double('NUMPY')]))
        error('qrobustness:compat:Npy', '%s is not an .npy file', path);
    end
    major = fread(fid, 1, 'uint8');
    fread(fid, 1, 'uint8');
    if major == 1
        hlen = fread(fid, 1, 'uint16');
    else
        hlen = fread(fid, 1, 'uint32');
    end
    header = char(fread(fid, hlen, 'uint8=>uint8').');
    descr = regexp(header, '''descr'':\s*''([^'']*)''', 'tokens', 'once');
    fortran = ~isempty(regexp(header, '''fortran_order'':\s*True', 'once'));
    shape_tok = regexp(header, '''shape'':\s*\(([^)]*)\)', 'tokens', 'once');
    dims = str2num(['[' shape_tok{1} ']']); %#ok<ST2NM>
    n = prod(dims);
    switch descr{1}
        case '<f8'
            a = fread(fid, n, 'float64');
        case '<i8'
            a = double(fread(fid, n, 'int64'));
        case '<c16'
            v = fread(fid, 2 * n, 'float64');
            a = complex(v(1:2:end), v(2:2:end));
        otherwise
            error('qrobustness:compat:Npy', 'unsupported dtype %s in %s', descr{1}, path);
    end
    if numel(dims) == 2
        if fortran
            a = reshape(a, dims);
        else
            a = reshape(a, fliplr(dims)).';
        end
    elseif numel(dims) > 2
        error('qrobustness:compat:Npy', 'arrays above two dimensions are not supported (%s)', path);
    end
end
