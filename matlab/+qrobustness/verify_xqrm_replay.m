% SPDX-FileCopyrightText: (C) 2026 F. C. Langbein
% SPDX-License-Identifier: AGPL-3.0-or-later
function result = verify_xqrm_replay(input_path, output_path, python)
%VERIFY_XQRM_REPLAY Check the frozen xQRM evidence used by the Python engine.
% python is the executable of a Python environment with the verified extra.
% The Arb engine writes an identical report for all three entry points.
    if nargin < 3
        python = 'python3';
    end
    root = fileparts(fileparts(fileparts(mfilename('fullpath'))));
    script = fullfile(root, 'scripts', 'verify_xqrm_replay.py');
    args = {python, script, input_path, output_path};
    escaped = cellfun(@quote_argument, args, 'UniformOutput', false);
    [status, output] = system(strjoin(escaped, ' '));
    if status ~= 0
        error('qrobustness:verify:Replay', 'Verification failed (%d): %s', status, output);
    end
    result = jsondecode(fileread(output_path));
end

function quoted = quote_argument(argument)
    argument = char(argument);
    if ispc
        if any(ismember(argument, ['"%!&|^<>' char(10) char(13)])) || endsWith(argument, '\')
            error('qrobustness:verify:Argument', 'Unsupported shell character in replay argument.');
        end
        quoted = ['"' argument '"'];
    else
        quote = char(39);
        quoted = [quote strrep(argument, quote, [quote '"' quote '"' quote]) quote];
    end
end
