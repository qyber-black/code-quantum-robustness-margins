#!/bin/bash
# SPDX-FileCopyrightText: (C) 2026 F. C. Langbein <frank@langbein.org>
# SPDX-FileCopyrightText: (C) 2026 S. P. O'Neil <sean.oneil@westpoint.edu>
# SPDX-FileCopyrightText: (C) 2026 S. Schirmer <s.m.shermer@gmail.com>
# SPDX-FileCopyrightText: (C) 2026 C. A. Weidner <c.weidner@bristol.ac.uk>
# SPDX-FileCopyrightText: (C) 2026 E. A. Jonckheere <jonckhee@usc.edu>
#
# SPDX-License-Identifier: AGPL-3.0-or-later
#
# Run MATLAB statements with -batch and return when they are done, even
# if MATLAB then crashes or hangs.
#
#   MATLAB=matlab scripts/matlab_batch.sh "statements"
#
# The Makefile runs every MATLAB driver through this (MRUN). MATLAB
# R2026a, with many sessions at once, sometimes aborts in its own
# services ("free(): chunks in smallbin corrupted"), before or after the
# last statement, and sometimes hangs, idle, waiting for its
# MathWorksServiceHost child. So after the statements MATLAB writes
# "done" to a marker file, and the marker decides:
#
#   marker written  -> exit 0; MATLAB still running MATLAB_BATCH_GRACE
#                      seconds later (default 60) is stopped
#   no marker       -> MATLAB's own exit status (an error in the
#                      statements, or a crash before they finished);
#                      MATLAB that uses under 1 s of CPU in
#                      MATLAB_BATCH_IDLE seconds (default 600) is
#                      stopped as hung, exit 124
#
# MATLAB_BATCH_LOG names a file for MATLAB's -logfile (output and crash
# reports); unset, no log.
set -u
[ $# -eq 1 ] || { echo "usage: MATLAB=matlab $0 \"statements\"" >&2; exit 2; }

cmd=$(printf '%s' "$1" | sed 's/[[:space:];]*$//')
grace=${MATLAB_BATCH_GRACE:-60}
idle=${MATLAB_BATCH_IDLE:-600}
marker=$(mktemp "${TMPDIR:-/tmp}/matlab-batch.XXXXXX") || exit 1
log=()
[ -n "${MATLAB_BATCH_LOG:-}" ] && log=(-logfile "$MATLAB_BATCH_LOG")

"${MATLAB:-matlab}" "${log[@]}" -batch \
  "$cmd; fid = fopen('$marker', 'w'); fprintf(fid, 'done'); fclose(fid);" &
pid=$!
# Interrupted: stop MATLAB too (a background job does not get the
# terminal's SIGINT).
trap 'kill -TERM "$pid" 2>/dev/null; rm -- "$marker"; exit 130' INT TERM HUP

stop() {
  kill -TERM "$pid" 2>/dev/null
  sleep 10
  kill -0 "$pid" 2>/dev/null && kill -KILL "$pid" 2>/dev/null
}

# CPU time of MATLAB in clock ticks (utime + stime, all threads).
ticks() {
  local s
  s=$(cat "/proc/$pid/stat" 2>/dev/null) || { echo 0; return; }
  s=${s##*) }
  # shellcheck disable=SC2086
  set -- $s
  echo $(( ${12} + ${13} ))
}
hz=$(getconf CLK_TCK)

waited=0
hung=0
since=$SECONDS
last=$(ticks)
while kill -0 "$pid" 2>/dev/null; do
  if [ -s "$marker" ]; then
    if [ "$waited" -ge "$grace" ]; then
      echo "matlab_batch: work done, MATLAB (pid $pid) still running" \
           "${grace}s later; stopping it" >&2
      stop
      break
    fi
    waited=$((waited + 2))
  elif [ $((SECONDS - since)) -ge "$idle" ]; then
    now=$(ticks)
    if [ $((now - last)) -lt "$hz" ]; then
      echo "matlab_batch: MATLAB (pid $pid) used under 1 s of CPU in" \
           "${idle}s without finishing; stopping it as hung" >&2
      hung=1
      stop
      break
    fi
    since=$SECONDS
    last=$now
  fi
  sleep 2
done
wait "$pid"
status=$?

if [ -s "$marker" ]; then
  [ "$status" -eq 0 ] ||
    echo "matlab_batch: MATLAB exited with $status after its work was done; ignored" >&2
  status=0
elif [ "$hung" = 1 ]; then
  status=124
fi
rm -- "$marker"
exit "$status"
