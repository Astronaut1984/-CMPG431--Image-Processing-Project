#!/bin/bash
# queue.sh - run job lists one after another (one heavy job at a time), each at BelowNormal priority.
#   bash Techniques/queue.sh <log> <queue.txt>      (from Abdallah/)
# queue.txt holds one entry per line: a free.py job list (path) or "stack:<specs path>". The first line is taken,
# run, then removed, so lines can be added or reordered while the queue runs. Stops when the file is empty.
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONDONTWRITEBYTECODE=1
log=$1; q=$2
while true; do
  f=$(head -n 1 "$q" | tr -d '\r')
  [ -z "$f" ] && break
  echo "$(date +%H:%M:%S) queue: start $f" >> "$log"
  (sleep 15; powershell -c "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | ? { \$_.CommandLine -match 'Techniques\.(free|stack) ' } | % { (Get-Process -Id \$_.ProcessId).PriorityClass = 'BelowNormal' }") &
  case "$f" in
    stack:*) py -3.13 -m Techniques.stack "${f#stack:}" >> "$log" 2>&1 ;;
    *) py -3.13 -m Techniques.free "$f" >> "$log" 2>&1 ;;
  esac
  echo "$(date +%H:%M:%S) queue: done $f (exit $?)" >> "$log"
  # drop the line just run (match it exactly, wherever it is now)
  grep -vxF "$f" "$q" > "$q.tmp"; mv "$q.tmp" "$q"
done
echo "$(date +%H:%M:%S) queue: empty" >> "$log"
