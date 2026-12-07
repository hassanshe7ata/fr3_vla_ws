#!/usr/bin/env bash
# One-shot status of the unattended episode batch (sim/tools/run_batch.sh).   sim/tools/batch_status.sh
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"; cd "$HERE" || exit 1
B=logs/batch.log; G=logs/generate.log
echo "time:      $(date '+%H:%M:%S')"
pgrep -f run_batch.sh > /dev/null && echo "process:    RUNNING" || echo "process:    NOT RUNNING"
[ -f "$B" ] || { echo "no batch log yet"; exit 0; }
start="$(head -1 "$B" | sed -E 's/^\[([^]]*)\].*/\1/')"; seeds="$(head -1 "$B" | grep -oE '\[.*\]' | tr -cd '0-9 ' | wc -w)"
echo "started:    $start   ($seeds seeds)"
rec="$(grep -E 'seed [0-9]+: STATE_RECORDER_OK' "$G" | awk -v s="${start#* }" 's=="" || substr($1,2,8) >= substr(s,1,8)' | wc -l)"
ver="$(grep -E 'episode_[0-9]+: VERIFY' "$G" | awk -v s="${start#* }" 'substr($1,2,8) >= substr(s,1,8)' | wc -l)"
pass="$(grep -E 'episode_[0-9]+: VERIFY PASS' "$G" | awk -v s="${start#* }" 'substr($1,2,8) >= substr(s,1,8)' | wc -l)"
echo "stage 1:    $rec recorded (of $seeds)"
echo "stage 2:    $ver rendered + verified ($pass PASS)"
phase="$(tail -1 "$B" | cut -c1-110)"; echo "last step:  $phase"
echo "latest:     $(grep -E 'seed [0-9]+: |episode_[0-9]+: ' "$G" | tail -1 | cut -c1-110)"
echo "disk free:  $(df -h / | awk 'NR==2{print $4}')"
if [ -f logs/batch_summary.txt ]; then echo "---- FINISHED ----"; head -6 logs/batch_summary.txt; fi
