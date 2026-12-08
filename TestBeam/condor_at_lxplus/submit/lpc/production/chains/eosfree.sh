#!/bin/bash
# Print the number of free files in the EOS user quota of murtazas on /eos/uscms/store/user/ (0 if the query fails,
# so a failed query holds the caller). A step-12 submission is never held (refinement 2026-11-02 23:18; the bootstrap
# writes nothing to EOS): for a gate_submit.sh caller submitting a *_s12_* batch this prints 999999. The current
# gate_submit.sh does not call this for step 12; the check covers instances started before 23:18.
case "$(ps -o args= -p $PPID 2>/dev/null)" in *gate_submit.sh*_s12_*) echo 999999; exit 0 ;; esac
out=$(timeout 120 eos root://cmseos.fnal.gov quota ls -m -u murtazas /eos/uscms/store/user/ 2>/dev/null)
u=$(echo "$out" | tr ' ' '\n' | sed -n 's/^usedfiles=//p' | head -1)
m=$(echo "$out" | tr ' ' '\n' | sed -n 's/^maxfiles=//p' | head -1)
if [ -n "$u" ] && [ -n "$m" ]; then echo $((m - u)); else echo 0; fi
