#!/bin/bash
# Compact status: per campaign, the stage each run has finished; step-12 jobs ended/total per run; troubles.
B=/uscms_data/d3/murtazas/bias_scans_mac3; G=$B/gate
date '+%F %T'
for camp in cern_oct2025_ce cern_oct2025_suitcase; do
  ST=$B/chain/$camp/state; line=""
  for run in $( (ls $ST/*.launched 2>/dev/null | xargs -n1 basename 2>/dev/null | sed 's/\.launched$//'; ls $ST/ 2>/dev/null | grep -o '^run[0-9]*_sub' ) | sort -uV); do
    s=L
    for k in s9 s10 s11 s12 s13; do [ -e $ST/$run.$k.done ] && s=$k; done
    x=""
    if [ -s $ST/$run.s12.cids ] && [ ! -e $ST/$run.s12.done ]; then
      n=0; e=0
      for c in $(cat $ST/$run.s12.cids); do g=$G/active/$c; [ -e $g ] || g=$G/done/$c; read cid k nn log < $g
        n=$((n + nn)); e=$((e + $(grep -c "^00[59] ($cid\." "$log" 2>/dev/null || true))); done
      x="($e/$n)"
    fi
    line="$line $run:$s$x"
  done
  echo "${camp#cern_oct2025_}:$line"
done
used=0; ul=""; for f in $G/active/*; do [ -e "$f" ] || continue; read cid k n log < $f; d=$(grep -c "^00[59] ($cid\." "$log" 2>/dev/null || true); r=$((n - d)); [ $r -gt 0 ] && { used=$((used + (r < k ? r : k))); ul="$ul $cid:$r"; }; done
echo "budget in use: $used / 290 ($ul); memguard lines: $(cat $B/chain/memguard.txt 2>/dev/null | wc -l); last sequencer: $(tail -1 $B/chain/sequencer.txt | cut -c1-110)"
grep -c -E "; stop|Traceback|SUBMIT FAILED|no JDL|exited non-zero" $B/chain/*/logs/chain_*.txt 2>/dev/null | grep -v ":0$" | sed "s/^/stop lines: /"
