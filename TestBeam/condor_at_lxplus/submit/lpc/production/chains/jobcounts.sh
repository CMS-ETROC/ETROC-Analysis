#!/bin/bash
# One line per (campaign, run, condor step): clusters, jobs, jobs ended with exit 0, jobs ended otherwise,
# jobs not ended, from the job event logs recorded by gate_submit.sh (no schedd query).
B=/uscms_data/d3/murtazas/bias_scans_mac3; G=$B/gate
printf "%-4s %-7s %-5s %-36s %5s %6s %6s %5s\n" camp run step clusters jobs exit0 other open
for camp in cern_oct2025_ce cern_oct2025_suitcase; do
  ST=$B/chain/$camp/state; t=${camp#cern_oct2025_}; t=${t:0:2}
  for f in $(ls $ST/*.s*.cids 2>/dev/null | sort -V); do
    b=$(basename $f); run=${b%%.*}; rest=${b#*.}; step=${rest%%.*}
    n=0; ok=0; endd=0; cl=""
    for c in $(cat $f); do
      g=$G/done/$c; [ -e $g ] || g=$G/active/$c; [ -e $g ] || continue
      read cid k nn log < $g
      d=$(grep -c "^00[59] ($cid\." "$log" 2>/dev/null || true)
      o=$(grep -A2 "^005 ($cid\." "$log" | grep -c "return value 0)" || true)
      n=$((n + nn)); ok=$((ok + o)); endd=$((endd + d)); cl="$cl $cid"
    done
    printf "%-4s %-7s %-5s %-36s %5d %6d %6d %5d\n" $t $run $step "${cl# }" $n $ok $((endd - ok)) $((n - endd))
  done
done
