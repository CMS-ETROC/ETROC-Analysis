[ "$(hostname)" = cmslpc363.fnal.gov ] || { echo "WRONG NODE"; exit 1; }
R=/uscms_data/d3/murtazas
echo "== $(date '+%F %T %Z') load $(cut -d' ' -f1-3 /proc/loadavg)"
for spec in mac3:cern_oct2025_ce mac3:cern_oct2025_suitcase mac2:cern_jun2026 mac4:desy_may2025; do
  d=${spec%%:*}; c=${spec#*:}; ST=$R/bias_scans_$d/chain/$c/state
  done13=$(ls $ST | grep -v "_sub" | grep "\.s13\.done$" | sed 's/\.s13\.done//' | tr '\n' ' ')
  infl=""
  for r in $(ls $ST | grep -v "_sub" | sed -n 's/^\(run[0-9]*\)\.s.*$/\1/p' | sort -u -V); do
    [ -e $ST/$r.s13.done ] && continue
    last=$(ls -t $ST | grep "^$r\.s" | head -1 | sed "s/^$r\.//")
    infl="$infl $r:$last"
  done
  echo "$c: quoted [$done13] in flight:$(echo "$infl" | cut -c1-300)"
done
for n in 3 2; do B=$R/bias_scans_mac$n; echo "mac$n gate: depth $(cat $B/depth9), tickets $(ls $B/dq | wc -l), first $(ls $B/dq | sort | head -1)"; done
echo "chains: c9 $(ps -u murtazas -o args= | grep -c "[c]hain_c9.sh"), old $(ps -u murtazas -o args= | grep -c "[b]ias_scans_mac[23]/chain\.sh "), gate waits $(ps -u murtazas -o args= | grep -c "[d]epth_gate.sh"), watchers $(pgrep -u murtazas -f "[c]lear_after_quote.sh|[c]lear_merged_after_s9.sh" | wc -l)"
echo "stop/fail lines since 12:25 today: $(grep -h "^\[$(date '+%F') \(12:[3-5]\|1[3-9]\|2\)" $R/bias_scans_mac[23]/chain/*/logs/chain_run*.txt 2>/dev/null | grep -c "FAILED\|; stop\|did not exit 0")"
grep -h "^\[$(date '+%F') \(12:[3-5]\|1[3-9]\|2\)" $R/bias_scans_mac[23]/chain/*/logs/chain_run*.txt 2>/dev/null | grep "FAILED\|; stop\|did not exit 0\|passes the depth gate\|step13 done\|quote" | sort | tail -8 | cut -c1-170
for s in 4 5 6; do condor_q -name lpcschedd$s.fnal.gov -totals 2>/dev/null | grep "jobs;" | sed "s/^/schedd$s: /" | cut -c1-140; done
tail -2 $R/gallery/clear_after_quote.log 2>/dev/null | cut -c1-160
eosquota 2>/dev/null | grep "^murtazas" | head -1 | cut -c1-110
