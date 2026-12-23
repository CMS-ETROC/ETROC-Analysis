#!/bin/bash
# 2026-11-12. Rule 4 (user): hits/ and merged_hits/ of the runs re-analysed in this campaign may be deleted once the
# extract is verified complete. Every 10 min: for each full-statistics run of the three chain drivers whose step 9 is
# done (state/<run>.s9.done: the chain has read the whole extract), remove that run's merged_hits files, file by file
# through the eos console, after re-checking the extract: 4 combos, each with as many files as merged_hits, none empty.
# Logs every run with its counts. Touches nothing else. DRY=1: one pass, print only.
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem EOS_MGM_URL=root://cmseos.fnal.gov
L=/uscms_data/d3/murtazas/gallery/rule4_delete_2026-11-12.log
E=/eos/uscms/store/user/murtazas/bias_scans_2026-11
while true; do
  for spec in mac3:cern_oct2025_ce mac3:cern_oct2025_suitcase mac2:cern_jun2026 mac4:desy_may2025; do
    d=${spec%%:*}; c=${spec#*:}; C=/uscms_data/d3/murtazas/bias_scans_$d/chain/$c
    for f in $C/state/run*.s9.done; do
      [ -e "$f" ] || continue
      r=$(basename $f .s9.done); case $r in *_sub*) continue ;; esac
      M=$E/$c/$r/merged_hits
      m=$(eos ls $M 2>/dev/null | grep -c . || true); [ "$m" -gt 0 ] || continue
      ok=1; nc=0
      for cb in $(eos ls $E/$c/$r/extract 2>/dev/null); do
        nc=$((nc+1)); lst=$(eos ls -l $E/$c/$r/extract/$cb 2>/dev/null)
        n=$(printf '%s\n' "$lst" | grep -c . || true); z=$(printf '%s\n' "$lst" | awk '$5==0' | grep -c . || true)
        [ "$n" = "$m" ] && [ "$z" = 0 ] || ok=0
      done
      [ $nc -eq 4 ] || ok=0
      if [ $ok -ne 1 ]; then
        [ -n "${DRY:-}" ] && echo "KEEP $c $r merged_hits ($m files): extract does not match"
        grep -q "KEEP $c $r merged_hits" $L 2>/dev/null || echo "[$(date "+%F %T")] KEEP $c $r merged_hits ($m files): extract does not match (combos $nc)" >> $L
        continue
      fi
      if [ -n "${DRY:-}" ]; then echo "would remove $c $r merged_hits: $m files"; continue; fi
      eos ls $M | sed "s|^|rm $M/|" | eos > /dev/null 2>&1
      left=$(eos ls $M 2>/dev/null | grep -c . || true)
      [ "$left" -eq 0 ] && eos rmdir $M > /dev/null 2>&1
      echo "[$(date "+%F %T")] $c $r merged_hits: removed $((m - left)) of $m files (step 9 done, extract $m x 4)$( [ "$left" -eq 0 ] || echo "  LEFT $left")" >> $L
    done
  done
  [ -n "${DRY:-}" ] && exit 0
  sleep 600
done
