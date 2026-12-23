#!/bin/bash
# Offload wave 1 (2026-11-10): copy hits/ of the quoted, archived CE Oct 2025 and Jun 2026 runs from LPC EOS to the
# cmslpc disk, adler32-verified per file, with a source manifest per run. The EOS copies stay until the count check
# passes and a separate, reviewed delete removes them.
set -u
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
H=root://cmseos.fnal.gov; E=/eos/uscms/store/user/murtazas/bias_scans_2026-11; S=$H//store/user/murtazas/bias_scans_2026-11
D=/uscms_data/d3/murtazas/etroc_offload/hits; fail=0
for c in cern_oct2025_ce cern_jun2026; do
  for r in $(eos $H ls $E/$c); do
    eos $H ls $E/$c/$r/hits >/dev/null 2>&1 || continue
    mkdir -p $D/$c/$r
    eos $H find -f --checksum --size $E/$c/$r/hits | sort > $D/$c/$r/source_manifest.txt
    if xrdcp -r -s --cksum adler32 $S/$c/$r/hits $D/$c/$r/; then
      ns=$(wc -l < $D/$c/$r/source_manifest.txt); nd=$(find $D/$c/$r/hits -type f | wc -l)
      bs=$(eos $H du -s $E/$c/$r/hits | awk '{print $1}'); bd=$(du -sb $D/$c/$r/hits | awk '{print $1}')
      st=OK; { [ "$ns" = "$nd" ] && [ "$bs" = "$bd" ]; } || { st=MISMATCH; fail=1; }
      echo "$st $c $r files $ns/$nd bytes $bs/$bd"
    else echo "FAIL $c $r"; fail=1; fi
  done
done
quota -s 2>/dev/null | tail -1
echo "exit $fail"
