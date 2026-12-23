#!/bin/bash
# Offload wave 2a (2026-11-10): copy hits/ of the quoted, archived DESY May 2025 runs 32-42 (55.8 GB) from LPC EOS
# to CERN EOS (/eos/user/m/musafdar/etroc_offload), adler32-verified per file by xrdcp, with a source manifest per run.
# The LPC EOS copies stay until the count and byte check passes and a separate, reviewed delete removes them.
set -u
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
H=root://cmseos.fnal.gov; E=/eos/uscms/store/user/murtazas/bias_scans_2026-11; S=$H//store/user/murtazas/bias_scans_2026-11
CH=root://eosuser.cern.ch; CD=/eos/user/m/musafdar/etroc_offload/hits
M=/uscms_data/d3/murtazas/etroc_offload/manifests; fail=0
c=desy_may2025
for r in run32 run33 run34 run35 run36 run37 run38 run39 run40 run41 run42; do
  mkdir -p $M/$c
  eos $H find -f --checksum --size $E/$c/$r/hits | sort > $M/$c/$r.source_manifest.txt
  xrdfs $CH mkdir -p $CD/$c/$r
  if xrdcp -r -s -f --parallel 8 --cksum adler32 $S/$c/$r/hits $CH/$CD/$c/$r/; then
    ns=$(wc -l < $M/$c/$r.source_manifest.txt)
    bs=$(eos $H find -f --size $E/$c/$r/hits | sed 's/.*size=//' | awk '{s+=$1} END {print s}')
    xrdfs $CH ls -l -R $CD/$c/$r/hits | awk '$1 ~ /^-/' > $M/$c/$r.dest_listing.txt
    nd=$(wc -l < $M/$c/$r.dest_listing.txt); bd=$(awk '{s+=$4} END {print s}' $M/$c/$r.dest_listing.txt)
    st=OK; { [ "$ns" = "$nd" ] && [ "$bs" = "$bd" ]; } || { st=MISMATCH; fail=1; }
    echo "$st $c $r files $ns/$nd bytes $bs/$bd"
  else echo "FAIL $c $r"; fail=1; fi
done
xrdcp -f $M/$c/run3[2-9].source_manifest.txt $M/$c/run4[0-2].source_manifest.txt $CH/$CD/$c/ 2>/dev/null
echo "exit $fail"
