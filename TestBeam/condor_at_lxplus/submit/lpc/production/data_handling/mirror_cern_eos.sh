#!/bin/bash
# Mirror the 2026 analysis outputs that live on CERN EOS (musafdar) into the LPC EOS results archive.
# Run on cmslpc with the shared proxy. Server-to-server xrdcp, adler32 verified per file; then a file-count
# check per folder (source against copy). Nothing is deleted anywhere.
#
#   mirror_cern_eos.sh            # every pair below
set -u
export X509_USER_PROXY=${X509_USER_PROXY:-/uscms_data/d3/murtazas/x509_proxy.pem}
SRCH=eosuser.cern.ch; SRCB=/eos/user/m/musafdar
DSTH=cmseos.fnal.gov; DSTB=/store/user/murtazas/etroc_tb_results
# source folder (under SRCB)              destination (under DSTB)              copy what
PAIRS="
CERN_IRRAD_Mar2026/analysis        campaigns/irrad_mar2026/step13                 final
CERN_IRRAD_Jul2026/analysis        campaigns/irrad_jul2026/step13                 final
CERN_IRRAD_Jul2026/analysis_merged campaigns/irrad_jul2026/step13_merged          final
DESY_May2026/analysis              campaigns/desy_may2026/step13                  final
DESY_Aug2026/analysis_v2           campaigns/desy_aug2026/step13                  final
DESY_Aug2026/analysis              campaigns/desy_aug2026/step13_v1_superseded    final
DESY_Aug2026/analysis_merged       campaigns/desy_aug2026/step13_merged           final
ETROC_TB_2026_combo_tables         tables/combo_tables_2026                       all
DESY_2026_summary                  summaries/DESY_2026_summary                    all
IRRAD_2026_summary                 summaries/IRRAD_2026_summary                   all
"
nfiles() { xrdfs "$1" ls -l -R "$2" 2>/dev/null | grep -c '^-'; }
fail=0
while read -r src dst what; do
  [ -z "$src" ] && continue
  if [ "$what" = final ]; then
    items=$(xrdfs $SRCH ls $SRCB/$src | grep '/final_')
  else
    items=$(xrdfs $SRCH ls $SRCB/$src)
  fi
  for it in $items; do
    xrdfs $DSTH mkdir -p "$DSTB/$dst" >/dev/null 2>&1
    xrdcp -r -s -f --parallel 8 --cksum adler32 "root://$SRCH/$it" "root://$DSTH/$DSTB/$dst/" || { echo "FAIL $it"; fail=1; }
  done
  ns=0; for it in $items; do
    if xrdfs $SRCH stat "$it" | grep -q IsDir; then ns=$((ns + $(nfiles $SRCH "$it"))); else ns=$((ns + 1)); fi
  done
  nd=$(nfiles $DSTH "$DSTB/$dst")
  echo "$src -> $dst: $(echo $items | wc -w) items, source files $ns, archive files $nd"
  [ "$what" = final ] && [ "$ns" != "$nd" ] && { echo "COUNT MISMATCH $src"; fail=1; }
done <<< "$PAIRS"
echo "exit $fail"
