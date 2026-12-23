#!/bin/bash
# Copy the staged gallery outputs and per-campaign metadata into the EOS archive, checksum-verified, then count-check.
set -u
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
B=root://cmseos.fnal.gov//store/user/murtazas/etroc_tb_results
S=/uscms_data/d3/murtazas/gallery/stage/upload
MAN=/uscms_data/d3/murtazas/gallery/manifests/gallery_and_metadata.md5
cd "$S" || exit 1
: > "$MAN"; fail=0
while IFS= read -r f; do
  if xrdcp -f -s -p --cksum adler32 "$f" "$B/$f"; then echo "$(md5sum "$f" | cut -d' ' -f1)  $(stat -c %s "$f")  $f" >> "$MAN"
  else echo "FAIL $f"; fail=1; fi
done < <(find gallery campaigns -type f | sort)
for d in gallery campaigns/desy_may2025/metadata campaigns/desy_dec2025/metadata campaigns/cern_oct2025_ce/metadata campaigns/cern_oct2025_suitcase/metadata campaigns/cern_jun2026/metadata; do
  echo "$d: staged $(find $d -type f | wc -l), archive $(eos root://cmseos.fnal.gov find -f /eos/uscms/store/user/murtazas/etroc_tb_results/$d | wc -l)"
done
echo "exit $fail"
