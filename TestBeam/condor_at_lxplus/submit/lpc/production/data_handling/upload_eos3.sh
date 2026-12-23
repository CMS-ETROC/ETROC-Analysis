#!/bin/bash
# Copy the gallery refresh of 2026-11-10 (CE runs 27/29 added) into the EOS archive, checksum-verified.
set -u
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
H=root://cmseos.fnal.gov; B=$H//store/user/murtazas/etroc_tb_results
S=/uscms_data/d3/murtazas/gallery/stage/upload3
MAN=/uscms_data/d3/murtazas/gallery/manifests/gallery_refresh_2026-11-10.md5
mkdir -p "$S" && cd "$S" || exit 1
tar -xf /uscms_data/d3/murtazas/gallery/stage/upload3.tar || exit 1
: > "$MAN"; fail=0; n=0
while IFS= read -r f; do
  if xrdcp -f -s -p --cksum adler32 "$f" "$B/$f"; then echo "$(md5sum "$f" | cut -d' ' -f1)  $(stat -c %s "$f")  $f" >> "$MAN"; n=$((n+1))
  else echo "FAIL $f"; fail=1; fi
done < <(find . -type f | sed 's|^\./||' | sort)
echo "copied $n of $(find . -type f | wc -l)"
echo "exit $fail"
