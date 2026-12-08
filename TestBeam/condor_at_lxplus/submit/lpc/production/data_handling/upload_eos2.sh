#!/bin/bash
# Copy the archive README and the campaign digest into the EOS archive (checksum-verified), then write
# MANIFEST_adler32.txt (every file with size and adler32) and copy it in too.
set -u
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
H=root://cmseos.fnal.gov; E=/eos/uscms/store/user/murtazas/etroc_tb_results; B=$H//store/user/murtazas/etroc_tb_results
S=/uscms_data/d3/murtazas/gallery/stage/upload2
MAN=/uscms_data/d3/murtazas/gallery/manifests/readme_and_digest.md5
cd "$S" || exit 1
: > "$MAN"; fail=0
while IFS= read -r f; do
  if xrdcp -f -s -p --cksum adler32 "$f" "$B/$f"; then echo "$(md5sum "$f" | cut -d' ' -f1)  $(stat -c %s "$f")  $f" >> "$MAN"
  else echo "FAIL $f"; fail=1; fi
done < <(find . -type f | sed 's|^\./||' | sort)
echo "digest: staged $(find digest -type f | wc -l), archive $(eos $H find -f $E/digest | wc -l)"
M=/uscms_data/d3/murtazas/gallery/MANIFEST_adler32.txt
eos $H find -f --checksum --size $E | sed "s|^$E/||" | sort > "$M"
echo "manifest lines $(wc -l < "$M"); truncated: $(grep -c truncated "$M")"
xrdcp -f -s --cksum adler32 "$M" "$B/MANIFEST_adler32.txt" || { echo "FAIL manifest"; fail=1; }
eos $H quota /eos/uscms/store/user/murtazas 2>/dev/null | grep murtazas | head -1
echo "exit $fail"
