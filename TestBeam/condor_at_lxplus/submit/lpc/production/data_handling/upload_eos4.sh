#!/bin/bash
# After the suitcase step-12 tarballs: check them against the lxplus manifest, copy the updated archive README,
# then rewrite MANIFEST_adler32.txt (every file with size and adler32) and copy it in.
set -u
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
H=root://cmseos.fnal.gov; E=/eos/uscms/store/user/murtazas/etroc_tb_results; B=$H//store/user/murtazas/etroc_tb_results
G=/uscms_data/d3/murtazas/gallery; fail=0
# 1. suitcase step-12 tarballs: names and sizes on EOS against the lxplus manifest (md5  size  name)
eos $H ls -l $E/campaigns/cern_oct2025_suitcase/step12 | awk '{print $NF, $5}' | sort > $G/stage/suitcase_s12_eos.txt
grep /step12/ $G/manifests/cern_oct2025_suitcase.md5 | awk '{n=$3; sub(".*/","",n); print n, $2}' | sort > $G/stage/suitcase_s12_man.txt
echo "suitcase step12: eos $(wc -l < $G/stage/suitcase_s12_eos.txt), manifest $(wc -l < $G/stage/suitcase_s12_man.txt)"
if diff $G/stage/suitcase_s12_eos.txt $G/stage/suitcase_s12_man.txt >/dev/null; then echo "names and sizes match"; else echo "MISMATCH"; diff $G/stage/suitcase_s12_eos.txt $G/stage/suitcase_s12_man.txt | head; fail=1; fi
# 2. README
xrdcp -f -s --cksum adler32 $G/stage/README.md "$B/README.md" && echo "README copied" || { echo "FAIL README"; fail=1; }
# 3. manifest of everything
M=$G/MANIFEST_adler32.txt
eos $H find -f --checksum --size $E | sed "s|^$E/||" | sort > "$M"
echo "manifest lines $(wc -l < "$M"); truncated: $(grep -c truncated "$M")"
xrdcp -f -s --cksum adler32 "$M" "$B/MANIFEST_adler32.txt" || { echo "FAIL manifest"; fail=1; }
eos $H quota /eos/uscms/store/user/murtazas 2>/dev/null | grep murtazas | head -1
echo "exit $fail"
