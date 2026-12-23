#!/bin/bash
# 2026-11-12: copy the etroc3 disk backup from the user area to the MTD group area (user's yes to option 1).
# Copy only; the source is deleted later through the delete gate, after this log shows OK for every file.
export X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
S=/store/user/murtazas/etroc3_disks_backup_2026-09-08
D=/store/group/lpcmtdstudies/murtazas
R=root://cmseos.fnal.gov
echo "start $(date)"
eos $R mkdir -p /eos/uscms$D || { echo "FAIL mkdir"; exit 1; }
xrdcp -r -s -f --parallel 4 --cksum adler32 $R/$S $R/$D/
echo "xrdcp exit $?"
# verify: same relative paths, sizes and adler32 on both sides
cd /tmp
for f in $(eos $R find -f /eos/uscms$S | sed "s#^/eos/uscms$S/##"); do
  a=$(xrdfs $R query checksum $S/$f | awk '{print $2}'); b=$(xrdfs $R query checksum $D/etroc3_disks_backup_2026-09-08/$f | awk '{print $2}')
  sa=$(xrdfs $R stat $S/$f | awk '/Size/{print $2}'); sb=$(xrdfs $R stat $D/etroc3_disks_backup_2026-09-08/$f | awk '/Size/{print $2}')
  if [ -n "$a" ] && [ "$a" = "$b" ] && [ "$sa" = "$sb" ]; then echo "OK $f $sa $a"; else echo "MISMATCH $f src=$sa/$a dst=$sb/$b"; fi
done
echo "end $(date)"
