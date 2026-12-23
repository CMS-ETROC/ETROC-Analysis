#!/bin/bash
# Archive one analysis chain's results to LPC EOS so the numbers can be re-read later.
#
#   archive_chain.sh <dir holding final_*/ and bootstrap_*/> <campaign> [label ...]
#
# For every label whose step-13 folder holds resolution tables (or only the labels given):
#   $BASE/campaigns/<campaign>/step13/final_<label>/...        verbatim (tables, event counts, quote files, maps)
#   $BASE/campaigns/<campaign>/step12/bootstrap_<label>.tar.gz  one tarball per run: the step-12 outputs are tens of
#                                                                thousands of small files, too many for the EOS file
#                                                                quota as loose files
# STEP13_ONLY=1 skips the step-12 tarballs (used when only the step-13 folders were staged complete).
# STEP12_ONLY=1 skips the step-13 copies (used when the step-13 folders are already archived).
# Every copy is verified end to end by xrdcp --cksum adler32 (source checksum against the EOS checksum).
# Appends "md5  bytes  path-under-BASE" lines to $MANIFEST_DIR/<campaign>.md5. The only delete is the
# scratch tarball this script made in $STAGE, after its verified copy.
set -u
SRC=$1; CAMP=$2; shift 2
ONLY=" $* "
EOSHOST=${EOSHOST:-cmseos.fnal.gov}
BASE=${BASE_EOS:-/store/user/murtazas/etroc_tb_results}
STAGE=${STAGE:-/uscms_data/d3/murtazas/gallery/stage}
MANIFEST_DIR=${MANIFEST_DIR:-/uscms_data/d3/murtazas/gallery/manifests}
mkdir -p "$STAGE" "$MANIFEST_DIR"
MAN=$MANIFEST_DIR/$CAMP.md5
cd "$SRC" || exit 1
fail=0
put() {  # put <local file> <path under BASE>
  if xrdcp -f -s -p --cksum adler32 "$1" "root://$EOSHOST/$BASE/$2"; then
    echo "$(md5sum "$1" | cut -d' ' -f1)  $(stat -c %s "$1")  $2" >> "$MAN"
  else
    echo "FAIL $1"; fail=1
  fi
}
for f in final_*; do
  lab=${f#final_}
  [ "$ONLY" != "  " ] && [[ "$ONLY" != *" $lab "* ]] && continue
  ls "$f"/resolution_table_*.csv >/dev/null 2>&1 || continue
  n=0
  if [ "${STEP12_ONLY:-0}" != 1 ]; then
    while IFS= read -r file; do
      put "$file" "campaigns/$CAMP/step13/$file"; n=$((n+1))
    done < <(find "$f" -type f | sort)
  fi
  b=bootstrap_$lab; nb=0
  if [ -d "$b" ] && [ "${STEP13_ONLY:-0}" != 1 ]; then
    nb=$(find "$b" -type f | wc -l)
    tarf=$STAGE/${CAMP}__$b.tar.gz
    tar czf "$tarf" "$b" && put "$tarf" "campaigns/$CAMP/step12/$b.tar.gz"
    rm -f "$tarf"
  fi
  echo "done $lab: step13 $n files, step12 tarball of $nb files"
done
echo "exit $fail"
exit $fail
