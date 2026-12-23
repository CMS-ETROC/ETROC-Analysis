#!/bin/bash
# launch_redecode.sh <run list>: start the re-decode driver detached on cmslpc319 (beside the stage-1 daemon), with its
# own Kerberos cache /tmp/krb5cc_58548_redecode (copied from this session's ticket) and the shared proxy.
# forward_ticket.sh refreshes that cache on cmslpc319 together with the stage-1 one.
set -e
S=/uscms_data/d3/murtazas/eff_checks_2026-12/redecode
K=/tmp/krb5cc_58548_redecode
[ "$(hostname -s)" = cmslpc319 ] || { echo "run this on cmslpc319"; exit 1; }
[ -n "$1" ] && [ -f "$1" ] || { echo "usage: $0 <run list file>"; exit 1; }
list=$(readlink -f "$1")
[ -e $S/STOP ] && { echo "$S/STOP exists: remove it by hand first"; exit 1; }
src=$(klist 2>/dev/null | sed -n 's/^Ticket cache: FILE://p')
[ -n "$src" ] && klist -s || { echo "no valid Kerberos ticket in this session"; exit 1; }
if [ "$src" != $K ]; then cp "$src" $K.new && chmod 600 $K.new && mv -f $K.new $K; fi
source /uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
export KRB5CCNAME=FILE:$K X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
cd $S
setsid nohup nice -n 19 python3 $S/redecode_daemon.py run "$list" >> $S/redecode_daemon.out 2>&1 < /dev/null &
echo "started pid $! on $(hostname -s); run list $list; ticket $(klist -c $K | awk '/krbtgt/{print "valid to", $3, $4}')"
