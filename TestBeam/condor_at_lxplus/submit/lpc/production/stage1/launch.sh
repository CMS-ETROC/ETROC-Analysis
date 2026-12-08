#!/bin/bash
# launch.sh <list file> [...]: start the stage-1 daemon detached on this node (never cmslpc363), with its own
# Kerberos cache /tmp/krb5cc_58548_stage1 (copied from this session's cache) and the shared proxy.
set -e
S=/uscms_data/d3/murtazas/stage1_all
case "$(hostname -s)" in cmslpc363) echo "refusing to run on cmslpc363"; exit 1;; esac
src=$(klist 2>/dev/null | sed -n 's/^Ticket cache: FILE://p')
if [ -n "$src" ] && [ "$src" != /tmp/krb5cc_58548_stage1 ]; then cp "$src" /tmp/krb5cc_58548_stage1; chmod 600 /tmp/krb5cc_58548_stage1; fi
source /uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_stage1 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
cd $S
rm -f $S/STOP
setsid nohup nice -n 19 python3 $S/stage1_daemon.py run "$@" >> $S/daemon.out 2>&1 < /dev/null &
echo "started pid $! on $(hostname -s)"
