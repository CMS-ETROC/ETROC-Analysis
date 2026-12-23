#!/bin/bash
# 2026-11-12: one read-only status snapshot of the chains every 30 min into status_history.log. Stop: touch gallery/STATUS_STOP
G=/uscms_data/d3/murtazas/gallery
export KRB5CCNAME=FILE:/tmp/krb5cc_58548_mac3 X509_USER_PROXY=/uscms_data/d3/murtazas/x509_proxy.pem
while [ ! -e $G/STATUS_STOP ]; do bash $G/status_snapshot.sh >> $G/status_history.log 2>&1; sleep 1800; done
