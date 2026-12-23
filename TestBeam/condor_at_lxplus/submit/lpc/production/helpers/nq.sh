#!/bin/bash
# my idle+running+held job count over all LPC schedds
condor_q -totals 2>&1 | grep "Total for murtazas" | sed 's/.*removed, //' | awk '{n+=$1+$3+$5} END{print n+0}'
