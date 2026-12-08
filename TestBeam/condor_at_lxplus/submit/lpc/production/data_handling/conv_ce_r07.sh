#!/bin/bash
W=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11
cd /uscms_data/d3/murtazas/gallery
source $W/TestBeam/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
python convert_chain.py --utils $W/TestBeam/condor_at_lxplus/utils --chain cern_oct2025_ce=/uscms_data/d3/murtazas/bias_scans_mac3/chain/cern_oct2025_ce -o out/cern_oct2025_ce_r07_boards.csv --pixels out/cern_oct2025_ce_r07_pixels.csv > out/cern_oct2025_ce_r07.log 2>&1
echo "exit $?" >> out/cern_oct2025_ce_r07.log
gzip -f out/cern_oct2025_ce_r07_pixels.csv
