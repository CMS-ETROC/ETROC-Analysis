#!/bin/bash
# 2026-11-11: desy_may2025 board/pixel tables with the 10 quoted PT_NH8 runs added to the campaign-4 labels
W=/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11
cd /uscms_data/d3/murtazas/gallery
source $W/TestBeam/condor_at_lxplus/envs/load_python39.sh >/dev/null 2>&1
L="run32_sub run33_sub run34_sub run35_sub run36_sub run37_sub run38_sub run39_sub run40_sub run41_sub run42_sub run43_sub run44_sub run45_sub run46 run46_sub run4_sub run5_sub run6_sub run7_sub run8_sub run9_sub run10_sub run11_sub run14_sub run15_sub"
python convert_chain.py --utils $W/TestBeam/condor_at_lxplus/utils --chain desy_may2025=/uscms_data/d3/murtazas/bias_scans_mac4/chain/desy_may2025 -o out/desy_may2025_r2_boards.csv --pixels out/desy_may2025_r2_pixels.csv --only $L > out/desy_may2025_r2.log 2>&1
echo "exit $?" >> out/desy_may2025_r2.log
gzip -f out/desy_may2025_r2_pixels.csv
