#!/bin/bash
# extract_dir.sh <campaign> <run>: the step-8 extract folder of a stage-1 run, from the stage-1 daemon's own record.
# state.json eos_base "group" (runs admitted from 2026-11-16 with NEWBASE) = the group working area; anything else,
# including runs without a stage-1 state (CERN Oct 2025, run by the LPC agent's daemon), = the user area.
st=/uscms_data/d3/murtazas/stage1_all/runs/$1/$2/state.json
if grep -qs '"eos_base": "group"' "$st"; then
  echo /eos/uscms/store/user/lpcmtdstudies/murtazas/etroc_reanalysis_2026-11/$1/$2/extract
else
  echo /eos/uscms/store/user/murtazas/bias_scans_2026-11/$1/$2/extract
fi
