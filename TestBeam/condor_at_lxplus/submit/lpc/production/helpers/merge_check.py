"""merged == hits check for one decoded run (step 5 output vs step 4 output).

Rebuilds the merge groups with utils/merge_feathers.py's own get_balanced_sequential_groups (natsorted hits/loop_*.feather,
excluding merged_/new_ names, -n 10, as merge_feathers.py does), and per merged file compares:
  rows   = sum of the group's hits rows (parquet/feather metadata via pyarrow)
  events = sum over the group of distinct evt per hits file  vs  distinct evt in the merged file
           (merge_feathers offsets evt per file so events stay distinct; empty files add none).
usage: python merge_check.py <run dir on EOS> [n_merge=10]   -> prints per-file mismatches and totals; exit 1 on any mismatch
"""
import sys
from pathlib import Path
import pyarrow.feather as pf
from natsort import natsorted

sys.path.insert(0, '/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam/condor_at_lxplus/utils')
from merge_feathers import get_balanced_sequential_groups

d = Path(sys.argv[1]); n = int(sys.argv[2]) if len(sys.argv) > 2 else 10
hits = natsorted(f for f in (d / 'hits').glob('loop_*.feather') if not (f.name.startswith('merged_') or f.name.startswith('new_')))
groups = get_balanced_sequential_groups(hits, n)
merged = natsorted((d / 'merged_hits').glob('loop_*.feather'))
bad = 0; tr_h = tr_m = te_h = te_m = 0
if len(groups) != len(merged):
    print(f'group count {len(groups)} != merged files {len(merged)}'); bad += 1
for idx, g in enumerate(groups):
    rh = eh = 0
    for f in g:
        t = pf.read_table(f, columns=['evt'])
        rh += t.num_rows; eh += len(set(t.column('evt').to_numpy()))
    m = d / 'merged_hits' / f'loop_{idx}.feather'
    if not m.exists():
        bad += 1; tr_h += rh; te_h += eh; print(f'MISSING merged {m.name} (hits rows {rh} events {eh})'); continue
    t = pf.read_table(m, columns=['evt']); rm = t.num_rows; em = len(set(t.column('evt').to_numpy()))
    tr_h += rh; tr_m += rm; te_h += eh; te_m += em
    if rh != rm or eh != em:
        bad += 1; print(f'MISMATCH loop_{idx}: hits rows {rh} events {eh} vs merged rows {rm} events {em}')
print(f'{d.name}: hits files {len(hits)} in {len(groups)} groups; merged files {len(merged)}; rows hits {tr_h} merged {tr_m}; '
      f'events hits {te_h} merged {te_m}; per-file mismatches {bad}; RESULT {"EQUAL" if bad == 0 else "DIFFERENT"}')
sys.exit(1 if bad else 0)
