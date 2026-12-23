"""Step 5 on the leading hits files only, at a small group size, for the subset recipe (round 10).

Takes the first M step-4 hits files of a run in merge_feathers.py's own order (natsorted loop_*.feather, merged_/new_ names
excluded), cuts them into consecutive groups of n, and writes each group with merge_feathers.process_single_group (the
chain's own merge: evt offsets so events stay distinct) to <run dir>/merged_sub/loop_<i>.feather. merged_hits/ is not touched.
usage: python merge_sub.py <run dir on EOS> <n> <M>
"""
import sys
from pathlib import Path
from natsort import natsorted

sys.path.insert(0, '/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam/condor_at_lxplus/utils')
from merge_feathers import process_single_group

d, n, M = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
hits = natsorted(f for f in (d / 'hits').glob('loop_*.feather') if not (f.name.startswith('merged_') or f.name.startswith('new_')))[:M]
out = d / 'merged_sub'
out.mkdir(exist_ok=True)
groups = [hits[i:i + n] for i in range(0, len(hits), n)]
for idx, g in enumerate(groups):
    if (out / f'loop_{idx}.feather').exists():
        continue
    ok, info = process_single_group(idx, g, out)
    if not ok:
        sys.exit(f'group {idx} failed: {info}')
print(f'{d.name}: {len(hits)} hits files -> {len(groups)} merged_sub files of n={n} '
      f'({", ".join(f.name for f in groups[0])} ... {", ".join(f.name for f in groups[-1])})')
