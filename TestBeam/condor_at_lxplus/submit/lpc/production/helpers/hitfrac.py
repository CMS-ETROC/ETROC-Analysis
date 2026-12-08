"""Per-board hit fractions of one run, from its decoded step-4 feathers.

usage: python hitfrac.py <hits dir> <run_key> [n_files]
Reads up to n_files (default 10) loop_*.feather files spread evenly over the run.
Per file: triggers = max(evt)+1 (decoding.py increments evt also for triggers with no
hit), events_with_hits = number of distinct evt. Per board b:
  frac_trig_b = sum over files of (#distinct evt with a hit on b) / sum of triggers
  frac_hit_b  = same numerator / sum of events_with_hits
Prints one CSV line: run_key,n_files,triggers,events_with_hits,frac_trig_0..3,frac_hit_0..3
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from natsort import natsorted

hits_dir, run_key = Path(sys.argv[1]), sys.argv[2]
n = int(sys.argv[3]) if len(sys.argv) > 3 else 10
files = natsorted(hits_dir.glob('loop_*.feather'))
if len(files) > n:
    files = [files[i] for i in np.linspace(0, len(files) - 1, n).round().astype(int)]
trig = ev = 0
num = {b: 0 for b in range(4)}
for f in files:
    df = pd.read_feather(f, columns=['evt', 'board'])
    if df.empty:
        continue
    trig += int(df['evt'].max()) + 1
    ev += df['evt'].nunique()
    for b, g in df.groupby('board'):
        num[int(b)] = num.get(int(b), 0) + g['evt'].nunique()
ft = [num[b] / trig if trig else float('nan') for b in range(4)]
fh = [num[b] / ev if ev else float('nan') for b in range(4)]
print(','.join([run_key, str(len(files)), str(trig), str(ev)] + [f'{x:.3f}' for x in ft + fh]))
