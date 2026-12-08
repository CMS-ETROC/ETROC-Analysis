"""Median TOT and CAL code per board per run, from step-8 (extract) parquets.

usage: python tot_check.py <campaign> <yaml path> <out csv> <run_key> [<run_key> ...]
Per run: reads <EOS>/<campaign>/<run_key>/extract/<combo>/<run_key>_loop_0.parquet for each of the
four combos; columns are named by role (tot_<role>, cal_<role>), the role -> board map comes from
the yaml block of the run. Per board, the rows of every combo containing it are pooled (an event
can appear in more than one combo). Medians are of the raw codes; n_hits = pooled rows.
"""
import sys
from pathlib import Path

import pandas as pd
import yaml

camp, ypath, out, runs = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
cfg = yaml.safe_load(open(ypath))
base = Path('/eos/uscms/store/user/murtazas/bias_scans_2026-11') / camp
rows = []
for run in runs:
    blk = cfg[run]
    role_of = {b: blk[b]['role'] for b in range(4)}
    pooled = {b: {'tot': [], 'cal': []} for b in range(4)}
    for combo_dir in sorted((base / run / 'extract').iterdir()):
        f = combo_dir / f'{run}_loop_0.parquet'
        if not f.is_file():
            raise FileNotFoundError(f)
        df = pd.read_parquet(f)
        for b in range(4):
            r = role_of[b]
            if f'tot_{r}' in df.columns:
                pooled[b]['tot'].append(df[f'tot_{r}'])
                pooled[b]['cal'].append(df[f'cal_{r}'])
    for b in range(4):
        tot = pd.concat(pooled[b]['tot']); cal = pd.concat(pooled[b]['cal'])
        rows.append(dict(run_key=run, board_idx=b, chip=blk[b]['short'], yaml_hv=blk[b]['HV'],
                         median_tot=float(tot.median()), median_cal=float(cal.median()), n_hits=len(tot)))
pd.DataFrame(rows).to_csv(out, index=False)
print(pd.DataFrame(rows).pivot(index='run_key', columns='board_idx', values=['yaml_hv', 'median_tot', 'median_cal']).to_string())
