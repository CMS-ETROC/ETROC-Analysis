"""Subset size k for DESY May 2025 runs, the campaign-4 rule (bias_scans_mac4/chain/desy_may2025/subset_k.json).

Survival per combo s_c = (events in run38's step-11 tables, final_run38_sub/nevt_<c>_*.csv; step 10's raw TOA window 100-500
and the other default cuts applied) / (step-8 extract rows of the first 5 merged files of run38 in that combo; run38's own k = 5).
For a run and a prefix of k merged files: per combo, per-track pre-cut counts (track_id in <run>_loop_*.parquet, natsorted, first k)
times s_c; pred_mean = mean over the pooled tracks with >= 100 scaled events; pred_min_med300 = smallest per-combo median over
tracks with >= 300. k = the prefix whose pred_mean is nearest 5,000.
usage: python est_k_may.py <out.json> <run> [<run> ...]   (output: subset_k.json format)
"""
import csv, glob, json, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from natsort import natsorted

E = Path('/eos/uscms/store/user/murtazas/bias_scans_2026-11/desy_may2025')
M = Path('/uscms_data/d3/murtazas/bias_scans_mac4/chain/desy_may2025')
out, runs = sys.argv[1], sys.argv[2:]


def files(run, combo):
    return natsorted((E / run / 'extract' / combo).glob(f'{run}_loop_*.parquet'))


def counts(fs):
    cnt = np.zeros(65536, dtype=np.int64)
    for f in fs:
        cnt += np.bincount(pq.read_table(f, columns=['track_id']).column('track_id').to_numpy(), minlength=65536)
    return cnt[cnt > 0]


S = {}
for cd in sorted((E / 'run38' / 'extract').iterdir()):
    rows = sum(pq.ParquetFile(f).metadata.num_rows for f in files('run38', cd.name)[:5])
    ev = sum(float(r['nevt']) for f in glob.glob(str(M / 'final_run38_sub' / f'nevt_{cd.name}_*.csv')) for r in csv.DictReader(open(f)))
    S[cd.name] = ev / rows
print('survival per combo (run38):', {c: round(v, 3) for c, v in S.items()}, flush=True)
res = {}
for run in runs:
    combos = sorted(d.name for d in (E / run / 'extract').iterdir())
    fl = {c: files(run, c) for c in combos}
    nf = len(fl[combos[0]])
    rows_total = sum(pq.ParquetFile(f).metadata.num_rows for c in combos for f in fl[c])
    best = None; lines = []
    for k in range(1, nf + 1):
        per = {c: counts(fl[c][:k]) * S[c] for c in combos}
        pool = np.concatenate(list(per.values()))
        m = float(pool[pool >= 100].mean()) if (pool >= 100).any() else 0.0
        med = min(float(np.median(v[v >= 300])) if (v >= 300).any() else 0.0 for v in per.values())
        lines.append((k, m, med))
        if m > 7000:
            break
    k, m, med = min(lines, key=lambda x: abs(x[1] - 5000))
    res[run] = dict(k=k, pred_mean=round(m), pred_min_med300=round(med), nfiles=nf, rows_total=int(rows_total),
                    survival='run38 step 11 per combo')
    print(run, 'nfiles', nf, ' '.join(f'k{a}:{b:.0f}/{c:.0f}' for a, b, c in lines), '-> k =', k, flush=True)
json.dump(res, open(out, 'w'), indent=1)
