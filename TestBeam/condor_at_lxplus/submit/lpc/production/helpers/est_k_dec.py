"""Subset size k for DESY Dec 2025 blackbox runs, the campaign-4 rule (first k merged files, ~5,000 post-cut events per track).

Survival per BOARD SET (combo labels differ between runs because roles differ): (events in the full-statistics step-11 tables
bias_scans_mac/chain/desy_dec2025/final_<ref>/nevt_<combo>_tracks.csv) / (step-8 extract rows of all files of that combo on EOS),
pooled over the reference runs run1 and run2 (run0's step-11 tables use trig0 labels while its EOS extract carries the yaml roles,
so they do not belong to the same extract and run0 is not used). Caveat: in combos without a ref board the TOA window sits on
the trig board, which is board 0 in run1/run2 and board 3 in runs 38-43; the survival of those board sets is approximate.
Then as est_k_may.py: pred_mean = mean over the pooled tracks with >= 100 scaled events, pred_min_med300 = smallest per-combo median
over tracks >= 300, k = prefix with pred_mean nearest 5,000.
usage: python est_k_dec.py <out.json> <run> [<run> ...]
"""
import csv, glob, json, re, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from natsort import natsorted

E = Path('/eos/uscms/store/user/murtazas/bias_scans_2026-11/desy_dec2025')
M = Path('/uscms_data/d3/murtazas/bias_scans_mac/chain/desy_dec2025')
REFS = ['run1', 'run2']
out, runs = sys.argv[1], sys.argv[2:]


def boards(label):
    return frozenset(int(x) for x in re.findall(r'[a-z]+(\d)', label))


EXT = __import__('os').environ.get('EXTRACT_DIR', 'extract')   # extract_sub for the round-10 small-group unit (target runs only)


def files(run, combo, ext=None):
    return natsorted((E / run / (ext or 'extract') / combo).glob(f'{run}_loop_*.parquet'))


def counts(fs):
    cnt = np.zeros(65536, dtype=np.int64)
    for f in fs:
        cnt += np.bincount(pq.read_table(f, columns=['track_id']).column('track_id').to_numpy(), minlength=65536)
    return cnt[cnt > 0]


ev = {}; rows = {}
for r in REFS:
    for cd in (E / r / 'extract').iterdir():
        b = boards(cd.name)
        rows[b] = rows.get(b, 0) + sum(pq.ParquetFile(f).metadata.num_rows for f in files(r, cd.name))
        ev[b] = ev.get(b, 0) + sum(float(x['nevt']) for f in glob.glob(str(M / f'final_{r}' / f'nevt_{cd.name}_tracks.csv'))
                                   for x in csv.DictReader(open(f)))
S = {b: ev[b] / rows[b] for b in rows}
print('survival per board set (run1+run2):', {''.join(map(str, sorted(b))): round(v, 3) for b, v in S.items()}, flush=True)
res = {}
for run in runs:
    combos = sorted(d.name for d in (E / run / EXT).iterdir())
    fl = {c: files(run, c, EXT) for c in combos}
    nf = len(fl[combos[0]])
    rows_total = sum(pq.ParquetFile(f).metadata.num_rows for c in combos for f in fl[c])
    lines = []
    for k in range(1, nf + 1):
        per = {c: counts(fl[c][:k]) * S[boards(c)] for c in combos}
        pool = np.concatenate(list(per.values()))
        m = float(pool[pool >= 100].mean()) if (pool >= 100).any() else 0.0
        med = min(float(np.median(v[v >= 300])) if (v >= 300).any() else 0.0 for v in per.values())
        lines.append((k, m, med))
        if m > 7000:
            break
    k, m, med = min(lines, key=lambda x: abs(x[1] - 5000))
    res[run] = dict(k=k, pred_mean=round(m), pred_min_med300=round(med), nfiles=nf, rows_total=int(rows_total),
                    survival='run1+run2 step 11 per board set (bias_scans_mac/chain/desy_dec2025)')
    print(run, 'nfiles', nf, ' '.join(f'k{a}:{b:.0f}/{c:.0f}' for a, b, c in lines), '-> k =', k, flush=True)
json.dump(res, open(out, 'w'), indent=1)
