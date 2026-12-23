"""Rows for the round-9 DESY Dec 2025 runs -> work/bias_scans/desy_dec2025/MAPPING_round9.md (the campaign-1 MAPPING.md stays as is).
Per run: yaml HV/roles/angle, raw files/GB, decoded GB/files (hits, status, merged, extract), events (merge check), hit fraction per
board, median ToT/CAL per board (tot_check on loop_0 of the four step-8 combos, if complete), trigger board, k (subset_k_dec.json),
merged == hits.  usage: python dec_mapping.py run38 run39 ..."""
import csv, json, os, re, subprocess, sys
from pathlib import Path
import yaml

W = Path('/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain/desy_dec2025')
Y = '/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam/board_configs_yaml/DESY_TB_2025Dec_BlackBox.yaml'
RAW = Path('/eos/uscms/store/user/lpcmtdstudies/desy_tb_data_Dec2025_blackbox')
E = Path('/eos/uscms/store/user/murtazas/bias_scans_2026-11/desy_dec2025')
cfg = yaml.safe_load(open(Y))
hf = {r['run_key']: r for r in csv.DictReader(open(W / 'hitfrac.csv'))}
tc = {}
if (W / 'tot_check_dec.csv').exists():
    for r in csv.DictReader(open(W / 'tot_check_dec.csv')):
        tc[(r['run_key'], int(r['board_idx']))] = r
sk = json.load(open(W / 'subset_k_dec.json')) if (W / 'subset_k_dec.json').exists() else {}
ALL = os.listdir(RAW)


def rawdir(run):
    n = run[3:]
    if len(n) == 1:                       # run0 ... run4: early runs named runN-<date>-...
        pat = re.compile(rf'run{n}-')
    else:                                 # run02 ... run51: run_NN_beam_...
        pat = re.compile(rf'run_{int(n):02d}_beam')
    hits = [d for d in ALL if pat.match(d)]
    assert len(hits) == 1, (run, hits)
    return hits[0]


def size(p):
    if not p.exists(): return 0.0, 0
    fs = [f for f in p.rglob('*') if f.is_file()]
    return sum(f.stat().st_size for f in fs) / 1e9, len(fs)


rows = ['| run | raw dir | HV b0/b1/b2/b3 | roles | angle | raw files / GB | hits / status / merged / extract (GB, files) | events (M) | '
        'hit frac b0/b1/b2/b3 | ToT b0/b1/b2/b3 | CAL b0/b1/b2/b3 | trigger | k | merged == hits |', '|' + '---|' * 14]
for run in sys.argv[1:]:
    b = cfg[run]; d = rawdir(run)
    raw = RAW / d; nraw = len(list(raw.glob('*_CE.dat'))); graw = size(raw)[0]
    dec = ' / '.join('%.1f, %d' % size(E / run / x) for x in ('hits', 'status', 'merged_hits', 'extract'))
    mc = W / f'merge_check_{run}.txt'; ev = '-'; eq = '-'
    if mc.exists():
        m = re.search(r'events hits (\d+) merged (\d+).*RESULT (\w+)', mc.read_text().splitlines()[-1])
        if m: ev = '%.1f' % (int(m.group(1)) / 1e6); eq = m.group(3).lower()
    h = hf.get(run); f = [float(h[f'ft{i}']) for i in range(4)] if h else None
    tr = max(range(4), key=lambda i: f[i]) if f else '-'
    ytr = [i for i in range(4) if b[i]['role'] == 'trig'][0]
    tots = '/'.join(str(int(float(tc[(run, i)]['median_tot']))) if (run, i) in tc else '-' for i in range(4))
    cals = '/'.join(str(int(float(tc[(run, i)]['median_cal']))) if (run, i) in tc else '-' for i in range(4))
    rows.append(f"| {run} | `{d}` | {'/'.join(str(b[i]['HV']) for i in range(4))} | {'/'.join(b[i]['role'] for i in range(4))} | "
                f"{b[0].get('angle', '-')} | {nraw} / {graw:.1f} | {dec} | {ev} | "
                + ('/'.join(f'{x:.3f}' for x in f) if f else '-') + f" | {tots} | {cals} | board {tr} (yaml {ytr}) | "
                f"{sk.get(run, {}).get('k', '-')} | {eq} |")
out = Path('/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/bias_scans/desy_dec2025/MAPPING_round9.md')
out.write_text('# DESY Dec 2025 blackbox - round-9 runs (stage 1)\n\n' + '\n'.join(rows) + '\n')
print('\n'.join(rows))
