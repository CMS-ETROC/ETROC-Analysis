#!/usr/bin/env python3
# c11 preflight (read-only): resolve each planned run as chain_c11.sh does (yaml from the stage-1 lists or the rerun
# table, top-level key present, extract folder with 4 combos holding equal non-zero file counts), and pick one pilot
# per campaign: the run with the median merged-event count. Prints a summary; writes plan_c11.tsv to the given path.
import csv, glob, os, re, statistics, subprocess, sys
OUT = sys.argv[1]
S1 = '/uscms_data/d3/murtazas/stage1_all'
WTY = '/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam/board_configs_yaml'
B = '/uscms_data/d3/murtazas/bias_scans_mac3'
R2 = {'cern_oct2025_ce_r2': ('cern_oct2025_ce', B + '/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2025Oct_CE.yaml',
                             ['run19', 'run20', 'run26', 'run27', 'run28', 'run29', 'run30']),
      'cern_oct2025_suitcase_r2': ('cern_oct2025_suitcase', B + '/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2025Oct_Suitcase.yaml',
                                   ['run8', 'run11', 'run15']),
      'cern_jun2026_r2': ('cern_jun2026', '/uscms_data/d3/murtazas/bias_scans_mac2/ETROC-Analysis/TestBeam/board_configs_yaml/CERN_TB_2026Jun_H6.yaml',
                          ['run033', 'run037', 'run049'])}
# left out now, with the reason (user decisions of 2026-11-27, numbered as in CAMPAIGNS.md)
HOLD = {('desy_dec2025', 'run02'): 'quoted on its current extract by mac5 (decision 3: 42 runs)',
        ('desy_mar2025_cooling', 'run39'): 'decision 6 check first', ('desy_mar2025_cooling', 'run40'): 'decision 6 check first',
        ('irrad_octnov2025', 'run3'): 'decision 5 check first'}
HOLD_CAMP = {'desy_dec2025_greybox': 'decision 4 check first (trigger board from the data)'}
rows = [x for x in csv.DictReader(open(S1 + '/stage1_status.csv'))]
lists = {}
for f in sorted(glob.glob(S1 + '/lists/*.txt')):
    for line in open(f):
        p = line.split()
        if len(p) >= 3 and not line.startswith('#'): lists.setdefault((p[0], p[2]), set()).add(p[1])
c10ce = {os.path.basename(f).split('.')[0] for f in glob.glob(B + '/chain/cern_oct2025_ce/state/run*.s13.done')}
def extract_dir(camp, run):
    return subprocess.run(['/bin/bash', S1 + '/extract_dir.sh', camp, run], capture_output=True, text=True).stdout.strip()
def combos(e):
    try: cs = sorted(os.listdir(e))
    except OSError: return 'missing', 0
    n = [len(os.listdir(os.path.join(e, c))) for c in cs]
    ok = len(cs) == 4 and len(set(n)) == 1 and n[0] > 0
    return ('ok' if ok else 'BAD %s %s' % (cs, n)), (n[0] if n else 0)
plan, held, bad = [], [], []
for x in rows:
    c, r = x['campaign'], x['run']
    if str(x['extract_complete']).lower() not in ('1', 'true', 'yes'): held.append((c, r, 'stage 1 parked')); continue
    if c in HOLD_CAMP: held.append((c, r, HOLD_CAMP[c])); continue
    if (c, r) in HOLD: held.append((c, r, HOLD[(c, r)])); continue
    if c == 'cern_oct2025_ce' and r in c10ce: held.append((c, r, 'quoted by chain_c10')); continue
    ys = lists.get((c, r), set())
    if len(ys) != 1: bad.append((c, r, 'yaml rows %s' % ys)); continue
    plan.append((c, r, os.path.join(WTY, ys.pop()), c, int(float(x['events_merged'] or 0))))
for a, (real, y, runs) in R2.items():
    for r in runs: plan.append((a, r, y, real, 0))
lines, bycamp = [], {}
for c, r, y, real, ev in plan:
    keyok = os.path.exists(y) and any(l.startswith(r + ':') for l in open(y))
    e = extract_dir(real, r); st, nf = combos(e)
    stale = [s for s in glob.glob('%s/chain/%s/state/%s.*' % (B, c, r))]
    if not keyok or st != 'ok' or stale: bad.append((c, r, 'key %s, extract %s, existing state %d' % (keyok, st, len(stale))))
    lines.append([c, r, os.path.basename(y), e, nf, ev]); bycamp.setdefault(c, []).append((ev, nf, r))
pilots = {}
for c, v in bycamp.items():
    v = sorted(v); pilots[c] = v[(len(v) - 1) // 2][2]
with open(OUT, 'w') as f:
    f.write('campaign\trun\tyaml\textract\tfiles_per_combo\tevents_merged\tpilot\n')
    for l in lines: f.write('\t'.join(map(str, l + [int(pilots[l[0]] == l[1])])) + '\n')
print('planned runs', len(lines), 'in', len(bycamp), 'campaigns; held', len(held), '; problems', len(bad))
for c in sorted(bycamp): print('  %-26s %3d runs, pilot %s' % (c, len(bycamp[c]), pilots[c]))
print('held:'); [print('  ', *h) for h in held]
print('problems:'); [print('  ', *b) for b in bad]
