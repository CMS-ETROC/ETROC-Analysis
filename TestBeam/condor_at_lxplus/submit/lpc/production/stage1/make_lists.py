"""Build the stage-1 list files: <campaign> <yaml> <run key> <raw run directory>, one file per campaign, in the brief's order."""
import os, re, yaml
L = '/eos/uscms/store/user/lpcmtdstudies'
Y = '/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam/board_configs_yaml/'
OUT = '/uscms_data/d3/murtazas/stage1_all/lists/'
W = '/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain/'
notes = []

def keys(yf, pat):
    d = yaml.safe_load(open(Y + yf))
    return [k for k, v in d.items() if isinstance(v, dict) and any(isinstance(x, int) for x in v) and re.fullmatch(pat, k)]

def write(name, camp, yf, pairs):
    with open(OUT + name, 'w') as f:
        for k, d in pairs:
            f.write(f'{camp} {yf} {k} {d}\n')
    notes.append(f'{name}: {len(pairs)} runs')

def by_rule(camp, yf, top, pat, fn, name):
    ds = os.listdir(f'{L}/{top}')
    pairs = []
    for k in keys(yf, pat):
        m = [d for d in ds if fn(k, d)]
        if len(m) == 1:
            pairs.append((k, f'{L}/{top}/{m[0]}'))
        else:
            notes.append(f'  {camp} {k}: {len(m)} matching dirs {m[:3]} -> left out')
    write(name, camp, yf, pairs)

num = lambda k: int(re.search(r'(\d+)$', k).group(1))
# 1. DESY Dec 2025 blackbox: the 37 runs of the round-9 inventory, then runs 38-43 (subset-only so far)
inv = open(W + 'desy_dec2025/inventory_remaining.md').read()
pairs = re.findall(r'^\| (run\d+) \| `([^`]+)`', inv, re.M)
rt = dict(l.split()[:2] for l in open(W + 'desy_dec2025/runs.txt') if l.strip())
pairs += [(k, rt[k]) for k in ['run38', 'run39', 'run40', 'run41', 'run42', 'run43']]
write('01_desy_dec2025_blackbox.txt', 'desy_dec2025', 'DESY_TB_2025Dec_BlackBox.yaml',
      [(k, f'{L}/desy_tb_data_Dec2025_blackbox/{d}') for k, d in pairs])
by_rule('desy_dec2025_greybox', 'DESY_TB_2025Dec_GreyBox_Cooling.yaml', 'desy_tb_data_Dec2025_greybox_cooling', r'run\d+',
        lambda k, d: d.startswith(f'run_{num(k):02d}_'), '02_desy_dec2025_greybox.txt')
# 2. DESY Mar 2025 main suitcase, cooling box
by_rule('desy_mar2025_main', 'DESY_TB_2025Mar_Main.yaml', 'desy_tb_data_Mar2025/main_telescope', r'run\d+',
        lambda k, d: d == f'Run_{num(k)}_reduced', '03_desy_mar2025_main.txt')
by_rule('desy_mar2025_cooling', 'DESY_TB_2025Mar_Cooling.yaml', 'desy_tb_data_Mar2025/cooling_telescope', r'run\d+',
        lambda k, d: d == f'Run_{num(k)}_reduced', '04_desy_mar2025_cooling.txt')
# 3. CERN SPS 2025
by_rule('cern_may2025', 'CERN_TB_2025May.yaml', 'CERN_tb_data_May2025', r'run\d+',
        lambda k, d: d == f'run_{num(k)}', '05_cern_may2025.txt')
by_rule('cern_jul2025_ce', 'CERN_TB_2025Jul_CE.yaml', 'CERN_tb_data_Jul2025_CE', r'run\d+',
        lambda k, d: d == f'physics_run_{num(k)}', '06_cern_jul2025_ce.txt')
by_rule('cern_jul2025_rack', 'CERN_TB_2025Jul_Rack.yaml', 'CERN_tb_data_Jul2025_rack', r'run\d+',
        lambda k, d: d == f'run_{num(k)}', '07_cern_jul2025_rack.txt')
by_rule('cern_jul2025_suitcase', 'CERN_TB_2025Jul_Suitcase.yaml', 'CERN_tb_data_Jul2025_suitcase', r'run\d+',
        lambda k, d: d == f'run_{num(k)}', '08_cern_jul2025_suitcase.txt')
by_rule('cern_sep2025_ce', 'CERN_TB_2025Sep_CE.yaml', 'CERN_tb_data_Sep2025_CE', r'run\d+',
        lambda k, d: d == f'run_{num(k)}', '09_cern_sep2025_ce.txt')
by_rule('cern_sep2025_suitcase', 'CERN_TB_2025Sep_Suitcase.yaml', 'CERN_tb_data_Sep2025_suitcase', r'run\d+',
        lambda k, d: d == f'physrun_{num(k)}', '10_cern_sep2025_suitcase.txt')
# 4. IRRAD Oct-Nov 2025, IRRAD Mar 2026 H2 (T3 has no run blocks), CERN SPS Jul 2026, DESY May 2025 leftovers
by_rule('irrad_octnov2025', 'CERN_Irrad_2025.yaml', 'IRRad_CERN_2025', r'run\d+',
        lambda k, d: d.endswith(f'_run{num(k)}'), '11_irrad_octnov2025.txt')
by_rule('irrad_mar2026_h2', 'CERN_Irrad_2026Mar.yaml', 'IRRad_CERN_2026Mar/H2_telescope', r'run\d+',
        lambda k, d: d.startswith(f'run_{num(k):03d}_'), '12_irrad_mar2026_h2.txt')
by_rule('cern_jul2026', 'CERN_TB_2026Jul.yaml', 'CERN_tb_data_Jul2026', r'run\d+',
        lambda k, d: d.startswith(f'run_{num(k):03d}_'), '13_cern_jul2026.txt')
by_rule('desy_may2025', 'DESY_TB_2025May_main.yaml', 'desy_tb_data_May2025/main_tele', r'run\d+',
        lambda k, d: d in (f'Run_{num(k)}', f'Run_{num(k)}_reduced'), '14_desy_may2025.txt')
print('\n'.join(notes))
