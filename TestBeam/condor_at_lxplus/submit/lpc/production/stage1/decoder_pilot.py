"""Decoder pilot (round 11, Part 2): decode ONE small raw file of one physics run per campaign with the chain's
step-4 decoder (core/decoding.py -d <dir> -o loop_0), sequentially at nice 19, scratch under stage1_all/pilot/.
Writes stage1_all/decoder_pilot.md row by row. Removes only its own scratch copies (inside stage1_all)."""
import os, re, shutil, subprocess, sys, time, yaml
import pandas as pd
S = '/uscms_data/d3/murtazas/stage1_all'
L = '/eos/uscms/store/user/lpcmtdstudies'
DEC = '/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam/condor_at_lxplus/core/decoding.py'
Y = '/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam/board_configs_yaml/'
jun_keys = [k for k, v in yaml.safe_load(open(Y + 'DESY_TB_2024Jun.yaml')).items()
            if isinstance(v, dict) and any(isinstance(x, int) for x in v) and re.fullmatch(r'run\d+', k)]
jun_run = f'Run_{int(jun_keys[len(jun_keys) // 2][3:])}' if jun_keys else 'Run_30'
C = [('DESY Dec 2023', 'desy_tb_data_Dec2023/Run_10'), ('DESY Dec 2023 AIDA', 'desy_AIDA_Dec2023/Run_Pair4_AIDA_align0'),
     ('DESY Feb 2024', 'desy_tb_data_Feb2024/DESYFeb2024_Run_20'), ('DESY Apr 2024', 'desy_tb_data_Apr2024/Run_20'),
     ('DESY Apr 2024 AIDA', 'desy_AIDA_Apr2024/ETROC-Data'), (f'DESY Jun 2024 (yaml {jun_run})', f'desy_tb_data_Jun2024/{jun_run}'),
     ('DESY Jun 2024 AIDA', 'desy_AIDA_Jun2024/ETROC-Data'), ('DESY Dec 2024', 'desy_tb_data_Dec2024/Run_10'),
     ('DESY Dec 2024 AIDA station', 'desy_tb_data_AIDA_station_Dec2024/Run_3'), ('CERN Aug 2024', 'CERN_tb_data_Aug2024/Run_5'),
     ('CERN Aug 2024 single board', 'CERN_tb_data_Aug2024_SingleBoard/Run_ET2p01_Bar17_HV250_0'),
     ('CERN Sep 2024 H6', 'CERN_tb_data_Sep2024_OpenAir_H6/Run_10'), ('CERN Sep 2024 H8', 'CERN_tb_data_Sep2024_Suitcase_H8/Run_10'),
     ('DESY Dec 2025 greybox', 'desy_tb_data_Dec2025_greybox_cooling/run_10_beam_20251206_HV240-0x2'),
     ('DESY Mar 2025 main', 'desy_tb_data_Mar2025/main_telescope/Run_30_reduced'),
     ('DESY Mar 2025 cooling', 'desy_tb_data_Mar2025/cooling_telescope/Run_30_reduced'),
     ('CERN May 2025', 'CERN_tb_data_May2025/run_120'), ('CERN Jul 2025 CE', 'CERN_tb_data_Jul2025_CE/physics_run_1'),
     ('CERN Jul 2025 rack', 'CERN_tb_data_Jul2025_rack/run_3'), ('CERN Jul 2025 suitcase', 'CERN_tb_data_Jul2025_suitcase/run_2'),
     ('CERN Sep 2025 CE', 'CERN_tb_data_Sep2025_CE/run_1'), ('CERN Sep 2025 suitcase', 'CERN_tb_data_Sep2025_suitcase/physrun_5'),
     ('CERN IRRAD Oct-Nov 2025', 'IRRad_CERN_2025/IRRAD_beamT1_OS20_m25C_HV220_4e14_0xF_Nov3_11h_Parkedm6_run6'),
     ('CERN IRRAD Mar 2026 H2', 'IRRad_CERN_2026Mar/H2_telescope/run_005_beam_20260306_H2_m25C_180V_17cm_preirrad'),
     ('DESY Dec 2025 greybox (yaml run09)', 'desy_tb_data_Dec2025_greybox_cooling/run_09_beam_20251206_HV180-0x2'),
     ('CERN SPS Jul 2026', 'CERN_tb_data_Jul2026/run_001_beam_20260719_chiller15C_ground_to_DESY_frame')]
RAW = re.compile(r'\.(bin|dat)$')
# pass 2: python decoder_pilot.py largest '<campaign>' ... -> the largest file of the first raw dir, appended as a second table
PASS2 = len(sys.argv) > 1 and sys.argv[1] in ('largest', 'smallest')
LARGEST = PASS2 and sys.argv[1] == 'largest'
if PASS2:
    C = [c for c in C if c[0] in sys.argv[2:]]


def natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r'(\d+)', s)]


def find(d, depth=0):
    """smallest non-empty raw-looking file (.bin/.dat) directly in d, else in its first 3 subdirs (natural order)."""
    ents = sorted(os.scandir(d), key=lambda e: natkey(e.name))
    files = [e for e in ents if e.is_file() and RAW.search(e.name) and e.stat().st_size > 1e5]
    if files:
        return (max if LARGEST else min)(files, key=lambda e: e.stat().st_size).path, [e.name for e in files[:4]], len(files)
    if depth < 3:
        for e in [e for e in ents if e.is_dir() and not re.search(r'histor|figure|log|IVCurve|test', e.name, re.I)][:3]:
            r = find(e.path, depth + 1)
            if r:
                return r
    return None


md = os.path.join(S, 'decoder_pilot.md')
with open(md, 'a' if PASS2 else 'w') as f:
  if PASS2:
    f.write(f'\n## Pass 2 ({sys.argv[1]} raw file of the directory; pass 1 took the smallest, for the 2024 loops the partial last file)\n\n'
            '| campaign | raw file (size) | decoder input | exit | triggers | events | boards | hit fraction b0/b1/b2/b3 | note |\n'
            '|---|---|---|---|---|---|---|---|---|\n')
  else:
    f.write('# Decoder pilot, round 11 (one small raw file per campaign, step-4 decoder on a login node)\n\n'
            f'Decoder: `{DEC}` (worktree of task bias-ni-2026-11), command `python decoding.py -d <dir with the raw file> -o loop_0`, '
            'LCG_104d env, nice 19, timeout 15 min. It reads `file*.bin` (Constellation) or `file*.dat` (CE) in the directory. '
            'A raw file with another name is copied in as `file_0.<ext>` (the only change; noted in the table). '
            'events = distinct evt with a hit; triggers = max(evt)+1; hit fraction = distinct evt with a hit on the board / triggers.\n\n'
            '| campaign | raw file (size) | decoder input | exit | triggers | events | boards | hit fraction b0/b1/b2/b3 | note |\n'
            '|---|---|---|---|---|---|---|---|---|\n')
for camp, rel in C:
    t0 = time.time()
    row = None
    try:
        r = find(os.path.join(L, rel))
    except Exception as e:
        r = None; row = f'| {camp} | `{rel}`: listing failed {type(e).__name__} | | | | | | | |'
    if r is None and row is None:
        row = f'| {camp} | `{rel}`: no .bin/.dat file found (depth 3) | | | | | | | |'
    if row is None:
        path, sample, nfiles = r
        name = os.path.basename(path)
        ext = name.rsplit('.', 1)[1]
        w = os.path.join(S, 'pilot', re.sub(r'\W+', '_', camp))
        job = os.path.join(w, 'job')
        os.makedirs(job, exist_ok=True)
        inname = name if re.match(r'^file.*\.(bin|dat)$', name) else f'file_0.{ext}'
        shutil.copy(path, os.path.join(job, inname))
        p = subprocess.run(f'timeout 900 nice -n 19 python3 {DEC} -d job -o loop_0', shell=True, cwd=w,
                           capture_output=True, text=True)
        tail = ' '.join((p.stdout + p.stderr).strip().splitlines()[-2:])[-160:].replace('|', '/')
        out = [os.path.join(w, x) for x in ('hits/loop_0.feather', 'loop_0.feather') if os.path.exists(os.path.join(w, x))]
        trig = ev = boards = fr = ''
        if out:
            df = pd.read_feather(out[0], columns=['evt', 'board'])
            if len(df):
                trig = int(df['evt'].max()) + 1; ev = df['evt'].nunique()
                g = df.groupby('board')['evt'].nunique()
                boards = ','.join(str(int(b)) for b in g.index)
                fr = '/'.join(f'{g.get(b, 0) / trig:.3f}' for b in range(4))
            else:
                trig = ev = 0
        note = ('renamed to file_0.' + ext + '; ' if inname != name else '') + f'{nfiles} raw files in dir, e.g. {",".join(sample[:2])}'
        if p.returncode != 0 or not out:
            note += f'; decoder: {tail}'
        row = (f'| {camp} | `{rel}/.../{name}` ({os.path.getsize(path) / 1e6:.1f} MB) | {inname} | {p.returncode} | {trig} | {ev} | '
               f'{boards} | {fr} | {note} ({time.time() - t0:.0f} s) |')
        for root, dirs, files in os.walk(w, topdown=False):   # own scratch only
            for x in files:
                os.remove(os.path.join(root, x))
            for x in dirs:
                os.rmdir(os.path.join(root, x))
        os.rmdir(w)
    with open(md, 'a') as f:
        f.write(row + '\n')
if not PASS2:
  with open(md, 'a') as f:
    f.write(f'\nDESY Jun 2024 yaml runs: {" ".join(jun_keys)}\n')
