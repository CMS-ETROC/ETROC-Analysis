#!/usr/bin/env python3
"""clear_after_extract.py [--dry] [--once] [--only <campaign>/<run>]

2026-11-12. The user's approval ("Yes, remove them"): a newly processed run's own hits and merged files may be
removed once its extract is verified. For every run of the stage-1 daemon whose state.json says stage 'complete'
and extract_complete, this re-checks the extract (all step-8 jobs exit 0; per combo as many parquet files on EOS as
merged files were counted, no "Nothing saved", nothing missing; every parquet file non-empty with the parquet magic
at both ends and a sane footer length; events merged == events decoded) and then removes, file by file through the
eos console, loop_N.feather in <run>/hits and in <run>/merged_nN. Nothing else is touched: no folder is removed,
other entries of those folders stay, state.json is only read. A run that fails a check is kept and logged once.
Log: removed_after_extract.log, table: removed_after_extract.csv. Stop: touch CLEAR_STOP. --dry: print only.
2026-11-16: a run whose state.json has eos_base 'group' lives under GROOT (the group working area, the user's yes of
2026-11-16); every other run under ROOT. Same checks and the same file pattern in both."""
import csv, json, os, re, struct, subprocess, sys, time
from pathlib import Path

S = Path('/uscms_data/d3/murtazas/stage1_all')
ROOT = '/eos/uscms/store/user/murtazas/bias_scans_2026-11'
GROOT = '/eos/uscms/store/user/lpcmtdstudies/murtazas/etroc_reanalysis_2026-11'
OKPATH = re.compile('^(' + re.escape(ROOT) + '|' + re.escape(GROOT) + r')/[A-Za-z0-9_]+/[A-Za-z0-9_]+/(hits|merged_n\d+)/loop_\d+\.feather$')
LOOP = re.compile(r'^loop_\d+\.feather$')
ENV = dict(os.environ, EOS_MGM_URL='root://cmseos.fnal.gov', KRB5CCNAME='FILE:/tmp/krb5cc_58548_stage1',
           X509_USER_PROXY='/uscms_data/d3/murtazas/x509_proxy.pem')
DRY = '--dry' in sys.argv
ONCE = DRY or '--once' in sys.argv
ONLY = sys.argv[sys.argv.index('--only') + 1] if '--only' in sys.argv else None
said = set()


def log(msg, once_key=None):
    if once_key is not None:
        if once_key in said:
            return
        said.add(once_key)
    line = time.strftime('%F %T ') + msg
    print(line, flush=True)
    if not DRY:
        with open(S / 'removed_after_extract.log', 'a') as f:
            f.write(line + '\n')


def parquet_ok(p):
    try:
        n = os.path.getsize(p)
        if n < 12:
            return False
        with open(p, 'rb') as f:
            head = f.read(4)
            f.seek(n - 8)
            tail = f.read(8)
        flen = struct.unpack('<I', tail[:4])[0]
        return head == b'PAR1' and tail[4:] == b'PAR1' and 0 < flen <= n - 12
    except (OSError, struct.error):
        return False


def check(st, eos):
    """None when the extract is verified, else the reason to keep the run's files."""
    if st.get('stage') != 'complete' or st.get('extract_complete') is not True:
        return 'state is not complete'
    m = re.match(r'^(\d+) jobs, (\d+) exit 0$', str(st.get('s8_jobs', '')))
    if not m or m.group(1) != m.group(2) or int(m.group(1)) == 0:
        return f's8_jobs is {st.get("s8_jobs")!r}'
    combos = st.get('s8_combos') or []
    ex = st.get('extract') or {}
    if not combos or set(combos) != set(ex):
        return 'extract table does not match the combos'
    counts = {v.get('merged') for v in ex.values()}
    if len(counts) != 1:
        return 'merged counts differ between combos'
    nmerged = counts.pop()
    if not nmerged:
        return 'no merged files counted'
    for c in combos:
        v = ex[c]
        if v.get('missing') != 0 or v.get('nothing_saved') != 0 or v.get('extract') != nmerged:
            return f'combo {c}: {v}'
    if (st.get('merge_n') or 1) > 1 and (st.get('events_merged') is None or st.get('events_merged') != st.get('events_decoded')):
        return f'events merged {st.get("events_merged")} != decoded {st.get("events_decoded")}'
    for c in combos:
        d = eos / 'extract' / c
        try:
            files = [f for f in os.listdir(d) if f.endswith('.parquet')]
        except OSError as e:
            return f'combo {c}: cannot list ({e.__class__.__name__})'
        if len(files) != nmerged:
            return f'combo {c}: {len(files)} parquet files on EOS, {nmerged} expected'
        bad = [f for f in files if not parquet_ok(d / f)]
        if bad:
            return f'combo {c}: {len(bad)} parquet file(s) fail the file check, e.g. {bad[0]}'
    return None


def targets(st, eos):
    folders = ['hits']
    md = st.get('merged_dir')
    if md and md != 'hits' and re.match(r'^merged_n\d+$', md):
        folders.append(md)
    out = []
    for fo in folders:
        d = eos / fo
        try:
            entries = os.listdir(d)
        except OSError:
            entries = []
        names = sorted(f for f in entries if LOOP.match(f))
        size = 0
        for f in names:
            try:
                size += os.path.getsize(d / f)
            except OSError:
                pass
        out.append((fo, d, names, size, len(entries) - len(names)))
    return out


def eos_ls(d):
    r = subprocess.run(['eos', 'ls', str(d)], text=True, capture_output=True, env=ENV, timeout=600)
    return [l for l in r.stdout.splitlines() if l.strip()]


def eos_rm(paths):
    for p in paths:
        if not OKPATH.match(p):
            raise SystemExit(f'refusing a path outside the pattern: {p}')
    r = subprocess.run(['eos'], input=''.join(f'rm {p}\n' for p in paths), text=True, capture_output=True, env=ENV, timeout=7200)
    return r.returncode, (r.stdout + r.stderr).strip()[-160:]


def run_once():
    for sf in sorted(S.glob('runs/*/*/state.json')):
        camp, run = sf.parts[-3], sf.parts[-2]
        if ONLY and f'{camp}/{run}' != ONLY:
            continue
        try:
            st = json.loads(sf.read_text())
        except Exception:
            continue
        if st.get('stage') != 'complete':
            continue
        eos = Path(GROOT if st.get('eos_base') == 'group' else ROOT) / camp / run
        tg = [t for t in targets(st, eos) if t[2]]
        if not tg:
            continue
        why = check(st, eos)
        if why:
            log(f'KEEP {camp}/{run}: {why}', once_key=f'{camp}/{run}:{why}')
            continue
        for fo, d, names, size, other in tg:
            if DRY:
                log(f'would remove {camp}/{run}/{fo}: {len(names)} files, {size / 1e9:.2f} GB (other entries that stay: {other})')
                continue
            rc, out = eos_rm([f'{d}/{n}' for n in names])
            left = len([f for f in eos_ls(d) if LOOP.match(f)])
            log(f'{camp}/{run}/{fo}: removed {len(names) - left} of {len(names)} files, {size / 1e9:.2f} GB (extract verified)'
                + (f'  LEFT {left} (eos rc {rc}: {out})' if left else ''))
            new = not (S / 'removed_after_extract.csv').exists()
            with open(S / 'removed_after_extract.csv', 'a') as f:
                w = csv.writer(f)
                if new:
                    w.writerow(['time', 'campaign', 'run', 'folder', 'files_before', 'files_left', 'bytes'])
                w.writerow([time.strftime('%F %T'), camp, run, str(d), len(names), left, size])


while True:
    run_once()
    if ONCE or (S / 'CLEAR_STOP').exists():
        break
    time.sleep(600)
