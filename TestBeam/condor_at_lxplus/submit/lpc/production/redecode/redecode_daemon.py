#!/usr/bin/env python3
"""Re-decode driver (eff checks, 2026-12): raw ETROC test-beam data -> decode -> decode verify -> merge -> merge verify.
A cut-down copy of stage1_all/stage1_daemon.py: no steps 6-7, no step 8, no deletable list, no deletes of data.

usage:
  redecode_daemon.py --dry-run [run list]   list every run's raw folder and print the decode plan; no condor, no writes
  redecode_daemon.py run [run list]         main loop (one instance; lock file)
  redecode_daemon.py once [run list]        one tick, then exit (testing)
  redecode_daemon.py unpark <campaign>/<run>   clear a parked run so the next tick retries its stage
Runs: the "<campaign> <run>" lines of RUNLIST (default qual206.txt; a run-list file named after the mode replaces it). Board yaml and raw folder come from stage1_all/lists/*.txt (read only;
lines <campaign> <yaml> <run> <raw dir>) and, for runs not in those lists, from INVENTORY (tsv columns campaign, yaml,
run, raw_dir).

Per run, state lives in runs/<campaign>/<run>/state.json (atomic rewrite) plus markers/<stage>.done files.
Stages: new -> decode -> merge -> complete | parked.
Condor accounting comes only from the job event logs of this driver's own submissions (no schedd history).
No deletes of data. The decode worker removes its own sandbox copy of each raw file after decoding it (the template's
one rm, relative to the condor scratch directory); a template with any other delete, or without that line, parks the run.
Stop: touch STOP (exits after the current tick). Pause: touch PAUSE.
Refuses to start unless PIPE/core/decoding.py (the decoder the jobs transfer) has md5 DECODING_MD5.

Output area: every run writes under GRP/GRP_OUT/<campaign>/<run>/ (the lpcmtdstudies group quota), admitted against the
group quota floors (GRP_FLOOR_*); in-flight reservations are this driver's own only (the stage-1 daemon reserves its own).
"""
import csv
import datetime as dt
import fcntl
import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

S = Path('/uscms_data/d3/murtazas/eff_checks_2026-12/redecode')   # this driver's state, lock, pid, log, status
S1 = Path('/uscms_data/d3/murtazas/stage1_all')                    # the stage-1 daemon's tree: read only
RUNLIST = S / 'qual206.txt'
INVENTORY = S / 'runs_inventory.tsv'
P = Path('/uscms_data/d3/murtazas/ETROC-Analysis-wt-lpcagent-bias-ni-2026-11/TestBeam')
PIPE = P / 'condor_at_lxplus'
YAMLS = P / 'board_configs_yaml'
DECODING_MD5 = 'eda941706c7ae3762a6ed6326b31fb9b'   # PIPE/core/decoding.py (lpc_site.repo_file) the re-decode must run
GRP = Path('/eos/uscms/store/user/lpcmtdstudies/murtazas')   # group working area (the user's yes, 2026-11-16)
GRP_OUT = 'etroc_reanalysis_2026-11/eff_redecode_2026-12'
GRP_QUOTA_NODE = '/eos/uscms/store/user/lpcmtdstudies/'
GRP_QUOTA_GID = 'us_cms'
KRB = '/tmp/krb5cc_58548_redecode'   # own cache on the node the driver runs on (a launch script must copy a ticket in)
PROXY = '/uscms_data/d3/murtazas/x509_proxy.pem'
FENCED = ('/eos/uscms/store/user/jongho', 'eosuser.cern.ch', '/eos/user/')   # raw folders this driver never reads

MAX_JOBS = 300             # idle + running + held of this driver's own submissions; kept low while the stage-1 daemon
                           # (its own 2000) and the stage-2 chains share the schedds (the 11-run pilot needs 133)
MAX_INFLIGHT = 10          # runs between start and complete
GRP_FLOOR_BYTES = 2e12     # group area: always leave the group's other users 2 TB (logical) beyond our estimates
GRP_FLOOR_FILES = 1e6
EST_BYTES_PER_RAW_BYTE = 1.25   # stage-1 value (hits .40 + status .18 + merged .40 + extract <= .2); no extract here
EST_FILES_PER_RAW_FILE = 4.5    # stage-1 value (hits + status/filler + merged N/2 + extract 4 combos x N/2)
MERGE_TARGET_BYTES = 100e6      # merged file ~100 MB: step 8 peaked 7.8 GB at 108 MB (Dec 2025, n=2)
# Decode memory. The worker runs one decoding.py process per raw file, so a job's peak is set by its largest raw file,
# not by its file count (Dec 2025 logs, 179 jobs: 2 files 2207-2294 MB, 10 files 2148-2649 MB, all at ~126 MB).
# Peak RSS by /usr/bin/time -v on the login node, 2026-11-12: CE .dat 126 MB -> 2722 MiB (condor's sampled MemoryUsage
# reported 2299 for that job and misses the transient peak; 4000 MB jobs held for memory at 212, 214 and 277 MB);
# Constellation .bin 20 MB -> 132 MiB.
DEC_BASE_MIB = 92
DEC_MIB_PER_RAW_MB = {'dat': 11.74, 'bin': 7.0}   # 2026-11-13: decoder = lowmem3 (md5 016dd4bf), fit 92.5 + 11.74 x MB
DEC_MARGIN = 1.25
DEC_RUNGS = (2000, 2500, 4000, 6000, 8000, 10000, 12000, 16000, 24000, 36000, 48000)   # 4000 kept for ~126 MB .dat (146 jobs passed there; no start-rate gain seen below 4000)
TICK = 120
NFS_LIMIT_BYTES = 1.8e9

sys.path.insert(0, str(PIPE / 'utils'))
sys.dont_write_bytecode = True   # no __pycache__ written into the pipeline worktree by this driver's imports


def set_cred_env():
    """run/once only: the driver's own Kerberos cache and the shared proxy for condor, eos and the submit scripts.
    The dry run keeps the calling shell's credentials (it only lists EOS through the FUSE mount)."""
    os.environ['KRB5CCNAME'] = f'FILE:{KRB}'
    os.environ['X509_USER_PROXY'] = PROXY


def now():
    return dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S')


def log(msg):
    with open(S / 'redecode_daemon.log', 'a') as f:
        f.write(f'{now()} {msg}\n')


def write_atomic(path, text):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(text)
    os.replace(tmp, path)


def sh(cmd, cwd=None, timeout=3600, env=None):
    r = subprocess.run(cmd, cwd=cwd, shell=isinstance(cmd, str), capture_output=True, text=True, timeout=timeout, env=env)
    return r.returncode, r.stdout, r.stderr


def condor(tool, *args, cwd=None):
    path = shutil.which(tool)
    with open(path, 'rb') as f:
        argv = ([path] if f.read(2) == b'#!' else ['/bin/sh', path]) + list(args)
    r = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=600)
    return r.returncode, r.stdout + r.stderr


# ---------------------------------------------------------------- credentials, space
def creds_ok():
    if subprocess.run(['klist', '-s'], capture_output=True).returncode != 0:
        return 'kerberos ticket invalid or expired (' + KRB + ')'
    rc, out, err = sh(['voms-proxy-info', '-file', PROXY, '-timeleft'])
    try:
        if rc != 0 or int(out.strip().splitlines()[-1]) < 1800:
            return 'proxy invalid or < 30 min left (' + PROXY + ')'
    except Exception:
        return 'proxy check failed'
    return None


def decoding_md5():
    return hashlib.md5((PIPE / 'core/decoding.py').read_bytes()).hexdigest()


def grp_free():
    """(free logical bytes, free files) of the group quota node GRP_QUOTA_NODE for gid GRP_QUOTA_GID (eos quota ls -m)."""
    rc, out, err = sh(['eos', 'quota', 'ls', '-m', GRP_QUOTA_NODE], timeout=300,
                      env=dict(os.environ, EOS_MGM_URL='root://cmseos.fnal.gov'))
    for line in out.splitlines():
        kv = dict(x.split('=', 1) for x in line.split() if '=' in x)
        if kv.get('quota') == 'node' and kv.get('gid') == GRP_QUOTA_GID and kv.get('space') == GRP_QUOTA_NODE:
            try:
                return (int(kv['maxlogicalbytes']) - int(kv['usedlogicalbytes']), int(kv['maxfiles']) - int(kv['usedfiles']))
            except (KeyError, ValueError):
                return None
    return None


# ---------------------------------------------------------------- condor event logs
EV = re.compile(r'^(\d{3}) \((\d+)\.(\d+)\.\d+\) ')


def parse_log(path):
    """{(cluster, proc): {'state': idle|run|held|done|aborted, 'rv': int|None, 'hold': str, 'schedd': str}}"""
    res = {}
    if not os.path.exists(path):
        return res
    lines = open(path, errors='replace').read().splitlines()
    for i, line in enumerate(lines):
        m = EV.match(line)
        if not m:
            continue
        code, key = m.group(1), (int(m.group(2)), int(m.group(3)))
        d = res.setdefault(key, {'state': 'idle', 'rv': None, 'hold': '', 'schedd': ''})
        if code == '000':
            a = re.search(r'alias=([\w.-]+)', line)
            d['schedd'] = a.group(1) if a else ''
        elif code == '001':
            d['state'] = 'run'
        elif code == '012':
            d['state'] = 'held'
            d['hold'] = lines[i + 1].strip() if i + 1 < len(lines) else ''
        elif code == '013':
            d['state'] = 'idle'
        elif code == '005':
            d['state'] = 'done'
            nxt = lines[i + 1] if i + 1 < len(lines) else ''
            r = re.search(r'return value (\d+)', nxt)
            d['rv'] = int(r.group(1)) if r else -1   # abnormal termination (signal) -> -1
        elif code == '009':
            d['state'] = 'aborted'
    return res


def sub_status(sub, rundir):
    """Per proc state of one submission record. Procs without events count as queued."""
    ev = parse_log(rundir / sub['log'])
    out = []
    for p in range(sub['nprocs']):
        out.append(ev.get((sub['cluster'], p), {'state': 'idle', 'rv': None, 'hold': '', 'schedd': ''}))
    return out


def queued_in(sub, rundir):
    if sub.get('final'):
        return 0
    if sub.get('cluster') is None:
        return sub['nprocs'] if sub.get('submitting') else 0
    return sum(1 for d in sub_status(sub, rundir) if d['state'] in ('idle', 'run', 'held'))


# ---------------------------------------------------------------- runs
class Run:
    def __init__(self, camp, yaml_name, key, raw):
        self.camp, self.yaml, self.key, self.raw = camp, yaml_name, key, raw
        self.dir = S / 'runs' / camp / key
        self.sf = self.dir / 'state.json'
        self.st = json.loads(self.sf.read_text()) if self.sf.exists() else {'stage': 'new', 'subs': {}, 'retries': {}}
        # output area: self.base (the EOS base the submit scripts resolve -o/-d against), self.rel below it, self.eos
        self.base = GRP
        self.rel = f'{GRP_OUT}/{camp}/{key}'
        self.eos = self.base / self.rel

    def sub_env(self):
        """Environment for the submit scripts: lpc_site.eos_base_dir() follows ETROC_LPC_EOS_BASE."""
        return dict(os.environ, ETROC_LPC_EOS_BASE=str(self.base), PYTHONDONTWRITEBYTECODE='1')

    def save(self):
        self.dir.mkdir(parents=True, exist_ok=True)
        self.st['updated'] = now()
        write_atomic(self.sf, json.dumps(self.st, indent=1, default=str))

    def mark(self, stage):
        (self.dir / 'markers').mkdir(parents=True, exist_ok=True)
        (self.dir / 'markers' / f'{stage}.done').write_text(now() + '\n')

    def park(self, why):
        self.st['stage_parked'] = self.st['stage']
        self.st['stage'] = 'parked'
        self.st['parked'] = why
        self.save()
        log(f'{self.camp}/{self.key} PARKED: {why}')

    @property
    def name(self):
        return f'{self.camp}/{self.key}'


def resolve_runs():
    """(runs, problems): one Run per RUNLIST line, in RUNLIST order. yaml and raw folder from the stage-1 lists (read
    only) when the run is there, else from INVENTORY. problems: [(campaign, run, reason)] for lines that do not resolve."""
    lists = {}
    for p in sorted(glob.glob(str(S1 / 'lists' / '*.txt'))):
        for line in open(p):
            line = line.split('#')[0].strip()
            if not line:
                continue
            t = line.split()
            if len(t) == 4:
                lists.setdefault((t[0], t[2]), set()).add((t[1], t[3]))
    inv = {}
    with open(INVENTORY) as f:
        rows = [row for row in csv.reader(f, delimiter='\t') if row and not row[0].startswith('#')]
    hdr = rows[0]
    for row in rows[1:]:
        d = dict(zip(hdr, row))
        inv.setdefault((d['campaign'], d['run']), set()).add((d['yaml'], d['raw_dir']))
    runs, problems, seen = [], [], set()
    for line in open(RUNLIST):
        line = line.split('#')[0].strip()
        if not line:
            continue
        t = line.split()
        if len(t) != 2:
            problems.append((line, '', 'run list line is not "<campaign> <run>"'))
            continue
        key = (t[0], t[1])
        if key in seen:
            problems.append((t[0], t[1], 'listed twice in the run list'))
            continue
        seen.add(key)
        src = lists.get(key) or inv.get(key)
        where = 'stage-1 lists' if key in lists else 'runs_inventory.tsv'
        if not src:
            problems.append((t[0], t[1], 'in neither stage1_all/lists/*.txt nor runs_inventory.tsv'))
        elif len(src) > 1:
            problems.append((t[0], t[1], f'{where} give {len(src)} different (yaml, raw folder) pairs: {sorted(src)}'))
        else:
            y, raw = next(iter(src))
            if not y or not raw:
                problems.append((t[0], t[1], f'{where}: empty yaml or raw folder'))
                continue
            r = Run(t[0], y, t[1], raw)
            r.source = where
            runs.append(r)
    return runs, problems


def fenced(raw):
    return next((f for f in FENCED if f in raw), None)


def raw_files(raw):
    fs = sorted(glob.glob(os.path.join(raw, 'file*.bin')))
    if not fs:
        fs = sorted(glob.glob(os.path.join(raw, 'file*_CE.dat')))
    return fs


_nested_cache = {}


def list_raw(raw):
    """(paths, nested). nested: the 2024 layout <run>/loop_M/TDC_Data_K.bin (no file*.bin in the run dir); the global
    index of a file is its position in (loop M, file K) natural order, and the worker copies it in as file_<index>.bin,
    the name decoding.py's .bin mode reads (decoder pilot: same word format)."""
    fs = raw_files(raw)
    if fs:
        return fs, False
    if raw not in _nested_cache:
        out = []
        for d in sorted((d for d in lsdir(raw) if re.match(r'^loop_\d+$', d)), key=lambda d: int(d[5:])):
            ks = sorted((f for f in lsdir(os.path.join(raw, d)) if re.match(r'^TDC_Data_\d+\.bin$', f)),
                        key=lambda f: int(re.search(r'(\d+)', f).group(1)))
            out += [os.path.join(raw, d, f) for f in ks]
        _nested_cache[raw] = out
    return _nested_cache[raw], bool(_nested_cache[raw])


def raw_index_set(r, fs, nested):
    return set(range(len(fs))) if nested else {idx_of(os.path.basename(f)) for f in fs}


def idx_of(name):
    m = re.search(r'loop_(\d+)', name) or re.search(r'file_(\d+)', name)
    return int(m.group(1)) if m else None


def lsdir(p):
    try:
        return os.listdir(p)
    except FileNotFoundError:
        return []


def dir_bytes(p):
    n = b = 0
    for f in lsdir(p):
        try:
            b += os.path.getsize(os.path.join(p, f)); n += 1
        except OSError:
            pass
    return n, b


def yaml_info(yaml_name, key):
    import yaml
    d = yaml.safe_load(open(YAMLS / yaml_name))
    blk = d.get(key)
    if not isinstance(blk, dict):
        return None
    info = {}
    for b, v in blk.items():
        if isinstance(b, int) and isinstance(v, dict):
            info[b] = {'role': v.get('role'), 'HV': v.get('HV'), 'offset': v.get('offset'), 'short': v.get('short')}
    return info


# ---------------------------------------------------------------- submissions
def submit_jdl(r, name, jdl, nprocs, mem, attempt, items_file):
    """Submit one JDL from the run directory and record it under r.st['subs'][name]."""
    jtext = (r.dir / jdl).read_text()
    logp = re.search(r'^log\s*=\s*(\S+)', jtext, re.M).group(1)
    logrel = os.path.relpath(logp, r.dir) if os.path.isabs(logp) else logp
    rec = {'jdl': str(jdl), 'log': logrel, 'nprocs': nprocs, 'mem': mem, 'attempt': attempt,
           'items': str(items_file), 'cluster': None, 'submitting': True, 'time': now()}
    r.st['subs'][name] = rec
    r.save()
    rc, out = condor('condor_submit', '-a', 'priority = 15', str(jdl), cwd=r.dir)
    m = re.search(r'submitted to cluster (\d+)', out)
    if not m:
        rec['submitting'] = False
        rec['submit_error'] = out[-500:]
        r.save()
        log(f'{r.name} submit FAILED {jdl}: {out.strip()[-200:]}')
        return False
    rec['cluster'] = int(m.group(1)); rec['submitting'] = False
    r.save()
    log(f'{r.name} submitted {name}: cluster {rec["cluster"]}, {nprocs} jobs, {mem} MB')
    return True


def recover_submitting(r):
    """A crash between condor_submit and the state write: recover the cluster id from the event log."""
    for name, rec in r.st['subs'].items():
        if rec.get('submitting') and rec.get('cluster') is None:
            ev = parse_log(r.dir / rec['log'])
            clusters = sorted({k[0] for k in ev})
            if clusters:
                rec['cluster'] = clusters[-1]
            rec['submitting'] = False
            r.save()


def make_retry(r, name, rec, failed, mem):
    """New JDL for the failed procs' items only (own log, own list), at memory mem."""
    items = [l for l in (r.dir / rec['items']).read_text().splitlines() if l.strip()]
    sel = [items[p] for p in failed]
    base = Path(rec['jdl'])
    tag = f'retry{rec["attempt"] + 1}'
    lst = base.with_name(f'input_list_{tag}.txt')
    (r.dir / lst).write_text('\n'.join(sel) + '\n')
    j = (r.dir / base).read_text()
    j = re.sub(r'^(Queue \w+ from )\S+', lambda m: m.group(1) + str(lst), j, flags=re.M)
    j = re.sub(r'^request_memory\s*=.*$', f'request_memory        = {mem}', j, flags=re.M)
    j = re.sub(r'^(log\s*=\s*)(\S+?)(\.log)$', lambda m: m.group(1) + m.group(2) + f'_{tag}' + m.group(3), j, flags=re.M)
    jdl = base.with_name(base.stem + f'_{tag}.jdl')
    (r.dir / jdl).write_text(j)
    return jdl, lst, len(sel)


def check_subs(r, prefix):
    """Advance the submissions of one stage. Returns 'running', 'ok' or a failure string (run gets parked)."""
    recover_submitting(r)
    subs = {k: v for k, v in r.st['subs'].items() if k.startswith(prefix)}
    if not subs:
        return 'none'
    running = False
    for name, rec in list(subs.items()):
        if rec.get('superseded') or rec.get('cluster') is None:
            if rec.get('cluster') is None and not rec.get('superseded'):
                return f'{name}: submission failed ({rec.get("submit_error", "")[:200]})'
            continue
        stat = sub_status(rec, r.dir)
        held = [p for p, d in enumerate(stat) if d['state'] == 'held']
        for p in held:   # own held job: remove it, then it is retried once below
            if not rec.setdefault('rm_sent', {}).get(str(p)):
                rc, out = condor('condor_rm', '-name', stat[p]['schedd'], f'{rec["cluster"]}.{p}') if stat[p]['schedd'] \
                    else condor('condor_rm', f'{rec["cluster"]}.{p}')
                rec['rm_sent'][str(p)] = stat[p]['hold'][:200]
                log(f'{r.name} {name} proc {p} held ({stat[p]["hold"][:120]}): condor_rm rc={rc}')
                r.save()
        if any(d['state'] in ('idle', 'run', 'held') for d in stat):
            running = True
            continue
        if not rec.get('final'):
            rec['final'] = True
            r.save()
        failed = [p for p, d in enumerate(stat) if d['state'] == 'aborted' or d['rv'] != 0]
        if not failed or rec.get('retried'):
            continue
        if rec['attempt'] >= 1:
            reasons = '; '.join(f'proc {p}: ' + (rec.get('rm_sent', {}).get(str(p)) or f'exit {stat[p]["rv"]}') for p in failed[:3])
            return f'{name}: {len(failed)} job(s) failed twice ({reasons})'
        memory_hit = any('emory' in (rec.get('rm_sent', {}).get(str(p)) or '') or stat[p]['rv'] in (137, -1) for p in failed)
        mem = min(rec['mem'] * 2, 48000) if memory_hit else rec['mem']
        jdl, lst, n = make_retry(r, name, rec, failed, mem)
        rec['retried'] = True
        r.save()
        if not submit_jdl(r, name + '_retry', jdl, n, mem, rec['attempt'] + 1, lst):
            return f'{name}: retry submission failed'
        running = True
    return 'running' if running else 'ok'


def stage_jobs(r, prefix):
    """Totals over a stage's submissions: (jobs, exit-0 jobs, failed-then-retried-ok)."""
    tot = ok = 0
    for name, rec in r.st['subs'].items():
        if name.startswith(prefix) and rec.get('cluster') is not None:
            for d in sub_status(rec, r.dir):
                tot += 1; ok += (d['state'] == 'done' and d['rv'] == 0)
    return tot, ok


def own_queued(runs):
    n = 0
    for r in runs:
        if r.st['stage'] in ('complete', 'skipped', 'new'):
            continue
        for rec in r.st.get('subs', {}).values():
            n += queued_in(rec, r.dir)
    return n


# ---------------------------------------------------------------- stage actions
def env_python():
    return shutil.which('python3') or 'python3'


def start_decode(r, budget):
    fs, nested = list_raw(r.raw)
    if not fs:
        r.park(f'no file*.bin, file*_CE.dat or loop_*/TDC_Data_*.bin in {r.raw}')
        return 0
    r.st['nested_raw'] = nested
    info = yaml_info(r.yaml, r.key)
    if not info:
        r.park(f'run key {r.key} has no block in {r.yaml}')
        return 0
    sizes = [os.path.getsize(f) for f in fs]
    ext = 'bin' if fs[0].endswith('.bin') else 'dat'
    r.st.update({'raw_files': len(fs), 'raw_bytes': sum(sizes), 'raw_ext': ext, 'yaml_info': info,
                 'est_bytes': EST_BYTES_PER_RAW_BYTE * sum(sizes), 'est_files': EST_FILES_PER_RAW_FILE * len(fs) + 20})
    # already decoded (e.g. by an earlier round): adopt when every raw file has an output
    have = decoded_indices(r)
    gidx = {f: (i if nested else idx_of(os.path.basename(f))) for i, f in enumerate(fs)}
    missing = [f for f in fs if gidx[f] not in have]
    if not missing:
        r.st['decode_adopted'] = True
        r.st['stage'] = 'decode'
        r.save()
        log(f'{r.name} decode adopted: all {len(fs)} raw files already have outputs in {r.eos}')
        return 0
    k = 50 if ext == 'bin' else 10
    # request per memory class (dec_groups below); this value only fills the dryrun's template. A memory hold is retried
    # once at 2x.
    mem = dec_mem(ext, max(sizes))
    r.dir.mkdir(parents=True, exist_ok=True)
    # unique tag per submission: a schedd keeps a user log open by inode, so a log path is never reused
    tag = 'dec_' + time.strftime('%m%d%H%M%S')
    sd = Path(f'condor_scripts/decoding/{tag}')
    if nested:
        write_nested_decode(r, fs, k, mem, sd, tag)
    else:
        rc, out, err = sh([env_python(), str(PIPE / 'submit/lpc/submit_decoding_lpc.py'), '-d', r.raw, '-o', r.rel,
                           '--files_per_job', str(k), '--request_memory', str(mem), '--condor_tag', tag, '--dryrun'], cwd=r.dir,
                          env=r.sub_env())
        if rc != 0 or not (r.dir / sd / 'condor_decoding.jdl').exists():
            r.park(f'decode dryrun failed: {(out + err)[-300:]}')
            return 0
        try:
            (r.dir / sd / 'run_decode.sh').write_text(check_worker_rm((r.dir / sd / 'run_decode.sh').read_text()))
        except RuntimeError as e:
            r.park(str(e))
            return 0
    if len(missing) < len(fs):   # partial earlier decode: only the files without output
        miss = {str(gidx[f]) for f in missing}
        items = [it for l in (r.dir / sd / 'input_list.txt').read_text().split('\n') for it in l.split() if it.split(':', 1)[0] in miss]
        (r.dir / sd / 'input_list.txt').write_text('\n'.join(' '.join(items[i:i + k]) for i in range(0, len(items), k)) + '\n')
    # memory classes: the lowest class keeps condor_decoding.jdl, each higher class gets its own folder m<MB>/ (own list,
    # own log decoding_m<MB>.log, own retry files) and its own submission dec_m<MB>
    size = {os.path.normpath(f): s for f, s in zip(fs, sizes)}
    items = [it for l in (r.dir / sd / 'input_list.txt').read_text().split('\n') for it in l.split()]
    groups = dec_groups(items, lambda it: size[os.path.normpath(os.path.join(r.raw, it.split(':', 1)[1]))], ext, k)
    base = (r.dir / sd / 'condor_decoding.jdl').read_text()
    plan = []
    for gi, (gmem, jobs) in enumerate(groups):
        gdir = sd if gi == 0 else sd / f'm{gmem}'
        (r.dir / gdir).mkdir(parents=True, exist_ok=True)
        lst = gdir / 'input_list.txt'
        (r.dir / lst).write_text('\n'.join(' '.join(j) for j in jobs) + '\n')
        j = re.sub(r'^(Queue \w+ from )\S+', lambda m: m.group(1) + str(lst), base, flags=re.M)
        j = re.sub(r'^request_memory\s*=.*$', f'request_memory        = {gmem}', j, flags=re.M)
        if gi:
            j = re.sub(r'^(log\s*=\s*)(\S+?)(\.log)$', lambda m: m.group(1) + m.group(2) + f'_m{gmem}' + m.group(3), j, flags=re.M)
        (r.dir / gdir / 'condor_decoding.jdl').write_text(j)
        plan.append(('dec' if gi == 0 else f'dec_m{gmem}', gdir / 'condor_decoding.jdl', len(jobs), gmem, lst))
    nj = sum(p[2] for p in plan)
    if nj > budget:
        return -1
    r.st['stage'] = 'decode'
    r.st['decode_files_per_job'] = k
    r.st['decode_classes'] = {name: f'{n} jobs at {gmem} MB' for name, _, n, gmem, _ in plan}
    r.save()
    for name, jdl, n, gmem, lst in plan:
        submit_jdl(r, name, jdl, n, gmem, 0, lst)
    return nj


def dec_mem(ext, nbytes):
    """Smallest rung (MB) covering DEC_MARGIN x the predicted peak of a decode job whose largest raw file has nbytes."""
    need = DEC_MARGIN * (DEC_BASE_MIB + DEC_MIB_PER_RAW_MB[ext] * nbytes / 1e6)
    return next((m for m in DEC_RUNGS if m >= need), DEC_RUNGS[-1])


def dec_groups(items, size_of, ext, k):
    """[(mem, [[item, ...] per job])]: items split into memory classes by their own raw file, then into jobs of at
    most k consecutive items per class."""
    by = {}
    for it in items:
        by.setdefault(dec_mem(ext, size_of(it)), []).append(it)
    return [(m, [by[m][i:i + k] for i in range(0, len(by[m]), k)]) for m in sorted(by)]


def write_nested_decode(r, fs, k, mem, sd, tag):
    """Decode JDL for the nested 2024 layout, from submit_decoding_lpc.py's own templates; the only change is the worker's
    copy destination, job_<cluster>_<idx>/file_<idx>.bin, so decoding.py's .bin mode finds the file."""
    sys.path.insert(0, str(PIPE / 'submit/lpc')); sys.path.insert(0, str(PIPE / 'core'))
    import submit_decoding_lpc as sdl
    import lpc_site
    (r.dir / sd).mkdir(parents=True, exist_ok=True)
    logd = r.dir / 'condor_logs/decoding' / tag
    logd.mkdir(parents=True, exist_ok=True)
    items = [f'{i}:{os.path.relpath(f, r.raw)}' for i, f in enumerate(fs)]
    (r.dir / sd / 'input_list.txt').write_text('\n'.join(' '.join(items[i:i + k]) for i in range(0, len(items), k)) + '\n')
    bash = sdl.load_bash_template(Path(r.raw), r.eos)
    bash, n = re.subn(r'(xrdcp -s \S+/\$\{fname\} \./job_\$\{cluster\}_\$\{idx\})\s*$', r'\1/file_${idx}.bin', bash, flags=re.M)
    if n != 1:
        raise RuntimeError('nested decode: worker copy line not found in the decode template')
    (r.dir / sd / 'run_decode.sh').write_text(check_worker_rm(bash))
    tf = ', '.join(str(lpc_site.repo_file(p)) for p in ('core/decoding.py', 'utils/python_lib.tar'))
    (r.dir / sd / 'condor_decoding.jdl').write_text(
        sdl.load_jdl_template(log_dir=logd.resolve(), scripts_dir=(r.dir / sd).resolve(), transfer_files=tf, request_memory=mem))


WORKER_DELETE = re.compile(r'^[ \t]*[r]m -r job_\$\{cluster\}_\$\{idx\}[ \t]*\n', re.M)   # the template's one delete
ANY_DELETE = re.compile(r'(^|[\s;&|(])[r]m\s', re.M)


def check_worker_rm(bash):
    """The decode template unchanged, after checking that its one delete is the worker's removal of its own sandbox copy
    of each raw file (rm -r job_<cluster>_<idx>, relative to the condor scratch directory, after decoding that file);
    refuses a template where that line is not found exactly once or where any other delete appears."""
    n = len(WORKER_DELETE.findall(bash))
    if n != 1:
        raise RuntimeError(f'decode template: expected one worker delete of job_<cluster>_<idx>, found {n}')
    if ANY_DELETE.search(WORKER_DELETE.sub('', bash)):
        raise RuntimeError('decode template: a delete other than the worker sandbox one')
    return bash


def decoded_indices(r):
    out = set()
    for sub, pat in (('hits', r'^loop_(\d+)\.feather$'), ('filler', r'^filler_loop_(\d+)\.feather$'),
                     ('status', r'^status_loop_(\d+)\.feather$')):
        for f in lsdir(r.eos / sub):
            m = re.match(pat, f)
            if m:
                out.add(int(m.group(1)))
    return out


def finish_decode(r):
    fs, nested = list_raw(r.raw)
    raw_idx = raw_index_set(r, fs, nested)
    hits = {int(m.group(1)) for f in lsdir(r.eos / 'hits') for m in [re.match(r'^loop_(\d+)\.feather$', f)] if m}
    other = decoded_indices(r) - hits
    missing = raw_idx - hits - other
    r.st['hits_files'] = len(hits)
    r.st['raw_without_hits'] = len(raw_idx - hits)
    r.st['decode_check'] = (f'raw {len(raw_idx)}; hits {len(hits)}; outputs without hits (filler/status only) '
                            f'{len(raw_idx & other)}; no output {len(missing)}')
    if missing:
        r.park(f'decode: {len(missing)} raw files without any output (e.g. file_{sorted(missing)[0]})')
        return
    if not hits:
        r.park('decode: no hits files at all')
        return
    nb = dir_bytes(r.eos / 'hits')
    r.st['bytes_hits'] = nb[1]
    tot, ok = stage_jobs(r, 'dec')
    r.st['decode_jobs'] = f'{tot} jobs, {ok} exit 0' if tot else 'adopted (earlier decode)'
    r.st['written_bytes'] = nb[1] + dir_bytes(r.eos / 'status')[1] + dir_bytes(r.eos / 'filler')[1]
    r.st['written_files'] = len(decoded_indices(r)) + len(hits)
    r.st['stage'] = 'merge'
    r.mark('decode')
    r.save()
    log(f'{r.name} decode verified: {r.st["decode_check"]}; {r.st["decode_jobs"]}')


def hitfrac_tot(r, hits):
    import numpy as np
    import pandas as pd
    files = hits if len(hits) <= 10 else [hits[i] for i in np.linspace(0, len(hits) - 1, 10).round().astype(int)]
    trig = 0; num = {}; tots = {}
    for f in files:
        df = pd.read_feather(f, columns=['evt', 'board', 'tot'])
        if df.empty:
            continue
        trig += int(df['evt'].max()) + 1
        for b, g in df.groupby('board'):
            num[int(b)] = num.get(int(b), 0) + g['evt'].nunique()
            tots.setdefault(int(b), []).append(g['tot'].to_numpy())
    frac = {b: (num.get(b, 0) / trig if trig else 0.0) for b in range(4)}
    med = {b: (float(np.median(np.concatenate(tots[b]))) if b in tots else None) for b in range(4)}
    top = max(frac, key=frac.get)
    info = r.st.get('yaml_info') or {}
    trig_b = [int(b) for b, v in info.items() if v.get('role') == 'trig']
    r.st.update({'hitfrac': {str(b): round(frac[b], 4) for b in frac}, 'median_tot': {str(b): med[b] for b in med},
                 'hitfrac_files': len(files), 'top_board': top, 'top_frac': round(frac[top], 4),
                 'yaml_trig_board': trig_b[0] if trig_b else None,
                 'trig_is_top': (trig_b[0] == top) if trig_b else None})


def do_merge(r):
    import pandas as pd
    import pyarrow.feather as pf
    from natsort import natsorted
    from merge_feathers import process_single_group
    hits = natsorted(f for f in (r.eos / 'hits').glob('loop_*.feather') if not f.name.startswith(('merged_', 'new_')))
    sizes = sorted(f.stat().st_size for f in hits)
    med = sizes[len(sizes) // 2]
    n = int(min(10, max(1, round(MERGE_TARGET_BYTES / max(med, 1)))))
    hitfrac_tot(r, hits)
    ev_dec = rows_dec = 0
    per_file = {}
    for f in hits:
        t = pf.read_table(f, columns=['evt'])
        e = len(set(t.column('evt').to_numpy())); per_file[f.name] = (t.num_rows, e)
        ev_dec += e; rows_dec += t.num_rows
    if n == 1:
        mdir = r.eos / 'hits'
        ev_m, rows_m, nm = ev_dec, rows_dec, len(hits)
        mism = 0
    else:
        mdir = r.eos / f'merged_n{n}'
        mdir.mkdir(exist_ok=True)
        groups = [hits[i:i + n] for i in range(0, len(hits), n)]
        ev_m = rows_m = mism = 0
        for idx, g in enumerate(groups):
            out = mdir / f'loop_{idx}.feather'
            if not out.exists():
                ok, info = process_single_group(idx, g, mdir)
                if not ok:
                    r.park(f'merge group {idx} failed: {str(info)[:200]}')
                    return
            t = pf.read_table(out, columns=['evt'])
            e = len(set(t.column('evt').to_numpy()))
            ev_m += e; rows_m += t.num_rows
            if e != sum(per_file[f.name][1] for f in g) or t.num_rows != sum(per_file[f.name][0] for f in g):
                mism += 1
        nm = len(groups)
    nb = dir_bytes(mdir)
    r.st.update({'merge_n': n, 'merged_dir': mdir.name, 'merged_files': nm, 'bytes_merged': nb[1] if n > 1 else 0,
                 'merged_max_bytes': max((p.stat().st_size for p in mdir.glob('loop_*.feather')), default=0),
                 'events_decoded': ev_dec, 'events_merged': ev_m, 'rows_decoded': rows_dec, 'rows_merged': rows_m,
                 'merge_mismatch_files': mism, 'hits_median_bytes': med})
    if mism or ev_m != ev_dec or rows_m != rows_dec:
        r.park(f'merge check DIFFERENT: events {ev_dec} decoded vs {ev_m} merged, rows {rows_dec} vs {rows_m}, {mism} files')
        return
    if n > 1:
        r.st['written_bytes'] = r.st.get('written_bytes', 0) + nb[1]
        r.st['written_files'] = r.st.get('written_files', 0) + nb[0]
    r.st['stage'] = 'complete'
    r.mark('merge')
    r.save()
    log(f'{r.name} COMPLETE: merged n={n}: {len(hits)} hits -> {nm} files in {mdir.name}; events {ev_dec} == {ev_m}; '
        f'hitfrac {r.st["hitfrac"]} top b{r.st["top_board"]} trig(yaml) b{r.st["yaml_trig_board"]}')


# ---------------------------------------------------------------- status file
COLS = ['campaign', 'run', 'stage', 'raw_files', 'raw_GB', 'hits_files', 'raw_without_hits', 'decode_jobs', 'events_decoded',
        'events_merged', 'merge_n', 'merged_dir', 'merged_files', 'GB_hits', 'GB_merged',
        'hitfrac_b0', 'hitfrac_b1', 'hitfrac_b2', 'hitfrac_b3', 'median_tot_b0', 'median_tot_b1', 'median_tot_b2',
        'median_tot_b3', 'top_board', 'top_frac', 'yaml_trig_board', 'trig_is_top', 'yaml_HV', 'yaml_roles',
        'parked_reason', 'updated']


def status_row(r):
    s = r.st
    g = lambda k: round(s[k] / 1e9, 3) if s.get(k) is not None else ''
    hf, mt, yi = s.get('hitfrac', {}), s.get('median_tot', {}), s.get('yaml_info') or {}
    return {'campaign': r.camp, 'run': r.key, 'stage': s['stage'], 'raw_files': s.get('raw_files', ''), 'raw_GB': g('raw_bytes'),
            'hits_files': s.get('hits_files', ''), 'raw_without_hits': s.get('raw_without_hits', ''),
            'decode_jobs': s.get('decode_jobs', ''), 'events_decoded': s.get('events_decoded', ''),
            'events_merged': s.get('events_merged', ''), 'merge_n': s.get('merge_n', ''), 'merged_dir': s.get('merged_dir', ''),
            'merged_files': s.get('merged_files', ''),
            'GB_hits': g('bytes_hits'), 'GB_merged': g('bytes_merged'),
            **{f'hitfrac_b{b}': hf.get(str(b), '') for b in range(4)}, **{f'median_tot_b{b}': mt.get(str(b), '') for b in range(4)},
            'top_board': s.get('top_board', ''), 'top_frac': s.get('top_frac', ''), 'yaml_trig_board': s.get('yaml_trig_board', ''),
            'trig_is_top': s.get('trig_is_top', ''),
            'yaml_HV': '/'.join(str(yi[b]['HV']) for b in sorted(yi, key=int)) if yi else '',
            'yaml_roles': '/'.join(str(yi[b]['role']) for b in sorted(yi, key=int)) if yi else '',
            'parked_reason': s.get('parked', ''), 'updated': s.get('updated', '')}


def write_status(runs):
    import io
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS)
    w.writeheader()
    for r in runs:
        w.writerow(status_row(r))
    write_atomic(S / 'redecode_status.csv', buf.getvalue())


# ---------------------------------------------------------------- main loop
INFLIGHT = ('decode', 'merge')
_last = {}


def once_per(key, msg, secs=3600, token=None):
    """Log msg at most once per secs for the same (key, token); token defaults to msg."""
    t = time.time()
    token = msg if token is None else token
    if _last.get(key, (None, 0))[0] != token or t - _last[key][1] > secs:
        log(msg)
        _last[key] = (token, t)


def tick(runs):
    why = creds_ok()
    if why:
        once_per('creds', f'PAUSED: {why}')
        return
    if (S / 'PAUSE').exists():
        once_per('pause', 'PAUSED: PAUSE file present')
        return
    if decoding_md5() != DECODING_MD5:
        once_per('md5', f'PAUSED: {PIPE}/core/decoding.py md5 is no longer {DECODING_MD5}')
        return
    heavy_done = False
    # 1) condor stage
    for r in runs:
        if r.st['stage'] == 'decode':
            res = check_subs(r, 'dec') if r.st['subs'] else 'ok'
            if res == 'ok':
                finish_decode(r)
            elif res not in ('running', 'none'):
                r.park('decode ' + res)
    # 2) one heavy local action (merge), earliest run first
    for r in runs:
        if heavy_done:
            break
        try:
            if r.st['stage'] == 'merge':
                do_merge(r); heavy_done = True
        except Exception as e:
            r.park(f'{r.st["stage"]} raised {type(e).__name__}: {str(e)[:200]}')
            heavy_done = True
    # 3) new runs, inside the job budget and the group quota
    q = own_queued(runs)
    inflight = [r for r in runs if r.st['stage'] in INFLIGHT]
    free = None   # (bytes, files) free in the group area after this driver's in-flight reservations
    for r in runs:
        if r.st['stage'] != 'new':
            continue
        if len(inflight) >= MAX_INFLIGHT:
            break
        if fenced(r.raw):
            r.park(f'raw folder {r.raw} is in a fenced area ({fenced(r.raw)})')
            continue
        if free is None:
            got = grp_free()
            if got is None:
                once_per('quota', 'group quota unreadable: no new runs this tick')
                break
            resb = sum(max(0, x.st.get('est_bytes', 0) - x.st.get('written_bytes', 0)) for x in inflight)
            resf = sum(max(0, x.st.get('est_files', 0) - x.st.get('written_files', 0)) for x in inflight)
            free = (got[0] - resb, got[1] - resf)
        fs, _ = list_raw(r.raw)
        eb = EST_BYTES_PER_RAW_BYTE * sum(os.path.getsize(f) for f in fs) if fs else 0
        ef = EST_FILES_PER_RAW_FILE * len(fs) + 20
        if free[0] < GRP_FLOOR_BYTES + eb or free[1] < GRP_FLOOR_FILES + ef:
            once_per('space', f'WAITING FOR SPACE (group area): {r.name} needs {eb / 1e9:.0f} GB / {ef:.0f} files beyond the '
                              f'floors; free after in-flight reservations {free[0] / 1e9:.0f} GB / {free[1]:.0f} files',
                     token=r.name)
            break
        r.st['eos_base'] = 'group'   # saved by start_decode with its first state write
        n = start_decode(r, MAX_JOBS - q)
        if n < 0:
            once_per('budget', f'job budget: {q} queued, {r.name} decode waits', token=r.name)
            break
        q += n
        if r.st['stage'] in INFLIGHT:
            inflight.append(r)
            free = (free[0] - eb, free[1] - ef)
    write_status(runs)


def nfs_ok():
    rc, out, err = sh(['du', '-sb', str(S)], timeout=600)
    try:
        return int(out.split()[0]) < NFS_LIMIT_BYTES
    except Exception:
        return True


# ---------------------------------------------------------------- dry run
def item_index(f, nested, i):
    """Index the decode plan gives raw file f: its position for the nested layout, else the number
    submit_decoding_lpc.py parses from the name (file_<n>.bin, file_<n>_CE.dat); None where it parses none (it skips the file)."""
    if nested:
        return i
    try:
        return int(os.path.basename(f).split('.')[0].split('_')[1])
    except (IndexError, ValueError):
        return None


def stage1_counts(r):
    """(raw_files, raw_bytes) from stage1_all/runs/<c>/<r>/state.json (read only); None when there is no such file."""
    sf = S1 / 'runs' / r.camp / r.key / 'state.json'
    if not sf.exists():
        return None
    try:
        s = json.loads(sf.read_text())
    except (OSError, ValueError):
        return ('unreadable', 'unreadable')
    return s.get('raw_files'), s.get('raw_bytes')


def dry_run():
    """Read-only plan: lists each run's raw folder (EOS FUSE), prints one line per run, totals, problems, stage-1 checks.
    No condor command, no EOS write, no state, log or status file."""
    runs, unresolved = resolve_runs()
    problems = list(unresolved)
    notes, mism = [], []
    out_root = GRP / GRP_OUT
    have_out = {c: set(lsdir(out_root / c)) for c in lsdir(out_root)}
    print(f'# redecode dry run {now()} on {os.uname().nodename}; decoding.py md5 {decoding_md5()} (required {DECODING_MD5})')
    print(f'# run list {RUNLIST}: {len(runs) + len(unresolved)} runs; from stage-1 lists '
          f'{sum(r.source == "stage-1 lists" for r in runs)}, from runs_inventory.tsv '
          f'{sum(r.source == "runs_inventory.tsv" for r in runs)}, unresolved {len(unresolved)}')
    print(f'# memory: rung = smallest of {DEC_RUNGS} >= {DEC_MARGIN} x ({DEC_BASE_MIB} + {DEC_MIB_PER_RAW_MB} x raw MB), per raw '
          f'file; jobs = per memory class, at most files_per_job files per job; classes = rung x jobs')
    hdr = (f'{"campaign":<22} {"run":<8} {"ext":<3} {"files":>6} {"raw_GB":>8} {"max_MB":>7} {"f/job":>5} {"jobs":>5} '
           f'{"rung_MB":>7} {"classes":<24} {"s1_files":>8} {"s1_GB":>8} {"s1_check":<9} output')
    print(hdr)
    tot = {}
    for r in runs:
        why = fenced(r.raw)
        if why:
            problems.append((r.camp, r.key, f'raw folder in a fenced area ({why}), not listed: {r.raw}'))
            continue
        if not os.path.isdir(r.raw):
            problems.append((r.camp, r.key, f'raw folder missing or not a directory: {r.raw} (from {r.source})'))
            continue
        fs, nested = list_raw(r.raw)
        if not fs:
            ents = sorted(lsdir(r.raw))
            problems.append((r.camp, r.key, f'no file*.bin, file*_CE.dat or loop_*/TDC_Data_*.bin in {r.raw} '
                                            f'({len(ents)} entries, e.g. {ents[:3]})'))
            continue
        if not (YAMLS / r.yaml).exists():
            problems.append((r.camp, r.key, f'board yaml {r.yaml} not in {YAMLS}'))
        else:
            try:
                info = yaml_info(r.yaml, r.key)
            except Exception as e:
                info = None
                problems.append((r.camp, r.key, f'board yaml {r.yaml} unreadable: {type(e).__name__}: {str(e)[:120]}'))
            else:
                if not info:
                    problems.append((r.camp, r.key, f'run key {r.key} has no block in {r.yaml} (the driver would park it)'))
        sizes = [os.path.getsize(f) for f in fs]
        ext = 'bin' if fs[0].endswith('.bin') else 'dat'
        k = 50 if ext == 'bin' else 10
        idx = [item_index(f, nested, i) for i, f in enumerate(fs)]
        bad = [os.path.basename(f) for f, i in zip(fs, idx) if i is None]
        good = [i for i in idx if i is not None]
        if bad:
            problems.append((r.camp, r.key, f'{len(bad)} raw files with no index the submit script can parse (skipped by it, '
                                            f'so the decode verify would park the run): {bad[:3]}'))
        if len(good) != len(set(good)):
            problems.append((r.camp, r.key, f'{len(good) - len(set(good))} duplicate raw file indices'))
        groups = dec_groups([(i, s) for i, s in zip(idx, sizes) if i is not None], lambda it: it[1], ext, k)
        jobs = sum(len(j) for _, j in groups)
        rung = dec_mem(ext, max(sizes))
        classes = ','.join(f'{m}x{len(j)}' for m, j in groups)
        s1 = stage1_counts(r)
        if s1 is None:
            s1f, s1g, chk = '-', '-', 'no_state'
        elif s1[0] is None or s1[1] is None:
            s1f, s1g, chk = '-', '-', 'no_counts'
        elif s1[0] == 'unreadable':
            s1f, s1g, chk = '?', '?', 'unreadable'
        else:
            s1f, s1g = str(s1[0]), f'{s1[1] / 1e9:.3f}'
            chk = 'ok' if (s1[0] == len(fs) and s1[1] == sum(sizes)) else 'MISMATCH'
            if chk == 'MISMATCH':
                mism.append((r.camp, r.key, f'stage 1 {s1[0]} files / {s1[1]} B; now {len(fs)} files / {sum(sizes)} B'))
        if r.key in have_out.get(r.camp, ()):
            notes.append((r.camp, r.key, f'output folder already exists: {r.eos} (the driver adopts outputs found there)'))
        print(f'{r.camp:<22} {r.key:<8} {ext:<3} {len(fs):>6} {sum(sizes) / 1e9:>8.3f} {max(sizes) / 1e6:>7.1f} {k:>5} {jobs:>5} '
              f'{rung:>7} {classes:<24} {s1f:>8} {s1g:>8} {chk:<9} {r.eos}' + ('  [nested raw layout]' if nested else ''))
        t = tot.setdefault(r.camp, [0, 0, 0, 0])
        t[0] += 1; t[1] += len(fs); t[2] += sum(sizes); t[3] += jobs
    print('\n# TOTALS by campaign (runs with raw files)')
    print(f'{"campaign":<22} {"runs":>5} {"files":>7} {"raw_GB":>9} {"jobs":>6}')
    for c in sorted(tot):
        t = tot[c]
        print(f'{c:<22} {t[0]:>5} {t[1]:>7} {t[2] / 1e9:>9.2f} {t[3]:>6}')
    a = [sum(t[i] for t in tot.values()) for i in range(4)]
    print(f'{"ALL":<22} {a[0]:>5} {a[1]:>7} {a[2] / 1e9:>9.2f} {a[3]:>6}')
    prun = sorted({(c, k) for c, k, _ in problems})
    print(f'\n# PROBLEM: {len(prun)} runs ({len(problems)} entries)' + ('' if problems else ': none'))
    for c, k, why in problems:
        print(f'PROBLEM {c} {k}: {why}')
    print(f'\n# STAGE-1 MISMATCH (raw_files / raw_bytes vs stage1_all/runs/<c>/<r>/state.json): {len(mism)} runs'
          + ('' if mism else ': none'))
    for c, k, why in mism:
        print(f'MISMATCH {c} {k}: {why}')
    print(f'\n# NOTE: {len(notes)}' + ('' if notes else ': none'))
    for c, k, why in notes:
        print(f'NOTE {c} {k}: {why}')
    print(f'\n# runs planned {a[0]} + runs without raw files {len(runs) + len(unresolved) - a[0]} = '
          f'{len(runs) + len(unresolved)} in the run list')


def main():
    global RUNLIST
    mode = sys.argv[1] if len(sys.argv) > 1 else ''
    if mode not in ('--dry-run', 'run', 'once', 'unpark'):
        sys.exit(__doc__)
    if mode != 'unpark' and len(sys.argv) > 2:
        RUNLIST = Path(sys.argv[2]).resolve()
        if not RUNLIST.is_file():
            sys.exit(f'run list {RUNLIST} not found')
    if mode == 'unpark':
        camp, key = sys.argv[2].split('/')
        r = Run(camp, '', key, '')
        if r.st['stage'] == 'parked':
            st = r.st.pop('stage_parked', 'new')
            prefix = {'decode': 'dec'}.get(st)
            st = {'decode': 'new'}.get(st, st)   # the condor stage restarts with a fresh submission
            ts = time.strftime('%m%d%H%M%S')
            for name in list(r.st['subs']):
                if prefix and name.startswith(prefix):
                    rec = r.st['subs'].pop(name)
                    rec['superseded'] = True; rec['final'] = True
                    r.st['subs'][f'old{ts}_{name}'] = rec
            r.st['stage'] = st
            r.st.pop('parked', None)
            r.save()
            log(f'{r.name} unparked -> {r.st["stage"]}')
        return
    md5 = decoding_md5()
    if md5 != DECODING_MD5:
        sys.exit(f'refusing to run: {PIPE}/core/decoding.py has md5 {md5}, not {DECODING_MD5}')
    if mode == '--dry-run':
        dry_run()
        return
    set_cred_env()
    lock = open(S / 'redecode_daemon.lock', 'w')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit('another redecode driver holds redecode_daemon.lock')
    (S / 'redecode_daemon.pid').write_text(f'{os.getpid()} {os.uname().nodename}\n')
    log(f'daemon start ({mode}) pid {os.getpid()} on {os.uname().nodename}; run list {RUNLIST}; decoding.py md5 {md5}')
    last_du = 0
    while True:
        runs, problems = resolve_runs()
        for c, k, why in problems:
            once_per(f'resolve:{c}/{k}', f'{c}/{k} not run: {why}', secs=86400)
        try:
            if time.time() - last_du > 1800:
                last_du = time.time()
                if not nfs_ok():
                    once_per('nfs', f'PAUSED: {S} over {NFS_LIMIT_BYTES / 1e9} GB')
                    time.sleep(TICK); continue
            tick(runs)
        except Exception as e:
            import traceback
            log(f'tick error {type(e).__name__}: {e} | {traceback.format_exc().splitlines()[-3:]}')
        if mode == 'once' or (S / 'STOP').exists():
            log('daemon exit' + (' (STOP file)' if mode != 'once' else ' (once)'))
            break
        if all(r.st['stage'] in ('complete', 'parked') for r in runs):
            log('daemon exit: every run complete or parked')
            break
        time.sleep(TICK)


if __name__ == '__main__':
    main()
