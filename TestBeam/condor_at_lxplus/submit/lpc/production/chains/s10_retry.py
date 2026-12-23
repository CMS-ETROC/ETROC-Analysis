#!/usr/bin/env python3
"""Step-10 retry for EOS stage-out quota failures (coordinator rule, 2026-11-02 22:45).
For one run's step 10 (state prefix ST: clusters in ST.s10.cids, earlier retries in ST.s10.resub), take the
latest attempt of every batch. If every batch whose latest attempt ended non-zero has an EOS quota error in its
stderr, resubmit each such batch as a one-job cluster (the batch index written into Arguments, Queue 1) through
gate_submit.sh, which holds the submission while the EOS user quota has fewer than 30,000 free files; record it in
ST.s10.resub as "<cluster> <batch> <jdl>" and wait for it with wait_clusters.sh. Up to 3 rounds.
Exit 0 when every batch's latest attempt ended 0; 2 on a failure without a quota error; 3 if failures remain.
usage: s10_retry.py <ST prefix> <JobBatchName> <ce|sc>   (run from the chain directory)
"""
import os, re, subprocess, sys, time

B = '/uscms_data/d3/murtazas/bias_scans_mac3'
G = B + '/gate'
ST, name, tag = sys.argv[1:4]
QUOTA = ('Disk quota exceeded', 'quota not defined or exhausted')


def say(msg):
    print(f'[{time.strftime("%F %T")}] {msg}', flush=True)


def rec(cid):
    for d in ('active', 'done'):
        f = f'{G}/{d}/{cid}'
        if os.path.exists(f):
            _, _, n, log = open(f).read().split()[:4]
            return int(n), log
    sys.exit(f'no gate record for cluster {cid}')


def ends(log, cid):
    """proc -> return value (int), 'abort' or 'abnormal', from the job event log"""
    lines = open(log, errors='replace').read().splitlines()
    out = {}
    for i, l in enumerate(lines):
        m = re.match(r'^(005|009) \((\d+)\.(\d+)\.\d+\)', l)
        if not m or m.group(2) != str(cid):
            continue
        p = int(m.group(3))
        if m.group(1) == '009':
            out[p] = 'abort'
            continue
        rv = 'abnormal'
        for l2 in lines[i + 1:i + 4]:
            m2 = re.search(r'return value (-?\d+)', l2)
            if m2:
                rv = int(m2.group(1))
                break
        out[p] = rv
    return out


def jdl_of(log):
    # <chain>/condor_logs/apply_TDC/s10_<R>/<combo>_tracks/tdc.log -> <chain>/condor_scripts/apply_TDC/s10_<R>/condor_applyTDC_<combo>_tracks.jdl
    d = os.path.dirname(log)
    tagdir = os.path.dirname(d)
    chain = os.path.dirname(os.path.dirname(os.path.dirname(tagdir)))
    return f'{chain}/condor_scripts/apply_TDC/{os.path.basename(tagdir)}/condor_applyTDC_{os.path.basename(d)}.jdl'


def latest():
    last = {}
    for cid in open(ST + '.s10.cids').read().split():
        n, log = rec(cid)
        e = ends(log, cid)
        j = jdl_of(log)
        for p in range(n):
            last[(j, p)] = (cid, p, log, e.get(p))
    if os.path.exists(ST + '.s10.resub'):
        for line in open(ST + '.s10.resub'):
            cid, p, j = line.split()
            n, log = rec(cid)
            last[(j, int(p))] = (cid, 0, log, ends(log, cid).get(0))
    return last


for rnd in range(1, 5):
    bad = sorted((k, v) for k, v in latest().items() if v[3] != 0)
    if not bad:
        say('step10: every batch has an attempt that ended 0')
        sys.exit(0)
    for (j, p), (cid, pr, log, rv) in bad:
        err = f'{os.path.dirname(log)}/{cid}.{pr}.tdc.stderr'
        txt = open(err, errors='replace').read() if os.path.exists(err) else ''
        if not any(q in txt for q in QUOTA):
            say(f'step10: batch {p} of {os.path.basename(j)}: job {cid}.{pr} ended {rv} without an EOS quota error ({err}); stop')
            sys.exit(2)
    if rnd == 4:
        say(f'step10: {len(bad)} batch(es) still failing with EOS quota errors after 3 resubmission rounds; stop')
        sys.exit(3)
    if os.environ.get('S10_DRYRUN'):
        for (j, p), (cid, pr, log, rv) in bad:
            say(f'dry run: would resubmit batch {p} of {j} (job {cid}.{pr} ended {rv})')
        sys.exit(0)
    new = []
    for (j, p), (cid, pr, log, rv) in bad:
        rj = j[:-4] + f'_batch{p}_r{rnd}.jdl'
        if not os.path.exists(j):
            say(f'step10: {j} not found; stop')
            sys.exit(2)
        s = open(j).read()
        s, na = re.subn(r'(?m)^(Arguments\s*=\s*\$\(ClusterId\)) \$\(ProcId\)', rf'\g<1> {p}', s)
        s, nq = re.subn(r'(?mi)^Queue\s+\d+\s*$', 'Queue 1', s)
        if na != 1 or nq != 1:
            say(f'step10: cannot rewrite {j} for a single batch (Arguments {na}, Queue {nq}); stop')
            sys.exit(2)
        open(rj, 'w').write(s)
        r = subprocess.run([B + '/gate_submit.sh', rj, '1', name + '_retry'], env=dict(os.environ, PRIO=tag),
                           capture_output=True, text=True)
        out = r.stdout.split()
        if r.returncode or not out:
            say(f'step10: SUBMIT FAILED {rj}: {r.stderr.strip()}')
            sys.exit(3)
        with open(ST + '.s10.resub', 'a') as f:
            f.write(f'{out[0]} {p} {j}\n')
        new.append(out[0])
        say(f'step10: resubmitted batch {p} of {os.path.basename(j)} (job {cid}.{pr} ended {rv} with an EOS quota error) as cluster {out[0]}')
    subprocess.run([B + '/wait_clusters.sh'] + new)
