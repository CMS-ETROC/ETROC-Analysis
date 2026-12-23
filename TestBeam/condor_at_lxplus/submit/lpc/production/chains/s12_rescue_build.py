#!/usr/bin/env python3
"""Step 12r of chain_c10.sh (2026-11-24): find the step-12 bootstrap jobs that ended without finishing their tracks and
write one-track-per-job condor files for those tracks, so they run again before step 13.

LPC's SYSTEM_PERIODIC_REMOVE removes a job that runs more than 2 days; its 009 event in the job event log reads
"LPC job removed by SYSTEM_PERIODIC_REMOVE due to job running for more than 2 days". Those jobs hold the largest
tracks of a combination, the ones the quote uses. A job that exits non-zero (the job script stops at the first failing
command, e.g. an xrdcp during an EOS outage) also leaves its later tracks without output.

Every job of every step-12 cluster (state/<run>.s12.cids) is classed by the last 005/009 event of its ProcId:
  ok     005, return value 0
  exit   005, another return value or a signal          -> rerun
  2day   009, LPC's 2-day limit                         -> rerun
  other  009, another or no readable reason             -> rerun
  rm     009 "via condor_rm" (removed by hand)          -> not rerun
A job with no end event at all stops the build (exit 2): its log is incomplete (the 2026-11-22 quota period lost such
events) and what happened to it has to be found out first. The summary counts every class per cluster.

For every cluster: the gate record (gate/active|done/<cid>: "cid K N log") gives the cluster's job event log; the
step-12 JDL with that log line gives the input list (one line per job, ProcId = line index) and the output directory.
Tracks whose <stem>_boot.parquet already exists are skipped. Writes, per combination with tracks left,
condor_scripts/bootstrap/s12r_<run>/input_list_<combo>.txt (one track per line) and condor_bootstrap_<combo>.jdl (the
step-12 JDL with its output/error/log directory moved to s12r_<run> and the queue list replaced), then the list of
those JDLs (only those) in logs/s12r_<run>_jdls.txt, which chain_c10.sh hands to its stage function. gate_submit.sh
adds the worker-node exclusion and the 12 h run limit at submission (names *_rescue). Stdout is the human-readable
summary. Exit 0 also when nothing needs a rescue (empty JDL list); any inconsistency exits 2 with a message and writes
no JDL list.
usage: s12_rescue_build.py --chain-dir C --run RUN --cids CID [CID ...] [--gate DIR]
"""
import argparse
import os
import re
import sys

EVENT = re.compile(r'^(\d{3}) \((\d+)\.(\d+)\.\d+\)')
RERUN = ('exit', '2day', 'other')
CLASSES = ('ok', 'exit', '2day', 'other', 'rm')


def die(msg):
    print('ERROR: ' + msg)
    sys.exit(2)


def write_atomic(path, text):
    tmp = path + '.new'
    with open(tmp, 'w') as f:
        f.write(text)
    os.replace(tmp, path)


def jdl_value(text, key):
    m = re.findall(r'^\s*%s\s*=\s*(.*?)\s*$' % key, text, re.M | re.I)
    if len(m) != 1:
        die('expected one "%s" line, found %d' % (key, len(m)))
    return m[0]


def has_output(idir, stem):
    p = os.path.join(idir, stem + '_boot.parquet')
    return os.path.exists(p) and os.path.getsize(p) > 0


def endings(log, cid):
    """{ProcId: (class, detail)} from the last 005/009 event of each job of this cluster (classes in the docstring)."""
    lines = open(log, errors='replace').read().splitlines()
    out = {}
    for i, line in enumerate(lines):
        m = EVENT.match(line)
        if not m or m.group(2) != cid or m.group(1) not in ('005', '009'):
            continue
        body = []
        for nxt in lines[i + 1:i + 4]:
            if nxt.startswith('...') or EVENT.match(nxt):
                break
            body.append(nxt.strip())
        text = ' '.join(body)
        if m.group(1) == '005':
            rv = re.search(r'Normal termination \(return value (\d+)\)', text)
            sig = re.search(r'signal \d+', text)
            if rv and rv.group(1) == '0':
                end = ('ok', '')
            else:
                end = ('exit', 'return value ' + rv.group(1) if rv else (sig.group(0) if sig else 'unreadable end'))
        elif 'more than 2 days' in text:
            end = ('2day', '')
        elif 'via condor_rm' in text:
            end = ('rm', '')
        else:
            end = ('other', text[:100] or 'no reason line')
        out[int(m.group(3))] = end
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--chain-dir', required=True)
    ap.add_argument('--run', required=True)
    ap.add_argument('--cids', nargs='+', required=True)
    ap.add_argument('--gate', default='/uscms_data/d3/murtazas/bias_scans_mac3/gate')
    a = ap.parse_args()
    C, run = a.chain_dir.rstrip('/'), a.run
    old_tag, new_tag = '/condor_logs/bootstrap/s12_%s/' % run, '/condor_logs/bootstrap/s12r_%s/' % run
    rel_out = 'condor_scripts/bootstrap/s12r_%s' % run
    jdl_list = os.path.join(C, 'logs', 's12r_%s_jdls.txt' % run)

    # the step-12 JDLs of this run, keyed by their job event log
    dry = os.path.join(C, 'logs', 's12_%s_dryrun.txt' % run)
    jdls = sorted(set(re.findall(r'[^ \n]*\.jdl', open(dry).read())))
    by_log = {}
    for j in jdls:
        p = j if j.startswith('/') else os.path.join(C, j)
        by_log[jdl_value(open(p).read(), 'log')] = p
    if not by_log:
        die('no step-12 JDL in %s' % dry)

    todo = []  # (combo, original jdl path, original jdl text, stems)
    total = dict.fromkeys(CLASSES, 0)
    for cid in a.cids:
        rec = [os.path.join(a.gate, d, cid) for d in ('active', 'done')]
        rec = [r for r in rec if os.path.exists(r)]
        if not rec:
            die('no gate record for cluster %s' % cid)
        f = open(rec[0]).read().split()
        if len(f) != 4 or f[0] != cid:
            die('unexpected gate record %s: %r' % (rec[0], f))
        n, log = int(f[2]), f[3]
        if log not in by_log:
            die('cluster %s: its log %s belongs to no step-12 JDL of %s' % (cid, log, run))
        jp = by_log[log]
        text = open(jp).read()
        combo = os.path.basename(os.path.dirname(os.path.dirname(log)))
        ends = endings(log, cid)
        missing = [p for p in range(n) if p not in ends]
        if missing:
            die('cluster %s %s: %d of %d jobs have no end event (005/009) in %s: ProcIds %s. Find out what happened to '
                'them (condor_q, their outputs) before step 12r runs.' % (cid, combo, len(missing), n, log,
                                                                         ' '.join(map(str, missing))))
        beyond = sorted(p for p in ends if p >= n)
        if beyond:
            die('cluster %s %s: end events for ProcIds %s, beyond its %d jobs' % (cid, combo, beyond, n))
        count = dict.fromkeys(CLASSES, 0)
        for c, _ in ends.values():
            count[c] += 1
            total[c] += 1
        procs = sorted(p for p, (c, _) in ends.items() if c in RERUN)
        print('cluster %s %s: %d jobs: %d exit 0, %d removed at 2 days, %d ended otherwise (non-zero exit or signal), '
              '%d removed for another reason, %d removed by hand (not rerun)'
              % (cid, combo, n, count['ok'], count['2day'], count['exit'], count['other'], count['rm']))
        for p in procs:
            c, d = ends[p]
            if c != '2day':
                print('  job %d: %s %s' % (p, c, d))
        if not procs:
            continue
        q = re.findall(r'^\s*queue\s+stems\s+from\s+(\S+)\s*$', text, re.M | re.I)
        if len(q) != 1:
            die('%s: expected one "Queue stems from" line, found %d' % (jp, len(q)))
        lst = open(q[0]).read().split('\n')
        if lst and lst[-1] == '':
            lst = lst[:-1]
        if any(not l.strip() for l in lst) or len(lst) != n:
            die('cluster %s: input list has %d lines (blank ones included) for %d jobs' % (cid, len(lst), n))
        idir = jdl_value(text, 'initialdir')
        stems, have = [], []
        for p in procs:
            for s in lst[p].split():
                (have if has_output(idir, s) else stems).append(s)
        print('  rerun: jobs %s; %d tracks to run again, %d already have an output'
              % (' '.join(map(str, procs)), len(stems), len(have)))
        if stems:
            todo.append((combo, jp, text, stems))

    os.makedirs(os.path.join(C, rel_out), exist_ok=True)
    written = []
    for combo, jp, text, stems in todo:
        if text.count(old_tag) != 3:
            die('%s: expected the step-12 log directory 3 times (output, error, log), found %d' % (jp, text.count(old_tag)))
        lp = os.path.join(C, rel_out, 'input_list_%s.txt' % combo)
        write_atomic(lp, '\n'.join(stems) + '\n')
        new = text.replace(old_tag, new_tag)
        new, k = re.subn(r'^(\s*queue\s+stems\s+from\s+).*$', lambda m: m.group(1) + lp, new, flags=re.M | re.I)
        if k != 1:
            die('%s: expected one queue line, found %d' % (jp, k))
        rel = os.path.join(rel_out, 'condor_bootstrap_%s.jdl' % combo)
        write_atomic(os.path.join(C, rel), new)
        written.append(rel)
        print('wrote %s (%d jobs)' % (rel, len(stems)))
    write_atomic(jdl_list, ''.join(w + '\n' for w in written))
    print('all clusters: %d exit 0, %d removed at 2 days, %d ended otherwise, %d removed for another reason, '
          '%d removed by hand' % (total['ok'], total['2day'], total['exit'], total['other'], total['rm']))
    print('%d rescue JDL(s) listed in %s' % (len(written), jdl_list))


if __name__ == '__main__':
    main()
