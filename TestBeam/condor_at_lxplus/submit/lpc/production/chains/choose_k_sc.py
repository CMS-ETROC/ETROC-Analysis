"""Suitcase: step-12 cost by the cost rule and subset size k per run when most runs have no full step-11 table.
Reference = the runs with a full step-11 table (final_<run>/nevt_*_tracks.csv). For a run without one, its per-track
event counts are taken as the reference run's (same telescope and beam) scaled by the ratio of step-8 parquet rows,
combo by combo (combos matched by their board-index set, since roles swap at run58). For a k-file prefix the counts
are further scaled by the fraction of rows in the first k files. k chosen as in choose_k.py.
usage: python choose_k_sc.py <reference run> <run> [<run> ...]"""
import csv, glob, os, re, sys
import numpy as np
import pyarrow.parquet as pq
from natsort import natsorted

camp = "cern_oct2025_suitcase"
C = "/uscms_data/d3/murtazas/bias_scans_mac3/chain/" + camp
E = "/eos/uscms/store/user/murtazas/bias_scans_2026-11/%s/%%s/extract" % camp
ref, runs = sys.argv[1], sys.argv[2:]
key = lambda combo: "".join(sorted(re.findall(r"\d", combo)))


def cost_h(n, nboot=100):
    n = n[n >= 100]
    return (len(n) * 2.75 * 60 + 0.032 * n.sum()) / 3600 * nboot / 100


def rows(run):
    out = {}
    for d in sorted(glob.glob(os.path.join(E % run, "*"))):
        files = natsorted(glob.glob(d + "/*.parquet"))
        out[key(os.path.basename(d))] = np.array([pq.ParquetFile(f).metadata.num_rows for f in files], dtype=float)
    return out


def nevt(run):
    out = {}
    for f in glob.glob("%s/final_%s/nevt_*_tracks.csv" % (C, run)):
        out[key(os.path.basename(f)[5:-11])] = np.array([float(r["nevt"]) for r in csv.DictReader(open(f))])
    return out


rref, nref = rows(ref), nevt(ref)
tot = 0
print("run N_merged full_cpu_h(source) | k mean_evt median_evt(>=300) tracks>=100 est_cpu_h(n=50) | chosen")
for run in runs:
    rr = rows(run); nv = nevt(run); exact = bool(nv)
    if not exact:
        nv = {c: nref[c] * rr[c].sum() / rref[c].sum() for c in nref}
    full = np.concatenate(list(nv.values())); fc = cost_h(full); tot += fc
    N = min(len(v) for v in rr.values())
    lines = []
    for k in range(1, N + 1):
        sc = np.concatenate([nv[c] * rr[c][:k].sum() / rr[c].sum() for c in nv])
        s100 = sc[sc >= 100]; s300 = sc[sc >= 300]
        lines.append((k, s100.mean() if len(s100) else 0, np.median(s300) if len(s300) else 0, len(s100), cost_h(sc, 50)))
    k0 = min(lines, key=lambda x: abs(x[1] - 5000))[0]; k = k0
    while k < N and lines[k - 1][2] <= 1000:
        k += 1
    for L in lines:
        if abs(L[0] - k) <= 1:
            print("%s %d %.0f(%s) | %d %.0f %.0f %d %.0f | %s" % (run, N, fc, "step 11" if exact else "scaled from " + ref,
                  L[0], L[1], L[2], L[3], L[4], "<- k" if L[0] == k else ""))
print("campaign full-statistics step-12 cost by the rule: %.0f CPU-hours" % tot)
