"""Step-12 cost by the cost rule (2.75 min + 0.032 s per event per track, 100 resamples; tracks with >=100 events)
from the full-statistics step-11 tables, and the subset size k (first k merged files) per run.
The events per track of a k-file prefix are estimated as full nevt x (step-8 parquet rows in the first k files /
all rows), per combo. k = the prefix whose mean events per track (tracks >= 100 after scaling) is closest to 5,000,
raised until the median of the tracks with >= 300 events is above 1,000.
usage: python choose_k.py <campaign> <run> [<run> ...]"""
import csv, glob, os, sys
import numpy as np
import pyarrow.parquet as pq
from natsort import natsorted

camp, runs = sys.argv[1], sys.argv[2:]
C = "/uscms_data/d3/murtazas/bias_scans_mac3/chain/" + camp
E = "/eos/uscms/store/user/murtazas/bias_scans_2026-11/%s/%%s/extract" % camp


def cost_h(n, nboot=100):
    n = n[n >= 100]
    return (len(n) * 2.75 * 60 + 0.032 * n.sum()) / 3600 * nboot / 100


tot = 0
print("run N_merged full_cpu_h | k mean_evt median_evt(>=300) tracks>=100 tracks>=300 est_cpu_h(n=50) | chosen")
for run in runs:
    combos = {}
    for f in glob.glob("%s/final_%s/nevt_*_tracks.csv" % (C, run)):
        combo = os.path.basename(f)[5:-11]
        combos[combo] = np.array([float(r["nevt"]) for r in csv.DictReader(open(f))])
    full = np.concatenate(list(combos.values()))
    fc = cost_h(full); tot += fc
    frac = {}
    for combo in combos:
        files = natsorted(glob.glob(os.path.join(E % run, combo, "*.parquet")))
        rows = np.array([pq.ParquetFile(f).metadata.num_rows for f in files], dtype=float)
        frac[combo] = np.cumsum(rows) / rows.sum()
        N = len(files)
    best = None; lines = []
    for k in range(1, N + 1):
        sc = np.concatenate([combos[c] * frac[c][k - 1] for c in combos])
        s100 = sc[sc >= 100]; s300 = sc[sc >= 300]
        m = s100.mean() if len(s100) else 0; med = np.median(s300) if len(s300) else 0
        lines.append((k, m, med, len(s100), len(s300), cost_h(sc, 50)))
    k0 = min(lines, key=lambda x: abs(x[1] - 5000))[0]
    k = k0
    while k < N and lines[k - 1][2] <= 1000:
        k += 1
    for L in lines:
        if abs(L[0] - k) <= 1 or L[0] == k0:
            print("%s %d %.0f | %d %.0f %.0f %d %d %.0f | %s" % (run, N, fc, L[0], L[1], L[2], L[3], L[4], L[5],
                  "<- k" if L[0] == k else ""))
print("campaign full-statistics step-12 cost by the rule: %.0f CPU-hours" % tot)
