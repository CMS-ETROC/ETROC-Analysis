"""Per-job wall times of step-12 bootstrap jobs from their job event logs (execute 001 -> terminate 005).
usage: python s12_times.py <condor_logs/bootstrap/s12_<run> dir> [tracks_per_job]"""
import glob, re, sys, statistics as st
from datetime import datetime
d = sys.argv[1]; tpj = int(sys.argv[2]) if len(sys.argv) > 2 else 20
start, end, ok = {}, {}, {}
for f in glob.glob(d + "/*/time/bootstrap.log"):
    lines = open(f).read().splitlines()
    for i, l in enumerate(lines):
        m = re.match(r"^(00[159]) \((\d+)\.(\d+)\.\d+\) (\S+ \S+)", l)
        if not m:
            continue
        code, cid, pid, t = m.groups()
        try:
            t = datetime.strptime(t, "%Y-%m-%d %H:%M:%S")
        except ValueError:
            t = datetime.strptime("2026/" + t, "%Y/%m/%d %H:%M:%S")
        k = (cid, pid)
        if code == "001":
            start[k] = t  # last execute (restarts after eviction count from the last start)
        else:
            end[k] = t
            ok[k] = code == "005" and any("return value 0" in x for x in lines[i:i + 3])
dur = sorted((end[k] - start[k]).total_seconds() / 3600 for k in end if k in start)
print("ended %d (exit 0: %d), running/started %d" % (len(end), sum(ok.values()), len(start)))
if dur:
    print("hours per job: min %.2f median %.2f mean %.2f max %.2f -> minutes per track (mean) %.1f"
          % (dur[0], st.median(dur), st.mean(dur), dur[-1], st.mean(dur) * 60 / tpj))
