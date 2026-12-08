"""Collect the step-13b quotes of one CERN SPS October 2025 normal-incidence campaign into boards.csv, draw resolution
vs HV per board (x = that board's own HV) and, for the control run, write the full-minus-subset comparison.
Runs on LPC. usage: python build_deliverables.py <campaign> <outdir> [pending text, e.g. "pending at 08:06"]
Every run gets its subset rows (recipe "subset: ..."); a run with a full-statistics quote (the control) also gets
full rows. A (run, board, recipe) without a finite quoted value gets an empty resolution and a `failure` text: the
pending text plus the stage the run reached, or the reason from the quote."""
import csv, glob, json, math, os, re, sys
import numpy as np
import yaml
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

camp, OUT = sys.argv[1], sys.argv[2]
PENDING = sys.argv[3] if len(sys.argv) > 3 else ""
B = "/uscms_data/d3/murtazas/bias_scans_mac3"
C = B + "/chain/" + camp
W = "/uscms_data/d3/murtazas/agent-handoff/bias-ni-2026-11/work/chain/" + camp
EX = "/eos/uscms/store/user/murtazas/bias_scans_2026-11/%s/%%s/merged_hits" % camp
YN = {"cern_oct2025_ce": "CERN_TB_2025Oct_CE.yaml", "cern_oct2025_suitcase": "CERN_TB_2025Oct_Suitcase.yaml"}[camp]
CONTROL = {"cern_oct2025_ce": "run16", "cern_oct2025_suitcase": "run97"}[camp]
Y = B + "/ETROC-Analysis/TestBeam/board_configs_yaml/" + YN
os.makedirs(OUT, exist_ok=True)
cfg = yaml.safe_load(open(Y))
RUNS = [l.split()[:2] for l in open(W + "/runs.txt") if l.strip()]
hf = {row["run_key"]: row for row in csv.DictReader(open(W + "/hitfrac.csv"))}
COLS = ["campaign", "run_key", "run_dir", "board_idx", "chip", "role_used", "role_yaml", "hv", "offset",
        "gain_mode", "power_mode", "angle", "temperature", "beam", "hit_fraction", "n_tracks",
        "resolution_ps", "stat_err_ps", "floor", "recipe", "source", "failure"]
HVSRC = "HV, offset, role: %s" % YN + (" (run_12 README: 'HV 220 for all sensors')" if camp == "cern_oct2025_ce" else "")
FLOOR = {"default": "headline (tracks step 12 ran on, >=100 events)", "100": "nevt_thresholds.standard (>=100 events)",
         "300": "nevt_thresholds.conservative (>=300 events)"}
S10 = "step 10 --batch_size 250, README cut defaults (raw TOA 100-500, distance factor 3)"


def fmt(x, nd=2):
    return "" if x is None or (isinstance(x, float) and not math.isfinite(x)) else ("%.*f" % (nd, x))


def mean_evt(label):
    n = [float(r["nevt"]) for f in glob.glob("%s/final_%s/nevt_*_tracks*.csv" % (C, label)) for r in csv.DictReader(open(f))]
    n = [x for x in n if x >= 100]
    return (sum(n) / len(n)) if n else None


def k_of(run):
    f = "%s/logs/chain_%s_sub.txt" % (C, run)
    m = re.findall(r"first (\d+) merged files", open(f).read()) if os.path.exists(f) else []
    return int(m[-1]) if m else None


def reached(label):
    st = C + "/state/" + label
    last = "not started"
    for s, name in (("s9", "step 9"), ("s10", "step 10"), ("s11", "step 11"), ("s12", "step 12"), ("s13", "step 13")):
        if os.path.exists(st + "." + s + ".done"):
            last = "done through " + name
        elif s == "s12" and os.path.exists(st + ".s12.cids"):
            last += ", step-12 jobs submitted"
    return last


def recipe(kind, run, N):
    if kind == "full":
        M = mean_evt(run)
        return ("full statistics: all %d merged files, mean %s events per track, 100 bootstrap resamples, minimum_nevt 100; "
                "quote_resolution.py defaults; %s" % (N, "%.0f" % M if M else "n/a", S10))
    k, M = k_of(run), mean_evt(run + "_sub")
    return ("subset: first %s of %d merged files, mean %s events per track, 50 bootstrap resamples, minimum_nevt 100; "
            "quote_resolution.py --min-boot 50; %s" % (k if k else "?", N, "%.0f" % M if M else "n/a", S10))


rows = []
for run, rdir in RUNS:
    if run not in cfg:
        continue
    N = len(os.listdir(EX % run))
    kinds = (["full"] if run == CONTROL or os.path.exists("%s/final_%s/quote" % (C, run)) else []) + ["subset"]
    for kind in kinds:
        label = run if kind == "full" else run + "_sub"
        qj = "%s/final_%s/quote/%s_resolution_quote.json" % (C, label, label)
        q = json.load(open(qj)) if os.path.exists(qj) else None
        rc = recipe(kind, run, N)
        src = "%s; quote %s/final_%s/quote/%s_resolution_quote.json" % (HVSRC, camp, label, label)
        for b in sorted(cfg[run]):
            u = cfg[run][b]
            role = u["role"]
            base = dict(campaign=camp, run_key=run, run_dir=rdir, board_idx=b,
                        chip="%s (%s)" % (u["short"], u["name"]), role_used=role, role_yaml=role,
                        hv=u["HV"], offset=u["offset"], gain_mode="RFSel 2 (campaign default; not in the DAQ record)",
                        power_mode="high power (campaign default; not in the DAQ record)", angle=0,
                        temperature="not recorded", beam="SPS, 120 GeV hadrons",
                        hit_fraction=hf.get(run, {}).get("ft%d" % b, ""))
            qb = (q or {}).get("boards", {}).get(role)
            if q is None or qb is None:
                why = ("%s (%s)" % (PENDING, reached(label)) if PENDING else reached(label)) if q is None \
                    else "no quoted value for role %s in %s" % (role, os.path.basename(qj))
                for fl in ("default", "100", "300"):
                    rows.append(dict(base, n_tracks="", resolution_ps="", stat_err_ps="", floor=fl,
                                     recipe=rc + "; " + FLOOR[fl], source=src if q else HVSRC, failure=why))
                continue
            kept = sum(t.get("kept", 0) for c, t in q["tables"].items() if role in t.get("boards", {}))
            v = qb.get("value")
            ok = v is not None and math.isfinite(v)
            rows.append(dict(base, n_tracks=kept, resolution_ps=fmt(v), stat_err_ps=fmt(qb.get("stat")), floor="default",
                             recipe=rc + "; " + FLOOR["default"], source=src, failure="" if ok else "quote value not finite"))
            nt = qb.get("nevt_thresholds", {})
            for name, fl in (("standard", "100"), ("conservative", "300")):
                s = nt.get(name, {})
                if s.get("present"):
                    rows.append(dict(base, n_tracks=s.get("n_tracks", ""), resolution_ps=fmt(s.get("value")),
                                     stat_err_ps=fmt(s.get("stat")), floor=fl, recipe=rc + "; " + FLOOR[fl], source=src,
                                     failure=""))
                else:
                    rows.append(dict(base, n_tracks="", resolution_ps="", stat_err_ps="", floor=fl,
                                     recipe=rc + "; " + FLOOR[fl], source=src,
                                     failure=s.get("reason", nt.get("reason", "threshold block absent"))))

with open(os.path.join(OUT, "boards.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=COLS)
    w.writeheader()
    for r in rows:
        w.writerow(r)

# control: full minus subset per board and floor
cmp_rows = []
for b in sorted(cfg[CONTROL]):
    for fl in ("default", "100", "300"):
        sel = {r["recipe"].split(":")[0]: r for r in rows if r["run_key"] == CONTROL and r["board_idx"] == b and r["floor"] == fl}
        fu, su = sel.get("full statistics"), sel.get("subset")
        if fu and su and fu["resolution_ps"] and su["resolution_ps"]:
            d = float(fu["resolution_ps"]) - float(su["resolution_ps"])
            e = math.hypot(float(fu["stat_err_ps"] or 0), float(su["stat_err_ps"] or 0))
            cmp_rows.append(dict(board_idx=b, chip=fu["chip"], role=fu["role_used"], floor=fl, full_ps=fu["resolution_ps"],
                                 full_stat_ps=fu["stat_err_ps"], subset_ps=su["resolution_ps"], subset_stat_ps=su["stat_err_ps"],
                                 full_minus_subset_ps="%.2f" % d, combined_stat_ps="%.2f" % e))
with open(os.path.join(OUT, "control_full_vs_subset.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["board_idx", "chip", "role", "floor", "full_ps", "full_stat_ps", "subset_ps",
                                      "subset_stat_ps", "full_minus_subset_ps", "combined_stat_ps"])
    w.writeheader()
    for r in cmp_rows:
        w.writerow(r)

# quick look: resolution vs that board's own HV, one panel per board, default floor, statistical error bars
COL = {"dut": "#d62728", "ref": "#1f77b4", "trig": "#2ca02c", "extra": "#9467bd"}
MK = {20: "o", 10: "s"}
nb = max(len(cfg[r]) for r, _ in RUNS if r in cfg)
ncol = (nb + 1) // 2
fig, axs = plt.subplots(2, ncol, figsize=(11, 8), sharey=True)
for b, ax in enumerate(axs.flat[:nb]):
    pts = [r for r in rows if r["board_idx"] == b and r["floor"] == "default" and r["resolution_ps"] != ""]
    chips = sorted({r["chip"] for r in rows if r["board_idx"] == b})
    for role in ("dut", "ref", "extra", "trig"):
        for off in (20, 10):
            for kind, fill in (("subset", True), ("full statistics", False)):
                sel = [r for r in pts if r["role_used"] == role and r["offset"] == off and r["recipe"].startswith(kind)]
                if not sel:
                    continue
                ax.errorbar([r["hv"] + (1.5 if not fill else 0) for r in sel], [float(r["resolution_ps"]) for r in sel],
                            yerr=[float(r["stat_err_ps"] or 0) for r in sel], fmt=MK[off], color=COL[role], capsize=3,
                            mfc=COL[role] if fill else "white", label="%s, offset %d, %s" % (role, off, "subset" if fill else "full (control)"),
                            alpha=0.85)
                for r in sel:
                    ax.annotate(r["run_key"], (r["hv"] + (1.5 if not fill else 0), float(r["resolution_ps"])),
                                textcoords="offset points", xytext=(4, 3), fontsize=6, color=COL[role])
    ax.axhline(50, ls="--", color="k", lw=1)
    ax.set_title("board %d: %s" % (b, "; ".join(c.split(" (")[0] for c in chips)), fontsize=10)
    ax.grid(alpha=0.3)
    ax.set_xlabel("bias voltage of this board (V)")
    if b % ncol == 0:
        ax.set_ylabel("time resolution (ps)")
    if pts:
        ax.legend(fontsize=6, loc="upper right")
    else:
        ax.text(0.5, 0.5, "no quoted value yet", transform=ax.transAxes, ha="center", va="center", fontsize=9)
TITLE = {"cern_oct2025_ce": "CERN SPS October 2025, CE telescope (ET2.02 PacTech New HPK-39/41/42/47)",
         "cern_oct2025_suitcase": "CERN SPS October 2025, suitcase telescope (HPK-17/18, HPK-25, FBK-LF2)"}[camp]
fig.suptitle(TITLE + ", 120 GeV hadrons, normal incidence: per-board time resolution vs bias\n"
             "step-13b quote at its headline floor (tracks >= 100 events); filled = subset recipe (first k merged files, 50 resamples), "
             "open = full statistics (control, shifted +1.5 V); error bars statistical only; RFSel 2 (campaign default); dashed 50 ps",
             fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "quicklook_resolution_vs_hv.png"), dpi=130)
print("wrote %d rows; %d default-floor rows with a value; control comparison rows %d"
      % (len(rows), sum(1 for r in rows if r["floor"] == "default" and r["resolution_ps"] != ""), len(cmp_rows)))
