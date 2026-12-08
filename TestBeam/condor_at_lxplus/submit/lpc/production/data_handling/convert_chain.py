#!/usr/bin/env python
"""Board values in the scheme of the 2026 irradiation results, for the bias-scan chains.

Scheme (ETROC-Analysis TestBeam/etroc_plots/resolution/tables.py, and the build of
board_table_irrad.csv in notes/scripts/pixel_tables/build_pixel_tables.py, process_table):
  - reference combination: boards 0-1-2 for boards 0, 1 and 2; boards 1-2-3 for board 3;
  - one track per pixel, the most populated one (largest event count) among the tracks that pass
    the cleaning and the event floor;
  - event floor 300;
  - board value = robust Gaussian mean over the pixel map (quote_resolution.board_summary),
    bar = pixel-to-pixel sigma, stat = sigma / sqrt(pixels).
The same functions of the chain's utils/quote_resolution.py are called (clean, per_pixel,
board_summary). The cleaning needs every bootstrap resample accepted: the minimum is the table's
own resample count (50 in the subset recipe, 100 in the full-statistics recipe).

Every combination, board, variant (top, central, average) and floor (none, 100, 300) is written,
with the flag `reference`. Check written per row: the all-track value at no floor against the
chain's own quote file for that combination and board (columns quote_value_ps, quote_diff_ps).

With --pixels, the per-pixel values behind the `top` variant at the 300 floor are written too, for
every combination (the gallery maps and the partner-corrected view need all three combinations
that contain a board). Same numbers as the board rows: qr.per_pixel on the selected tracks.

Usage (in the chain's environment):
  python convert_chain.py --utils <repo>/TestBeam/condor_at_lxplus/utils \
      --chain desy_may2025=<chain dir holding final_<label>/> -o boards.csv --pixels pixels.csv.gz
"""
import argparse
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

FLOORS = ("none", "100", "300")
TOKEN = re.compile(r"([a-zA-Z]+)(\d+)")


def role_index(combo):
    return {m.group(1): int(m.group(2)) for m in (TOKEN.match(t) for t in combo.split("-")) if m}


def is_reference(idx_set, board_idx):
    return (idx_set == {0, 1, 2} and board_idx in (0, 1, 2)) or (idx_set == {1, 2, 3} and board_idx == 3)


def quote_values(final_dir, label):
    for p in sorted(glob.glob(os.path.join(final_dir, "quote*", "*_resolution_quote.json"))):
        with open(p) as f:
            return json.load(f), p
    return None, None


def process(qr, campaign, final_dir, out, pix=None):
    label = os.path.basename(final_dir)[len("final_"):]
    quote, quote_path = quote_values(final_dir, label)
    for csv_path in sorted(glob.glob(os.path.join(final_dir, "resolution_table_*.csv"))):
        combo = os.path.basename(csv_path)[len("resolution_table_"):-len(".csv")]
        df = pd.read_csv(csv_path)
        roles = [r for r in qr.ROLES if "res_%s" % r in df.columns]
        ridx = role_index(combo)
        idx_set = set(ridx.values())
        nv = glob.glob(os.path.join(final_dir, "nevt_%s_*.csv" % combo))
        if not nv:
            print("NO EVENT COUNTS", csv_path, file=sys.stderr)
            continue
        keys = ["row_%s" % r for r in roles] + ["col_%s" % r for r in roles]
        df = df.merge(pd.read_csv(nv[0])[keys + ["nevt"]], on=keys, how="left")
        n_boot_max = int(df["n_boot"].max())
        args = argparse.Namespace(min_boot=n_boot_max, margin_lo=0.35, margin_hi=0.95, def_syst=0.01)
        cdf, counts = qr.clean(df, roles, args)
        for role in roles:
            b = ridx.get(role)
            central = qr.central_mask(cdf, role, roles)
            variants = {"average": cdf, "central": cdf.loc[central], "top": cdf}
            for vname, vdf in variants.items():
                for floor in FLOORS:
                    sub = vdf if floor == "none" else vdf[vdf["nevt"] >= int(floor)]
                    if vname == "top":
                        sub = sub[sub["nevt"].notna()]
                        if len(sub):
                            sub = sub.loc[sub.groupby(["row_%s" % role, "col_%s" % role])["nevt"].idxmax()]
                    if len(sub) == 0:
                        continue
                    P = qr.per_pixel(sub, role)
                    s = qr.board_summary(P, args)
                    if pix is not None and vname == "top" and floor == "300":
                        nev = sub.set_index(["row_%s" % role, "col_%s" % role])["nevt"]
                        for (r_, c_), p in P.iterrows():
                            pix.append(dict(campaign=campaign, label=label, combo=combo, board_idx=b,
                                            role=role, reference=bool(is_reference(idx_set, b)),
                                            row=int(r_), col=int(c_), value_ps=float(p["mean"]),
                                            err_ps=float(p["err"]), nevt=float(nev.loc[(r_, c_)])))
                    row = dict(campaign=campaign, label=label, combo=combo, board_idx=b, role=role,
                               reference=bool(is_reference(idx_set, b)), variant=vname, floor=floor,
                               value_ps=float(s["value"]), pixel_spread_ps=float(s["pixel_spread"]),
                               stat_ps=float(s["stat"]), n_pixels=int(s["n_pixels"]),
                               fit_valid=int(s["fit_valid"]), n_tracks_used=int(len(sub)),
                               n_tracks=counts["n_tracks"], kept=counts["kept"], min_boot=n_boot_max,
                               nevt_missing=int(df["nevt"].isna().sum()),
                               quote_value_ps=np.nan, quote_diff_ps=np.nan, quote_kept=np.nan)
                    if vname == "average" and floor == "none" and quote is not None:
                        try:
                            t = quote["tables"][combo]
                            row["quote_value_ps"] = float(t["boards"][role]["value"])
                            row["quote_diff_ps"] = row["value_ps"] - row["quote_value_ps"]
                            row["quote_kept"] = int(t["kept"])
                        except KeyError:
                            pass
                    out.append(row)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--utils", required=True, help="<repo>/TestBeam/condor_at_lxplus/utils")
    ap.add_argument("--chain", required=True, nargs="+", help="campaign=<dir holding final_<label>/>")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--pixels", help="also write the top-track floor-300 pixel values here")
    ap.add_argument("--only", nargs="*", help="process only these final_<label> folder labels")
    a = ap.parse_args()
    sys.path.insert(0, a.utils)
    import quote_resolution as qr
    out = []
    pix = [] if a.pixels else None
    for item in a.chain:
        campaign, d = item.split("=", 1)
        finals = sorted(glob.glob(os.path.join(d, "final_*")))
        if a.only:
            finals = [f for f in finals if os.path.basename(f)[len("final_"):] in a.only]
        for fd in finals:
            if os.path.isdir(fd):
                process(qr, campaign, fd, out, pix)
        print(campaign, "folders", len(finals), file=sys.stderr)
    T = pd.DataFrame(out)
    T.to_csv(a.out, index=False)
    if pix is not None:
        pd.DataFrame(pix).to_csv(a.pixels, index=False)
        print("pixel rows", len(pix), file=sys.stderr)
    g = T[T.quote_value_ps.notna()]
    print("rows", len(T), "| check rows", len(g),
          "| max |value - quote|", float(g.quote_diff_ps.abs().max()) if len(g) else None,
          "| kept mismatches", int((g.kept != g.quote_kept).sum()) if len(g) else None, file=sys.stderr)


if __name__ == "__main__":
    main()
