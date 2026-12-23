# LPC production scripts of the 2026 full-statistics re-analysis

Copies, as of 2026-12-08, of the scripts that ran the re-analysis on cmslpc outside this repository. They are kept
for the record: paths, node names and quotas inside them are those of that production, and they are not meant to be
run as they are. The supported LPC submit scripts are in `submit/lpc/`, one folder up.

| Folder | Ran from | What it does |
|---|---|---|
| `stage1/` | `stage1_all/` on cmslpc319 | Raw data to step 8 per run: decode, merge, steps 6-7, step 8 extract; a daemon (`stage1_daemon.py`) with per-run state files, its launcher, ticket forwarding, run lists, and the removal of hits and merged files once a run's extract is verified (`clear_after_extract.py`). |
| `redecode/` | `eff_checks_2026-12/redecode/` on cmslpc319 | The December 2026 re-decode with the trailer fix: decode and merge only, into its own output tree; no deletes. |
| `chains/` | `bias_scans_mac3/` on cmslpc363 | Steps 9-13 per run (`chain_c11.sh` is the version in use; `chain.sh`, `chain_c9.sh`, `chain_c10.sh`, `chain_sub.sh` are earlier ones), the shared job-slot gate (`gate_submit.sh`), memory and priority guards, rescue and retry tools for steps 10 and 12, and the deliverables builder. |
| `chains/stage2/` | `stage2_all/`, called by the chains | Step 9 on the pool (`submit_reshape_lpc.py`: one job per board combination, outputs checked on EOS) and the gate that limits how many runs are in steps 9-13 at once (`depth_gate.sh`). |
| `chains/c11/` | `bias_scans_mac3/c11/` | The run plan of the c11 chains, the preflight check, and the md5 list of the frozen board-config copies the chains read. |
| `data_handling/` | `gallery/` | Removal of step inputs after a run's quote, archiving, the hits offload from CERN, the CERN EOS mirror and the EOS uploads. |
| `helpers/` | a work folder on cmslpc | The first drivers of steps 4-8 (November 2026), used before the stage-1 daemon took over; see its README. |

Two things the scripts here depend on aren't in this folder:

- Step 8 ran with a version of `core/extract_events_by_path.py` that joins the track table in slices
  (`--max-merge-rows`, from 2026-11-12) to keep the memory of a job down. Its output parquet files have the same md5
  as those of the version without slices: all four combinations of one December 2025 file, and five files the
  production wrote on 2026-11-02, before the change. Main limits the memory of step 8 differently, by processing
  tracks in batches.
- `s67/run38/s67.jdl`, the job file `helpers/dec_post_decode.sh` copies for each run, isn't kept.
