# The 2026 full-statistics re-analysis on the Fermilab LPC

From November 2026 the ETROC2 test-beam campaigns of 2024-2026 went through the 13-step chain of this folder again,
at full statistics, on the cmslpc batch pool at Fermilab instead of lxplus. This note records what ran, with which
version of each script, what differs from the pipeline the README describes and by how much, where the outputs are,
and how to redo any part of it. Numbers are as of 2026-12-08, while the steps 9-13 chains were still running.

The code that ran is proposed for main in four pull requests:

| PR | Contents |
|---|---|
| [#18](https://github.com/CMS-ETROC/ETROC-Analysis/pull/18) | Decoder: realignment of byte-shifted `.bin` files, the trailer rule, the low-memory CE path |
| [#19](https://github.com/CMS-ETROC/ETROC-Analysis/pull/19) | Board configs: the run blocks and roles the re-analysis used |
| [#20](https://github.com/CMS-ETROC/ETROC-Analysis/pull/20) | Step 10 with an empty track file; step 12's mixture fit, faster with the same results |
| [#21](https://github.com/CMS-ETROC/ETROC-Analysis/pull/21) | The LPC submit scripts (`submit/lpc/`) and a record of the production scripts (`submit/lpc/production/`) |

## 1. What was processed

Raw data are read from the LPC EOS group area, `/eos/uscms/store/user/lpcmtdstudies/<folder>/`. "Through step 8"
counts runs whose step-8 extract was verified; "quoted" counts runs with a full-statistics step-13 quote.

| Campaign | Key | Raw folder | Format | Through step 8 | Quoted |
|---|---|---|---|---|---|
| DESY Jun 2024 (pilot, 10 runs) | `desy_jun2024` | `desy_tb_data_Jun2024` | `.bin` | 10 | 1 |
| DESY Mar 2025, main telescope | `desy_mar2025_main` | `desy_tb_data_Mar2025/main_telescope` | `.bin` | 25 | 1 |
| DESY Mar 2025, cooling telescope | `desy_mar2025_cooling` | `desy_tb_data_Mar2025/cooling_telescope` | `.bin` | 33 | 1 |
| DESY May 2025 | `desy_may2025` | `desy_tb_data_May2025/main_tele` | `.bin` | 27 | 26 + 1, see 4.1 |
| CERN SPS May 2025 | `cern_may2025` | `CERN_tb_data_May2025` | `.bin` | 16 | 10 |
| CERN SPS Jul 2025, rack | `cern_jul2025_rack` | `CERN_tb_data_Jul2025_rack` | `.bin` | 11 | 10 |
| CERN SPS Jul 2025, suitcase | `cern_jul2025_suitcase` | `CERN_tb_data_Jul2025_suitcase` | `.bin` | 9 | 9 |
| CERN SPS Jul 2025, CE | `cern_jul2025_ce` | `CERN_tb_data_Jul2025_CE` | `.dat` | 2 | 2 |
| CERN SPS Sep 2025, suitcase | `cern_sep2025_suitcase` | `CERN_tb_data_Sep2025_suitcase` | `.bin` | 13 | 1 |
| CERN SPS Sep 2025, CE | `cern_sep2025_ce` | `CERN_tb_data_Sep2025_CE` | `.dat` | 5 | 1 |
| CERN SPS Oct 2025, suitcase | `cern_oct2025_suitcase` | `CERN_tb_data_Oct2025_suitcase` | `.bin` | 23 | 23 |
| CERN SPS Oct 2025, CE | `cern_oct2025_ce` | `CERN_tb_data_Oct2025_CE` | `.dat` | 20 | 17 |
| CERN IRRAD Oct-Nov 2025 | `irrad_octnov2025` | `IRRad_CERN_2025` | `.dat` | 13 | 1 |
| DESY Dec 2025, black box | `desy_dec2025` | `desy_tb_data_Dec2025_blackbox` | `.dat` | 43 | 1 |
| DESY Dec 2025, grey box | `desy_dec2025_greybox` | `desy_tb_data_Dec2025_greybox_cooling` | `.dat` | 37 | 0 |
| CERN IRRAD Mar 2026, H2 | `irrad_mar2026_h2` | `IRRad_CERN_2026Mar/H2_telescope` | `.dat` | 9 | 1 |
| CERN SPS Jun 2026, H6 | `cern_jun2026` | `CERN_tb_data_Jun2026` | `.dat` | 11 | 11 |
| CERN SPS Jul 2026 | `cern_jul2026` | `CERN_tb_data_Jul2026` | `.dat` | 1 | 1 |

That is 308 runs through step 8 and 117 quoted. Each campaign's first quoted run is its pilot; the others wait for
their turn at step 9 (section 2). 39 of the 117 are first quotes that stand until their replacements exist: the 26
DESY May 2025 quotes from a decode without the realignment (4.1), and 13 runs of Oct 2025 suitcase, Oct 2025 CE and
Jun 2026 that lost step-12 jobs to the 2-day limit (section 2). Before the full-statistics chains, a subset pass
(the first few merged files of each run, `production/chains/chain_sub.sh`, folders `final_<run>_sub`) gave early
numbers; nothing in this note comes from it. Notes on single rows:

- Grey box: 30 runs went through steps 4-8 a second time with the trigger board taken from the data (board 1 in the
  data, board 3 in the original config), under the key `desy_dec2025_greybox_t1`.
- Sep 2025 CE: runs 9 and 10 have no beam through the telescope (hit fraction on boards 1-3 at most 1.1 %) and are
  not chained.
- Oct 2025 CE: runs 36-38 are not quoted yet; their logged HV does not match the ToT of the boards (see the comment in
  `CERN_TB_2025Oct_CE.yaml`, PR #19).
- Black box: nine quotes from an earlier pilot are not counted (made on a decode since redone, or on run folders
  outside the run list).

Not part of this re-analysis: the 2023 campaigns, the 2024 campaigns other than the DESY Jun 2024 pilot, and the 2026
campaigns analysed on lxplus (IRRAD Mar and Jul 2026 H1/F1, DESY May 2026, DESY Aug 2026), whose lxplus results stand.

## 2. How it ran

```
raw .bin / .dat on LPC EOS
  -> [4]  decode, one raw file per decoding.py call          (condor)       \
  -> [5]  merge into ~100 MB feathers                         (login node)    |  steps 4-8 per run:
  -> [6]  find paths, --find_alignment                        (login node)    |  production/stage1/stage1_daemon.py
  -> [7]  reduce path candidates                              (login node)    |
  -> [8]  extract events by path                              (condor)       /
  -> [9]  reshape event -> track, one job per combination     (condor)       \
  -> [10] apply TDC cuts                                      (condor)        |  steps 9-13 per run:
  -> [11] count events per track                              (login node)    |  production/chains/chain_c11.sh
  -> [12] bootstrap, then [12r] rerun of removed jobs         (condor)        |
  -> [13] merge bootstrap fits, [13b] quote                   (login node)   /
```

Paths of the form `production/...` are under `submit/lpc/production/` (PR #21), copies of the scripts that ran.

**Steps 4-8** were driven per run by one daemon on one login node, with at most 10 runs in flight:

- Step 4: `submit_decoding_lpc.py`, several raw files per job. Each job's memory request comes from its largest raw
  file: (92 MB + 11.74 MB per MB of `.dat`, or 7.0 per MB of `.bin`) x 1.25, rounded up to one of the rungs
  2-48 GB. Check: one hits file per raw file and every job exit 0.
- Step 5: `merge_feathers.py`, n files per merged file (n = 1-10) so merged files come out near 100 MB. Check: merged
  events and rows equal the decoded ones.
- Steps 6-7: `path_finder.py --find_alignment --seed 1`, then `select_tracks_by_coverage.py` at its defaults.
- Step 8: `submit_extract_events_by_path_lpc.py`, two merged files per job, 2-12 GB by merged file size.
- After the extract is verified, the run's per-file hits and merged files are removed
  (`production/stage1/clear_after_extract.py`). The raw files are kept.

Oct 2025 CE runs 12-20 and 25-31, Oct 2025 suitcase, Jun 2026 and a first pass of DESY May 2025 went through steps 4-8 in early
November, before the daemon existed, with the same submit scripts and step settings run by simpler drivers
(`production/helpers/` holds the ones that were kept).

**Steps 9-13** ran as one chain process per run. All chains share a condor job budget (`production/chains/gate_submit.sh`),
and a depth gate (`production/chains/stage2/depth_gate.sh`) lets only a few runs at a time be between step 9 and the
quote, in the order 2025, 2026, 2024:

- Step 9: on condor, one job per board combination (`production/chains/stage2/submit_reshape_lpc.py`; the worker runs
  the unchanged `reshape_event_to_track.py`). The README runs this step on the login node.
- Step 10: `submit_apply_tdc_cuts_lpc.py --batch_size 250`, README defaults otherwise (raw-code TOA window 100-500,
  distance factor 3, no `--convert-first`).
- Step 11: `count_path_nevts.py`.
- Step 12: `submit_bootstrap_lpc.py --minimum_nevt 100`, several tracks per job.
- Step 12r, not in the README: the LPC pool removes any job that runs more than 2 days. In step 12 those are the jobs
  holding the largest tracks, which are the ones the quote relies on most. Step 12r reruns the tracks of removed or
  failed step-12 jobs, one track per job (`production/chains/s12_rescue_build.py`).
- Step 13: `fit_bootstrap_results.py`, then `quote_resolution.py` at its defaults.

Before step 12r existed (2026-11-24), the 2-day limit removed 80 jobs holding 369 tracks in 24 runs that had already
been quoted. Those runs go through steps 9-13 again with step 12r: 13 of them under keys ending in `_r2` (Oct 2025
suitcase runs 8, 11, 15; Oct 2025 CE runs 19, 20, 26-30; Jun 2026 runs 033, 037, 049; outputs kept apart, so the
first quotes stay until the new ones exist; 3 done by 2026-12-08), and the other 11 (DESY May 2025) as part of that
campaign's re-quote (4.1).

## 3. Which version of each script ran

The production checkouts are kept as branches `lpc-production-2026-12-08` (steps 4-8) and
`lpc-production-chains-2026-12-08` (steps 9-13) in the analysis's own repository on LPC, not on GitHub. Each step file was compared with the
history of main (blob by blob):

| Step | File | Version that ran | Against main (719422d1) |
|---|---|---|---|
| 4 | `core/decoding.py` | three versions over time, below | PR #18 |
| 6, 7b | `core/path_finder.py`, `utils/telescope_diagnostics.py` | main at b3c2949d | main adds f5c0d86f (`--apply_alignment`, off unless asked) |
| 8 | `core/extract_events_by_path.py` | main at de3b1fbc plus track-table slicing (from 2026-11-12) | main bounds memory its own way (9a587333, batches of 100 tracks); the slicing gives byte-identical output, 4.4 |
| 10 | `core/apply_tdc_cuts.py` | PR #20 at bc6a9b10 from 2026-12-01; main's before | main plus the empty-file guard, which only changes what happens when every row of a track file is cut |
| 12 | `core/bootstrap.py` | PR #20's mixture fit, without its version check | same results as main's fit (4.5); default `--minimum_nevt` 100, main 300 (the chains pass 100) |
| 12 | `core/twc_solver.py` | main at ac97d8d6 | main adds e2bde492 (streams the time-walk design to save memory; not bit-identical; not measured on these data) |
| 13b | `utils/quote_resolution.py` | main at ac97d8d6 | main adds 1190dea7 (central-hit offset), 2a12e3ae (thresholds), f5c0d86f; 4.6 |
| all | every other `core/` and `utils/` file the chain runs | main at 719422d1 | identical |

The decoder changed three times while steps 4-8 ran. The low-memory CE path (2026-11-13) changes memory only; its
output was checked identical before it went in.

| From | Decoder | Runs decoded with it |
|---|---|---|
| start | main's decoder at 76a5fff1 | the early-November runs above, DESY Dec 2025 black box (43), grey box (35 of 37) |
| 2026-11-14, 19:49 CST | plus the byte-shift realignment (PR #18) | every other run of section 1, among them all 27 DESY May 2025 runs again |
| 2026-12-04, 16:46 CST | plus the trailer rule (PR #18 at ce07eae5) | 25 runs (20 grey-box `_t1`, IRRAD Mar 2026 H2 runs 3, 7, 8, 9, Jul 2025 rack run6), none quoted yet; the re-decode of section 5 |

Every quoted run was decoded with the old trailer rule. PR #18 also carries the partial word of a byte-shifted
`.bin` stream from one file to the next (e34213d3); that only matters when one `decoding.py` call reads several
files, which never happened here (4.3).

## 4. What the changes do to the numbers

### 4.1 Byte-shifted `.bin` files (PR #18)

In some Constellation `.bin` files the event stream, or a stretch of it, sits 1-3 bytes off the 4-byte grid. The
README's decoder reads 4-byte words from byte 0, so it misses every event off the grid. The realignment finds the events at each offset. Share
of events at offsets 1-3, read from the decode logs of the re-decode (section 5), every completed run:

| Campaign | Runs | Raw files | Events | At offsets 1-3 |
|---|---|---|---|---|
| DESY Jun 2024 | 10 | 5,035 | 401,596,445 | 13.4 % |
| CERN May 2025 | 16 | 3,570 | 847,662,346 | 0.11 % |
| CERN Jul 2025 rack | 8 | 1,799 | 489,590,170 | 0.003 % |
| CERN Jul 2025 suitcase | 6 | 1,570 | 425,437,675 | 0.0002 % |
| CERN Sep 2025 suitcase | 13 | 4,509 | 1,234,849,806 | 0.0001 % |
| CERN Oct 2025 suitcase | 8 of 23 | 4,576 | 1,250,879,129 | 0.002 % |

DESY Mar and May 2025 are not re-decoded yet. A sampled census of their raw files (up to 80 files per run, 4 x 64 kB
each) put 25 % (Mar) and 28 % (May) of the event bytes in shifted files; there the shifted files are the large ones,
so the lost events may not be a random sample.

So the 26 DESY May 2025 quotes from the first pass miss the events of the shifted files, about 28 % of the event
bytes. All 27 runs were decoded again with the realignment in steps 4-8 and are being quoted again (1 done by 2026-12-08). The Oct 2025
suitcase quotes, also from a decode without the realignment, miss about 0.002 % of the events.

### 4.2 The trailer rule (PR #18)

The KCU105 `.dat` decoder dropped "padding" words by value (low 32 bits at most 256). When the trailer's chip ID is 0
(tamalero programs every chip with ID 0), that also drops the trailer of every packet with no hit and of a one-hit
packet whose CRC byte is 0 (1 in 256).
The new rule keeps a word if its low half is above 256, if it is a data word, or if it carries the end-of-frame flag.

- Hits, new decode relative to old: +0.29-0.30 % in Jul 2025 CE, +0.27-0.28 % in Sep 2025 CE, +0.18 % in Oct 2025 CE runs
  32 and 36 (whole runs), +0.29 % in DESY Dec 2025 run41 (its first two raw files). Hit times are unchanged.
- Packets with no hit now have a status row (DESY Dec 2025 run41, first file: 15 such rows before, 518,751 after),
  which efficiency-like quantities need.
- On data with lost packet headers it can lower the hit count: in IRRAD Mar 2026 H2 run1 (first file) 2,530,370 ->
  2,505,877 hits. With the old rule a packet whose trailer was dropped stayed open and took in the hits of the next,
  headerless packet, stamped with the wrong L1A and BCID; now those hits are dropped like all headerless hits.
- `.bin` data are not affected (the rule is on the `.dat` path only).

### 4.3 One raw file per decoding call

On LPC every raw file was decoded by its own `decoding.py` call. An event that crosses the boundary between two raw
files can come apart, so at most one event per boundary is lost or split. Bound, (raw files - 1) / events, from the
decode records of every completed run:

| Events per raw file | Campaigns | Bound |
|---|---|---|
| 40,000-80,000 | DESY Mar 2025 (main, cooling), DESY May 2025, DESY Jun 2024 | 0.0013-0.0025 % |
| 90,000-2,500,000 | all others | 0.0000-0.0011 % |

The largest bound for one run is 0.08 %, in a grey-box run with few events.

### 4.4 Step 8 in slices

Step 8 joins every hit with every track candidate of its pixel; a 108 MB merged file peaked at 7.8 GB. From
2026-11-12 the production version cuts the track table into slices of at most 1,000,000 joined rows
(`--max-merge-rows`) and concatenates the results: 1.27-1.31 GB peak on 104-134 MB files. Every operation after the join
groups by track and event and the output is sorted by (track, event), so the slices give the same bytes. Checked by
md5 of the output: all four combinations of one Dec 2025 file at several slice sizes, and five files the production
wrote on 2026-11-02 before the change. Main solved the same memory problem with batches of 100 tracks (9a587333), so
the slicing is not proposed for main.

### 4.5 Step 12's mixture fit (PR #20)

A one-feature `GaussianMixture` subclass with the same arithmetic as scikit-learn 1.2.2: byte-identical fits, 1.24x
faster at 124k events per track and 1.6-2.25x for small tracks on the LPC workers. PR #20 only uses it with the library
versions it was checked on (those of LCG_104a and LCG_104d).

### 4.6 The quote script

`quote_resolution.py` in the chains is main at ac97d8d6. Main has since changed how the "central" pixel pairing is
chosen (1190dea7, event-weighted mode of the (row, col) offset pair) and moved its event thresholds from 100/300 to
300/1000 (2a12e3ae). Main's script was run on four production step-13 folders (Oct 2025 CE run16, Jul 2025 rack run1,
CERN May 2025 run115, Jun 2026 run029) with the production thresholds (`--nevt-standard 100 --nevt-conservative 300`):

- the headline value, its statistical error and both threshold values are identical for all 16 boards;
- the central-hit value differs on 10 of the 16 boards, by 0.06-3.2 ps (largest: Jun 2026 run029 dut,
  94.49 -> 91.26 ps).

So central-hit values from these quotes should be recomputed with main's script before use (seconds per run, from the
step-13 folders). The resolution tables built from the chains (`production/data_handling/convert_chain.py`) take
their `central` variant from the same older function; their `top` and `average` variants do not depend on it.

### 4.7 Event floors

Step 12 ran with `--minimum_nevt 100`, so the headline quote uses tracks with at least 100 events, and the quote files
carry the 100 and 300 thresholds. Main's defaults are now 300 (step 12) and 300/1000 (quote), because a track's width
reads low at few events: 0.91, 0.95 and 0.99 of its full-sample value at 100, 300 and 1000 events
(`fixes_2026-09_quote_and_event_floor.md`). Use the 300-event values, or rerun main's `quote_resolution.py` at its
defaults on the step-13 folders, for results on main's floors.

## 5. The December 2026 re-decode

A four-board efficiency study needs the decoded hits of every board, and steps 4-8 removed those after the extract
(the extracts hold three boards per combination and no event number). So the 206 runs of that study (161 `.bin`, 45
`.dat`, among them DESY May 2026; 277,913 raw files, 2.08 TB) are being decoded again, with the PR #18 decoder at
ce07eae5, which also brings the trailer rule to the `.dat` runs. It is decode and merge only, by its
own driver (`production/redecode/redecode_daemon.py`), into its own output tree, with nothing removed. Checks per run:
one hits file per raw file, every job exit 0, merged events equal decoded events.

By 2026-12-08: the 45 `.dat` runs complete; 61 of the 161 `.bin` runs complete. In all 53 completed `.bin` runs that
also have a record from steps 4-8, events and rows are identical to that decode, as expected for a format the trailer
rule does not touch.

Packets cut short by the DAQ show up as headers without a trailer ("packet(s) dropped" in the decoder output). Their
share of all packets, per run, in 34 of the 45 `.dat` runs (the 11 runs decoded first were not counted):

| Campaign | Runs | Lost headers per run | Worst file |
|---|---|---|---|
| CERN SPS Jul, Sep, Oct 2025 CE | 18 | 0.000-0.018 % | 0.073 % |
| DESY May 2026 | 5 | 0.000-0.001 % | 0.079 % |
| CERN SPS Jun 2026 H6 | 11 | 0.97-1.14 % | 1.27 % |

A lost packet takes its hits with it. An efficiency that counts a missing packet as a miss reads low by up to the
per-board loss, so Jun 2026 needs that class kept apart (the status rows show whether a board sent a packet). A different count for
comparison: in the IRRAD 2026 H1 and F1 beam loops, 47-81 % of the packets lost their header, in 16 of 19 loops
probed.

The old-rule decodes of Oct 2025 CE and Jun 2026 that were kept in the group area were removed on 2026-12-08, after
every re-decoded run was verified and every raw folder was checked complete. They can be remade from the raw files
(7.2).

## 6. Where the outputs are

All on LPC EOS (`root://cmseos.fnal.gov`):

| What | Where |
|---|---|
| Raw data | `/eos/uscms/store/user/lpcmtdstudies/<folder>/`, section 1 |
| Step-8 extracts | `/eos/uscms/store/user/lpcmtdstudies/murtazas/etroc_reanalysis_2026-11/<campaign>/<run>/extract/` for runs started from 2026-11-16, `/eos/uscms/store/user/murtazas/bias_scans_2026-11/<campaign>/<run>/extract/` before |
| Steps 9-10 outputs | `/eos/uscms/store/user/murtazas/bias_scans_2026-11/c11/<campaign>/<run>/tracks/`, removed once the run is quoted |
| Step-12 outputs | one tarball per run, `/eos/uscms/store/user/murtazas/bias_scans_2026-11/bootstrap_archive/mac3/<campaign>/` |
| Step-13 folders and quotes | `final_<run>/` in the chain folders on `/uscms_data/d3/murtazas/bias_scans_mac{2,3,4}/chain/<campaign>/` (one folder per chain driver: mac2 Jun 2026, mac4 the DESY May 2025 first pass, mac3 everything else; `c11` is the chain version). The results archive `/eos/uscms/store/user/murtazas/etroc_tb_results/` holds the earlier subset and pilot quotes, not these |
| Re-decode (section 5) | `/eos/uscms/store/user/lpcmtdstudies/murtazas/etroc_reanalysis_2026-11/eff_redecode_2026-12/<campaign>/<run>/` (`hits/`, `merged_n<k>/`, `status/`) |

Per-file hits and merged files of steps 4-5 were removed after each run's extract was verified; the raw files are
there to remake them.

## 7. Redoing it

### 7.1 One run, with the supported scripts

From cmslpc, in `TestBeam/condor_at_lxplus/`, with a VOMS proxy and `source envs/load_python39.sh` (see
`submit/lpc/README.md` for the details, including `natsort` on the submit side):

```bash
python submit/lpc/submit_decoding_lpc.py -d <raw run folder> -o <campaign>/<run> --files_per_job 10 --dryrun
python utils/merge_feathers.py -d <hits folder> -n <n>
python core/path_finder.py -p <merged folder> --cal-label cal_tables/<run> --track-label tracks/<run> \
    -c <board config> -r <run> --find_alignment --seed 1
python utils/select_tracks_by_coverage.py -f tracks/<run>
python submit/lpc/submit_extract_events_by_path_lpc.py -d <merged folder> -t tracks/<run> -o <campaign>/<run>/extract \
    -c <board config> -r <run> --cal_table cal_tables/<run>_cal_table.csv --files_per_job 2 --dryrun
```

Then steps 9-13 as in the README, with `submit/lpc/submit_apply_tdc_cuts_lpc.py` and
`submit/lpc/submit_bootstrap_lpc.py` for steps 10 and 12; to match the production add `--minimum_nevt 100` at step 12
and `--nevt-standard 100 --nevt-conservative 300` at step 13b. Drop `--dryrun` to submit. Step 12's resampling is not
seeded, so a rerun gives statistically equivalent step-12 outputs, not identical ones; section 3 lists the other
differences from the production.

### 7.2 Decoding the old way

To reproduce a decode from before PR #18 (old trailer rule, no realignment), take the decoder as it was on main at
76a5fff1 (2026-07-17) and run it on the raw files the same way:

```bash
git show 76a5fff1:TestBeam/condor_at_lxplus/core/decoding.py > decoding_76a5fff1.py
python decoding_76a5fff1.py -d <folder with one raw file> -o <name>
```

### 7.3 The exact production settings

`submit/lpc/production/` holds the drivers as they ran, with their memory rules, gates and checks;
`submit/lpc/production/README.md` maps each folder to where it ran. They carry the paths and node names of this
production and are a record, not tools to rerun as they are.
