# First drivers of steps 4-8 (November 2026, cmslpc)

Copied verbatim from the work folder where they ran; paths inside are that folder's, the worktree they used, and
the EOS base `/eos/uscms/store/user/murtazas/bias_scans_2026-11/`.

- `decode_feeder.sh`: step 4 (submit/lpc/submit_decoding_lpc.py) per run, cap 300 queued jobs.
- `hitfrac.py`: per-board fraction of triggers with a hit, from 10 decoded files of a run (trigger-role check).
- `steps567.sh <camp> <yaml> <run>`: step 5 (merge -n 10), step 6 (path_finder --find_alignment --seed 1), step 7 (coverage, defaults).
- `step8.sh <camp> <yaml> <run> [files_per_job]`: step 8 via submit/lpc/submit_extract_events_by_path_lpc.py.
- `upstream_daemon.sh`: after a clean decode: hitfrac, then steps 5-7 and step 8 if the yaml trig is the highest-hit board.
- `memguard.sh`: raises RequestMemory (16000, then 32000) of the memory-held jobs and releases them.
- `tally.sh`, `nq.sh`: job accounting from the event logs / queue counts.
- `merge_check.py <run dir> [n]`: step 5 check - per merged file and in total, rows and distinct events equal to its group of step-4 hits
  files (groups rebuilt with merge_feathers.get_balanced_sequential_groups). Controls: run36 n=10 EQUAL, n=9 46 mismatches.
- `est_k_may.py`: subset size k for DESY May 2025 (first k merged files, ~5,000 post-cut events per track, survival per combo from
  run38 step 11); reproduces bias_scans_mac4 subset_k.json (run40 k=7, run33 k=6).
- `tot_check.py`: median ToT/CAL code per board from loop_0 of the four step-8 combos (HV-to-board check).
- `r8_auto.sh`: round-8 driver (decode -> hit fraction -> steps 5-7 -> step 8 -> merge check, held if the yaml trig is not the top board).
- Round 9 (DESY Dec 2025 stage 1): `run_s67.sh` (steps 6-7 as a condor job, 48 GB: path_finder cannot run on ~500 MB merged
  files within the login node's 16 GB ulimit -v), `dec_post_decode.sh` (hit fraction, merge, merge check, s67 submit), `r9_auto.sh`
  (s67 -> step 8 at 48 GB with a 300-job cap), `hold_fix.sh` / `holdloop.sh` (memory-held step-8 items resubmitted at 64 GB, by
  condor_rm + new submission, no condor_qedit), `est_k_dec.py` (k rule with survival from Dec run1+run2 step 11, per board set),
  `dec_mapping.py` (round-9 mapping rows).
- Round 10: `merge_sub.py` (step 5 on the leading hits files only, n per group, to <run>/merged_sub/, with merge_feathers.process_single_group; n=2 keeps step 8 under 8 GB on Dec 2025), `est_k_dec.py` EXTRACT_DIR=extract_sub for that unit.
