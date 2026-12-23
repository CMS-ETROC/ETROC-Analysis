# Running the condor steps on the Fermilab LPC pool

The scripts in `submit/` are written for lxplus. The four `submit_*_lpc.py` scripts here run the same condor steps
from cmslpc, with the same worker command lines, so the outputs have the same names and contents as on lxplus:

| Step | Script | lxplus counterpart |
|---|---|---|
| 4, decode | `submit_decoding_lpc.py` | `submit/submit_decoding.py` |
| 8, extract events by path | `submit_extract_events_by_path_lpc.py` | `submit/submit_extract_events_by_path.py` |
| 10, apply TDC cuts | `submit_apply_tdc_cuts_lpc.py` | `submit/submit_apply_tdc_cuts.py` |
| 12, bootstrap | `submit_bootstrap_lpc.py` | `submit/submit_bootstrap.py` |

The steps in between (5-7, 9, 11, 13) run interactively, as in the main README. On the cmslpc login nodes a process
may use at most 16 GB of virtual memory, so step 6 on very large merged files may have to run as a batch job. In the
2026 re-analysis step 9 also ran on the pool, with `production/chains/stage2/submit_reshape_lpc.py`; that script is
kept as a record and isn't one of the supported scripts here. What differs from lxplus is collected in
`lpc_site.py`:

- EOS: paths are under `/eos/uscms/store/user/<your user name>` (set `ETROC_LPC_EOS_BASE` for another area), read
  and written through `root://cmseos.fnal.gov`. An absolute input path is used as is, so you can read raw data from
  a group area such as `/eos/uscms/store/user/lpcmtdstudies/`. The files sent with the job (the board config `-c`
  of steps 8 and 10, step 8's `-t` and `--cal_table`) should be on local disk, such as the repository or
  `/uscms_data`: an `/eos` path there is sent as a `root://` URL, which no production job used.
- Proxy: every job carries your VOMS proxy (`X509_USER_PROXY`, else `/tmp/x509up_u<uid>`); the submission stops if
  it is missing. Make one with `voms-proxy-init -voms cms` first.
- Outputs: LPC workers can't send outputs back with `output_destination = root://...`, so the worker scripts copy
  their new files to EOS with `xrdcp` at the end of the job. Step 12 is the exception: its outputs come back to
  `bootstrap_<-o>/<combo>/` in the directory you submit from, as on lxplus.
- Memory: each script asks for an explicit `--request_memory` (MB). Defaults: step 4 4000, step 8 16000, step 10
  3000, step 12 2000. Large merged files in step 8 and large raw files in step 4 can need more.
- Jobs per run: `--files_per_job` (steps 4 and 8) and `--tracks_per_job` (step 12) run several inputs one after
  the other in one job, to keep the job count of a run small. Step 10 keeps its `--batch_size`. The outputs are
  copied at the end of the job, so if one input of a job fails, the job copies nothing and its other inputs are
  redone when you resubmit it.
- Environment: the jobs source LCG_104a. `natsort` is not in it and LPC workers don't see `~/.local`, so steps 4
  and 10 ship it in `utils/python_lib.tar`. On the submit side, `source envs/load_python39.sh` (LCG_104d) as on
  lxplus. The submit scripts import `natsort` too, and LCG_104d doesn't have it either: install it once with
  `pip install --user natsort`.
- The scripts take absolute paths to the repository files, so they can be run from any directory;
  `condor_scripts/` and `condor_logs/` are created in the directory you run them from. Each takes `--dryrun`,
  which writes the job files without submitting; it still needs the proxy.

Example, step 12 for one run. `-d` is the folder holding step 10's `time/` output, or a folder with one such folder
per board combination (all are then submitted together); a relative path is under the EOS base:

```
source envs/load_python39.sh
python submit/lpc/submit_bootstrap_lpc.py -d <campaign>/<run>/tracks -o <run> --minimum_nevt 300 \
    --tracks_per_job 20 --condor_tag s12_<run> --dryrun
```

Drop `--dryrun` to submit. `production/` holds the scripts that drove these steps in the 2026 full-statistics
re-analysis, kept as a record (see its README).
