"""Step 4 (decode) on the LPC pool. LPC copy of submit/submit_decoding.py.

Same worker command per raw file (`python decoding.py -d job_<c>_<idx> -o loop_<idx>`,
one raw file per call, so the per-file outputs hits/loop_<idx>.feather and
status/status_loop_<idx>.feather are the ones the lxplus chain writes; for
.bin input, which decoding.py writes to loop_<idx>.feather and
filler_loop_<idx>.feather in the working directory, these are moved to hits/
and filler/ -- the lxplus script, which transfers only hits and status, would
lose them), but
--files_per_job raw files are decoded one after the other inside one job, to
keep the number of jobs per run small. -d may be absolute (raw data outside
your own EOS area, e.g. /eos/uscms/store/user/lpcmtdstudies/...); -o is after
the EOS base (lpc_site.eos_base_dir) unless absolute.
"""
from pathlib import Path
from jinja2 import Template
from natsort import natsorted

import argparse
import subprocess
import sys
import uuid
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'core'))
import io_utils
import lpc_site


def load_bash_template(input_dir_path, out_dir_abs):
    bash_template = """#!/bin/bash
""" + io_utils.BASH_STRICT_HEADER + """
ls -ltrh
echo ""

# LCG's setup.sh references its own internal vars (e.g. COMPILER) without
# defaults, which trips our `set -u` above even though it's not a real error.
set +u
source /cvmfs/sft.cern.ch/lcg/views/LCG_104a/x86_64-el9-gcc13-opt/setup.sh
set -u

tar -xf python_lib.tar
export PYTHONPATH=${PWD}/local/lib/python3.9/site-packages:$PYTHONPATH

cluster=$1
shift
# remaining arguments: <index>:<file name> pairs
for pair in "$@"; do
    idx=${pair%%:*}
    fname=${pair#*:}
    mkdir -p ./job_${cluster}_${idx}
    echo "Transferring ${fname}..."
    xrdcp -s {{ xrootd }}{{ eos_path }}/${fname} ./job_${cluster}_${idx}
    python decoding.py -d job_${cluster}_${idx} -o loop_${idx}
    rm -r job_${cluster}_${idx}
    # .bin (constellation) mode writes loop_<idx>.feather and filler_loop_<idx>.feather
    # in the working directory instead of hits/ and status/
    mkdir -p hits status filler
    if [ -f loop_${idx}.feather ]; then mv loop_${idx}.feather hits/; fi
    if [ -f filler_loop_${idx}.feather ]; then mv filler_loop_${idx}.feather filler/; fi
done
mkdir -p hits status filler
ls -ltrh hits status filler

# LPC workers have no root:// transfer plugin: copy the outputs to EOS here
for f in hits/* status/* filler/*; do
    if [ -f "$f" ]; then
        xrdcp -f -s "$f" "{{ xrootd }}{{ out_dir }}/$f"
        echo "Staged out: $f"
    fi
done
"""
    return Template(bash_template).render(eos_path=input_dir_path, out_dir=out_dir_abs,
                                          xrootd=lpc_site.XROOTD_PREFIX)


def load_jdl_template(log_dir, scripts_dir, transfer_files, request_memory):
    jdl_template = """universe              = vanilla
executable            = {{ scripts_dir }}/run_decode.sh
should_Transfer_Files = YES
whenToTransferOutput  = ON_EXIT
arguments             = $(ClusterId) $(flist)
transfer_Input_Files  = {{ transfer_files }}
output                = {{ log_dir }}/$(ClusterId).$(ProcId).decoding.stdout
error                 = {{ log_dir }}/$(ClusterId).$(ProcId).decoding.stderr
log                   = {{ log_dir }}/decoding.log
""" + lpc_site.jdl_site_lines(request_memory) + """Queue flist from {{ scripts_dir }}/input_list.txt
"""
    return Template(jdl_template).render(
        log_dir=log_dir,
        scripts_dir=scripts_dir,
        transfer_files=transfer_files,
    )

def make_jobs(args, log_dir, condor_scripts_dir):

    eos_base_dir = lpc_site.eos_base_dir()
    input_path = Path(eos_base_dir) / args.input_dir

    # Detect files once and keep them
    file_list = natsorted(input_path.glob('file*.bin'))
    if file_list:
        file_extension = 'bin'
    else:
        file_list = natsorted(input_path.glob('file*_CE.dat'))
        file_extension = 'dat'

    if not file_list:
        print(f"!!! ERROR: No valid files found in '{input_path}'. Exiting.")
        sys.exit(1)

    print(f"--> Auto-detected and using file extension: '{file_extension}'")
    print(f'First file: {file_list[0].name}, Last file: {file_list[-1].name}')

    entries = []
    for file_path in file_list:
        try:
            physical_idx = int(file_path.name.split('.')[0].split('_')[1])
        except (IndexError, ValueError):
            print(f"Warning: Could not parse index from {file_path.name}, skipping.")
            continue
        entries.append(f"{physical_idx}:{file_path.name}")

    n = args.files_per_job
    input_list = condor_scripts_dir / 'input_list.txt'
    with open(input_list, 'w') as f:
        for i in range(0, len(entries), n):
            f.write(" ".join(entries[i:i + n]) + "\n")
    print(f'{len(entries)} files -> {(len(entries) + n - 1) // n} jobs ({n} files per job)')

    with open(condor_scripts_dir / 'run_decode.sh', 'w') as bashfile:
        bashfile.write(load_bash_template(input_path, Path(eos_base_dir) / args.output))

    transfer_files = ", ".join(str(lpc_site.repo_file(p)) for p in ('core/decoding.py', 'utils/python_lib.tar'))
    jdl_script = load_jdl_template(
        log_dir=log_dir.resolve(),
        scripts_dir=condor_scripts_dir.resolve(),
        transfer_files=transfer_files,
        request_memory=args.request_memory,
    )

    with open(condor_scripts_dir / 'condor_decoding.jdl', 'w') as jdlfile:
        jdlfile.write(jdl_script)

## --------------------------------------
if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='submit decoding jobs on the LPC condor pool')
    parser.add_argument('-d', '--input_dir', metavar='NAME', type=str, required=True, dest='input_dir',
                        help='input directory containing .bin/.dat, after the EOS base or absolute')
    parser.add_argument('-o', '--output', metavar='NAME', type=str, required=True, dest='output',
                        help='Output directory, after the EOS base or absolute')
    parser.add_argument('--files_per_job', type=int, default=10, dest='files_per_job',
                        help='Raw files decoded (one by one) per condor job (default 10)')
    parser.add_argument('--request_memory', type=int, default=4000, dest='request_memory',
                        help='request_memory per job in MB (default 4000)')
    parser.add_argument('--condor_tag', metavar='NAME', type=str, dest='condor_tag',
                        help='Tag of the run to process on condor. If given, the tag will be used to avoid file collisions')
    parser.add_argument('--dryrun', action='store_true', dest='dryrun',
                        help='If set, condor submission will not happen')

    args = parser.parse_args()

    if args.condor_tag is None:
        runAppend = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        print(f"No --condor_tag given; auto-generated tag '{runAppend}' to avoid collisions with other submissions.")
    else:
        runAppend = args.condor_tag

    log_dir = Path('./') / 'condor_logs' / 'decoding' / f'{runAppend}'
    log_dir.mkdir(exist_ok=True, parents=True)

    condor_scripts_dir = Path('./') / 'condor_scripts' / 'decoding' / f'{runAppend}'
    condor_scripts_dir.mkdir(exist_ok=True, parents=True)

    make_jobs(args=args, log_dir=log_dir, condor_scripts_dir=condor_scripts_dir)

    if args.dryrun:
        print(f"[Dry Run] JDL: {condor_scripts_dir / 'condor_decoding.jdl'}")
        print(f"[Dry Run] Bash: {condor_scripts_dir / 'run_decode.sh'}")
        print(f"[Dry Run] Input: {condor_scripts_dir / 'input_list.txt'}")

    else:
        result = subprocess.run(lpc_site.condor_cmd('condor_submit', f'{condor_scripts_dir}/condor_decoding.jdl'))
        if result.returncode != 0:
            print(f"!!! ERROR: condor_submit failed with exit code {result.returncode}.")
            sys.exit(1)
