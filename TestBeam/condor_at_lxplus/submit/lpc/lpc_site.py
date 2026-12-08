"""Site settings for running the condor steps (4, 8, 10, 12) from cmslpc.

The scripts in submit/ are written for lxplus: CERN user EOS
(/eos/user/<n>/<name>, root://eosuser.cern.ch), +JobFlavour, MY.WantOS and the
Kerberos-based EOS access of the CERN schedds. The submit_*_lpc.py copies next
to this file keep the job logic and the worker command lines of those scripts
and change only what the LPC pool needs:

- EOS base /eos/uscms/store/user/<name> (override with ETROC_LPC_EOS_BASE) and
  the xrootd endpoint root://cmseos.fnal.gov;
- x509userproxy (EOS reads/writes from LPC workers need the VOMS proxy) and an
  explicit request_memory; no JobFlavour / WantOS (LPC jobs run on the submit
  node's OS, el9);
- repository files are referenced by absolute path, so the submit scripts can
  be run from any working directory (condor_scripts/, condor_logs/ and step
  12's bootstrap_<name>/ outputs are created in the current directory).
"""
import getpass
import os
import shutil
from pathlib import Path
from typing import Union

# TestBeam/condor_at_lxplus
PIPELINE_DIR = Path(__file__).resolve().parents[2]

XROOTD_PREFIX = 'root://cmseos.fnal.gov/'


def condor_cmd(tool: str, *args: str) -> list:
    """argv for a condor CLI tool. On cmslpc /usr/local/bin/condor_submit and
    condor_q are shebang-less wrappers (a first line `exec env ... python3 -x "$0"`):
    a shell runs them, but subprocess's execvp fails with ENOEXEC, so they
    are run through /bin/sh."""
    path = shutil.which(tool)
    if path is None:
        raise FileNotFoundError(f'{tool} not found on PATH')
    with open(path, 'rb') as f:
        has_shebang = f.read(2) == b'#!'
    return ([path] if has_shebang else ['/bin/sh', path]) + list(args)


def eos_base_dir(username: str = None) -> Path:
    env = os.environ.get('ETROC_LPC_EOS_BASE')
    if env:
        return Path(env)
    username = username or getpass.getuser()
    return Path(f'/eos/uscms/store/user/{username}')


def proxy_path() -> str:
    proxy = os.environ.get('X509_USER_PROXY') or f'/tmp/x509up_u{os.getuid()}'
    if not Path(proxy).is_file():
        raise FileNotFoundError(f'VOMS proxy not found at {proxy} (set X509_USER_PROXY)')
    return proxy


def jdl_site_lines(request_memory_mb: int) -> str:
    """Lines added to every LPC JDL in place of the lxplus-only ones.

    LPC execute nodes advertise no root:// file-transfer plugin, so
    output_destination = root://... never matches a slot; the worker scripts
    copy their outputs to EOS themselves (stage_out_snippet) and nothing is
    transferred back to the submit directory."""
    return (f'x509userproxy         = {proxy_path()}\n'
            f'request_memory        = {request_memory_mb}\n'
            'transfer_Output_Files = ""\n')


def mark_sandbox_snippet() -> str:
    """Bash: record the sandbox's files before the worker runs."""
    return 'ls -1A > .lpc_before\n'


def stage_out_snippet(dest_dir: str) -> str:
    """Bash: xrdcp every regular file created in the sandbox top level since
    mark_sandbox_snippet() to <dest_dir>/<name> on EOS (dest_dir: /eos/... or
    /store/..., or a shell expression such as ${OUT}). xrdcp creates missing
    parent directories. A job that legitimately writes nothing copies nothing."""
    return f'''for f in $(ls -1A | grep -vxF -f .lpc_before | grep -vxF .lpc_before || true); do
    if [ -f "$f" ]; then
        xrdcp -f -s "$f" "{XROOTD_PREFIX}{dest_dir}/$f"
        echo "Staged out: $f -> {dest_dir}/$f"
    fi
done
'''


def repo_file(rel: Union[str, Path]) -> Path:
    """core/x.py, utils/x.tar -> absolute path inside condor_at_lxplus/."""
    return PIPELINE_DIR / rel


def as_transfer_path(path: Union[str, Path]) -> str:
    """Absolute path for transfer_Input_Files; files on /eos become cmseos URLs."""
    p = Path(path)
    if not p.is_absolute():
        p = p.resolve()
    posix = p.as_posix()
    if posix.startswith('/eos/'):
        return f'{XROOTD_PREFIX}{posix}'
    return posix


def build_transfer_files(worker_script: str, *extra_paths: Union[str, Path]) -> str:
    """LPC counterpart of io_utils.build_transfer_files: same file set (worker,
    io_utils.py, extras), same existence check, absolute paths."""
    files = [repo_file(f'core/{worker_script}'), repo_file('core/io_utils.py'),
             *(Path(p) for p in extra_paths)]
    missing = [str(f) for f in files if not Path(f).is_file()]
    if missing:
        raise FileNotFoundError(f"transfer_Input_Files references missing file(s): {missing}")
    return ", ".join(as_transfer_path(f) for f in files)
