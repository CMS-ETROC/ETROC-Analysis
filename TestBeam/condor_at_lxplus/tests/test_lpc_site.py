"""submit/lpc/lpc_site.py, the site settings of the LPC submit scripts: EOS base, transfer paths, JDL site lines,
the worker stage-out and how condor tools are started.

Run from TestBeam/condor_at_lxplus/:  python -m pytest tests
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'submit' / 'lpc'))
import lpc_site  # noqa: E402


def executable(path, text):
    path.write_text(text)
    path.chmod(0o755)
    return path


def test_eos_base(monkeypatch):
    monkeypatch.delenv('ETROC_LPC_EOS_BASE', raising=False)
    assert lpc_site.eos_base_dir('someone') == Path('/eos/uscms/store/user/someone')
    monkeypatch.setenv('ETROC_LPC_EOS_BASE', '/eos/uscms/store/group/area')
    assert lpc_site.eos_base_dir('someone') == Path('/eos/uscms/store/group/area')


def test_transfer_paths(tmp_path):
    assert lpc_site.as_transfer_path('/eos/uscms/store/user/a/b.yaml') == 'root://cmseos.fnal.gov//eos/uscms/store/user/a/b.yaml'
    local = tmp_path / 'list.txt'
    local.write_text('')
    assert lpc_site.as_transfer_path(local) == str(local)

    files = lpc_site.build_transfer_files('bootstrap.py', local).split(', ')
    assert [Path(f).name for f in files] == ['bootstrap.py', 'io_utils.py', 'list.txt']
    assert all(Path(f).is_absolute() and Path(f).is_file() for f in files)
    with pytest.raises(FileNotFoundError):
        lpc_site.build_transfer_files('no_such_worker.py')


def test_jdl_lines_carry_the_proxy_and_memory(tmp_path, monkeypatch):
    proxy = tmp_path / 'proxy'
    proxy.write_text('')
    monkeypatch.setenv('X509_USER_PROXY', str(proxy))
    lines = lpc_site.jdl_site_lines(2500).splitlines()
    assert f'x509userproxy         = {proxy}' in lines
    assert 'request_memory        = 2500' in lines
    monkeypatch.setenv('X509_USER_PROXY', str(tmp_path / 'missing'))
    with pytest.raises(FileNotFoundError):
        lpc_site.jdl_site_lines(2500)


def test_stage_out_copies_only_the_new_files(tmp_path):
    """The two worker snippets run in a sandbox, with xrdcp replaced by a stub that records its arguments: the
    input that was there before the mark and the new subfolder are not copied, the two new files are."""
    log = tmp_path / 'xrdcp.log'
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    executable(bin_dir / 'xrdcp', f'#!/bin/sh\necho "$@" >> {log}\n')
    box = tmp_path / 'sandbox'
    box.mkdir()
    (box / 'input.parquet').write_text('')
    script = ('set -euo pipefail\n' + lpc_site.mark_sandbox_snippet()
              + 'touch out_1.parquet out_2.csv\nmkdir subfolder\n'
              + lpc_site.stage_out_snippet('/store/user/a/out'))
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    subprocess.run(['bash', '-c', script], cwd=box, env=env, check=True, capture_output=True)
    copied = sorted(line.split()[-1] for line in log.read_text().splitlines())
    assert copied == ['root://cmseos.fnal.gov//store/user/a/out/out_1.parquet',
                      'root://cmseos.fnal.gov//store/user/a/out/out_2.csv']


def test_stage_out_with_nothing_new(tmp_path):
    log = tmp_path / 'xrdcp.log'
    bin_dir = tmp_path / 'bin'
    bin_dir.mkdir()
    executable(bin_dir / 'xrdcp', f'#!/bin/sh\necho "$@" >> {log}\n')
    box = tmp_path / 'sandbox'
    box.mkdir()
    (box / 'input.parquet').write_text('')
    script = 'set -euo pipefail\n' + lpc_site.mark_sandbox_snippet() + lpc_site.stage_out_snippet('/store/user/a/out')
    env = dict(os.environ, PATH=f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    subprocess.run(['bash', '-c', script], cwd=box, env=env, check=True, capture_output=True)
    assert not log.exists()


def test_condor_tools_without_a_shebang_run_through_sh(tmp_path, monkeypatch):
    executable(tmp_path / 'tool_a', '#!/bin/sh\necho a\n')
    executable(tmp_path / 'tool_b', 'exec echo b\n')
    monkeypatch.setenv('PATH', f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    assert lpc_site.condor_cmd('tool_a', '-x') == [str(tmp_path / 'tool_a'), '-x']
    assert lpc_site.condor_cmd('tool_b', '-x') == ['/bin/sh', str(tmp_path / 'tool_b'), '-x']
    assert subprocess.run(lpc_site.condor_cmd('tool_b'), capture_output=True, text=True).stdout == 'b\n'
    with pytest.raises(FileNotFoundError):
        lpc_site.condor_cmd('no_such_condor_tool')
