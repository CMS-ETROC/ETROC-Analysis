"""Step 10 (core/apply_tdc_cuts.py) on a track file whose rows all fail the cuts: no output file and no error.

When every row fails a cut, apply_raw_tdc_cuts() returns a frame with no columns. convert_to_time() must pass it
through as empty, so process_single_file() reports "Filtered to Empty" and the step does not count the file as
failed (main() exits 1 on any failed file). The same file with the reference TOA inside the window is written.

Run from TestBeam/condor_at_lxplus/:  python -m pytest tests
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import apply_tdc_cuts as step10  # noqa: E402

ROLES = {'trig': 0, 'dut': 1, 'ref': 3}
ARGS = argparse.Namespace(distance_factor=3.0, TOALower=100, TOAUpper=500, TOALowerTime=2, TOAUpperTime=10,
                          convert_first=False)


@pytest.fixture
def dirs(tmp_path, monkeypatch):
    src, out = tmp_path / 'in', tmp_path / 'out'
    src.mkdir()
    out.mkdir()
    monkeypatch.chdir(out)   # step 10 writes its output to the working directory
    return src, out


def track_file(folder, ref_toa=None):
    rng = np.random.default_rng(3)
    n = 400
    df = pd.DataFrame({'file': np.repeat([0, 1], n // 2)})
    for role in ROLES:
        df[f'toa_{role}'] = rng.integers(200, 400, n)
        df[f'tot_{role}'] = rng.integers(60, 100, n)
        df[f'cal_{role}'] = rng.integers(170, 180, n)
        df[f'HasNeighbor_{role}'] = False
    if ref_toa is not None:
        df['toa_ref'] = ref_toa
    path = folder / 'track_0.parquet'
    df.to_parquet(path)
    return path


def test_convert_to_time_passes_empty_through():
    assert step10.convert_to_time(pd.DataFrame(), ROLES).empty


def test_all_rows_cut_is_not_an_error(dirs):
    src, out = dirs
    path = track_file(src, ref_toa=900)   # outside the 100-500 TOA window applied to the ref board
    assert step10.process_single_file(path, ARGS, ROLES) == 'Filtered to Empty: track_0.parquet'
    assert list(out.iterdir()) == []


def test_rows_inside_the_window_are_written(dirs):
    src, out = dirs
    path = track_file(src)   # every TOA code in 200-400, inside the window
    assert step10.process_single_file(path, ARGS, ROLES) == 'Saved: track_0.parquet'
    saved = pd.read_parquet(out / 'track_0.parquet')
    assert len(saved) > 0
    assert {'toa_ref', 'tot_dut', 'src_row', 'trackNeighbor'} <= set(saved.columns)
