"""The low-memory CE (.dat) path of core/decoding.py: process_tamalero_outputs over several files, with the frames built
by _frame_from_cols from the words _iter_words hands out, against frames written down directly from the packets the
files hold: the columns and their order, the dtypes, board = elink // 4, and every value. Empty files add nothing.

Run from TestBeam/condor_at_lxplus/:  python -m pytest tests
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import decoding  # noqa: E402

HIT_DTYPES = {'evt': 'uint32', 'bcid': 'uint16', 'l1a_counter': 'uint16', 'ea': 'uint8', 'row': 'uint8', 'col': 'uint8',
              'toa': 'uint16', 'tot': 'uint16', 'cal': 'uint16', 'board': 'uint8'}
STATUS_DTYPES = {'evt': 'uint32', 'bcid': 'uint16', 'l1a_counter': 'uint16', 'sof': 'uint8', 'eof': 'uint8',
                 'full': 'uint8', 'any_full': 'uint8', 'global_full': 'uint8', 'chipid': 'uint16', 'status': 'uint8',
                 'hits': 'uint8', 'crc': 'uint8', 'board': 'uint8'}

# Packets of three events: (bcid, l1a counter, [(elink, hits, trailer fields)]). Hits are (ea, row, col, toa, tot, cal);
# the trailer fields are sof, full, any_full, global_full, chipid, status, crc. The elinks give boards 0-3 under
# elink // 4 and other boards under any other divisor.
EVENTS = [
    (100, 7, [(0, [(0, 5, 9, 300, 100, 150), (1, 6, 2, 1023, 511, 1023)], (1, 0, 0, 0, 0x1A5, 0x01, 0x3C)),
              (5, [(2, 15, 15, 0, 0, 0)], (0, 1, 0, 3, 0x0B2, 0x3F, 0)),
              (9, [], (0, 0, 1, 0, 0x7FFF, 0x00, 0x5A))]),
    (2049, 200, [(14, [(3, 1, 1, 17, 18, 19), (0, 2, 3, 400, 200, 100), (1, 4, 5, 600, 300, 200)],
                  (1, 1, 1, 15, 0x123, 0x2A, 0xFF)),
                 (5, [(0, 0, 0, 1, 2, 3)], (0, 0, 0, 0, 0x0B2, 0x00, 0x11))]),
    (4095, 255, [(9, [(2, 8, 12, 512, 256, 128)], (1, 0, 0, 1, 0x4321, 0x10, 0x00)),
                 (0, [], (0, 0, 0, 0, 0x1A5, 0x00, 0x00))]),
]


def header(elink, bcid, l1a):
    return (elink << 40) | 0x3C5C000000 | (l1a << 14) | bcid


def hit(elink, ea, row, col, toa, tot, cal):
    return (elink << 40) | (1 << 39) | (ea << 37) | (col << 33) | (row << 29) | (toa << 19) | (tot << 10) | cal


def trailer(elink, nhits, sof, full, any_full, global_full, chipid, status, crc):
    return ((global_full << 52) | (any_full << 51) | (full << 50) | (1 << 49) | (sof << 48) | (elink << 40)
            | (chipid << 24) | (status << 16) | (nhits << 8) | crc)


def words64():
    out = []
    for bcid, l1a, packets in EVENTS:
        for elink, hits, fields in packets:
            out.append(header(elink, bcid, l1a))
            out += [hit(elink, *h) for h in hits]
            out.append(trailer(elink, len(hits), *fields))
    return out


def fifo(words):
    """32-bit FIFO entries as the CE DAQ writes them, lower half first, with an empty entry pair after every third
    word."""
    out = []
    for i, w in enumerate(words):
        out += [w & 0xFFFFFFFF, w >> 32]
        if i % 3 == 2:
            out += [0, 0]
    return np.array(out, dtype='<u4').tobytes()


def expected_frames():
    hits, status = [], []
    for evt, (bcid, l1a, packets) in enumerate(EVENTS):
        for elink, packet_hits, (sof, full, any_full, global_full, chipid, st, crc) in packets:
            for ea, row, col, toa, tot, cal in packet_hits:
                hits.append([evt, bcid, l1a, ea, row, col, toa, tot, cal, elink // 4])
            status.append([evt, bcid, l1a, sof, 1, full, any_full, global_full, chipid, st, len(packet_hits), crc,
                           elink // 4])
    return (pd.DataFrame(hits, columns=list(HIT_DTYPES)).astype(HIT_DTYPES),
            pd.DataFrame(status, columns=list(STATUS_DTYPES)).astype(STATUS_DTYPES))


def write_files(tmp_path, pieces):
    paths = []
    for i, data in enumerate(pieces):
        paths.append(tmp_path / f'loop_{i}.dat')
        paths[-1].write_bytes(data)
    return paths


def test_frames_from_several_files(tmp_path):
    """Three files cut inside packets, with an empty file among them, give the frames of the packets they hold."""
    w = words64()
    pieces = [fifo(w[:2]), fifo(w[2:11]), b'', fifo(w[11:])]   # the first and the fourth packet span a cut
    hit_df, status_df = decoding.process_tamalero_outputs(write_files(tmp_path, pieces))
    hit_ref, status_ref = expected_frames()
    assert len(hit_ref) == 8 and len(status_ref) == 7
    pd.testing.assert_frame_equal(hit_df, hit_ref)
    pd.testing.assert_frame_equal(status_df, status_ref)


@pytest.mark.parametrize('pieces', [[b''], [b'', b''], [np.zeros(8, dtype='<u4').tobytes()]],
                         ids=['one_empty', 'two_empty', 'empty_entries_only'])
def test_files_without_packets_give_empty_frames(tmp_path, pieces):
    hit_df, status_df = decoding.process_tamalero_outputs(write_files(tmp_path, pieces))
    pd.testing.assert_frame_equal(hit_df, pd.DataFrame({k: [] for k in
                                                        ['evt', 'bcid', 'l1a_counter', 'ea', 'row', 'col', 'toa',
                                                         'tot', 'cal', 'elink']}))
    pd.testing.assert_frame_equal(status_df, pd.DataFrame({k: [] for k in
                                                           ['evt', 'bcid', 'l1a_counter', 'elink', 'sof', 'eof',
                                                            'full', 'any_full', 'global_full', 'chipid', 'status',
                                                            'hits', 'crc']}))


def test_iter_words_across_chunks():
    words = np.array([0, 1, 2**40 + 5, 2**63 + 7, 2**64 - 1, 12345, 6, 7, 8, 9], dtype=np.uint64)
    out = list(decoding._iter_words(words, chunk=3))
    assert out == [0, 1, 2**40 + 5, 2**63 + 7, 2**64 - 1, 12345, 6, 7, 8, 9]
    assert all(type(x) is int for x in out)
    assert list(decoding._iter_words(np.empty(0, dtype=np.uint64))) == []


def test_frame_from_cols_matches_the_one_step_construction():
    """_frame_from_cols against pd.DataFrame(cols), board = elink // 4, drop elink, astype(..., errors='ignore'),
    also where a column holds a None and keeps its values unconverted."""
    cols = {'evt': [0, 0, 1], 'toa': [1, None, 3], 'elink': [0, 7, 13], 'cal': [5, 6, 7]}
    dtypes = {'evt': np.uint32, 'toa': np.uint16, 'cal': np.uint16, 'board': np.uint8}
    ref = pd.DataFrame(cols)
    ref['board'] = ref['elink'] // 4
    ref = ref.drop(columns=['elink']).astype(dtypes, errors='ignore')
    out = decoding._frame_from_cols({k: list(v) for k, v in cols.items()}, dtypes)
    pd.testing.assert_frame_equal(out, ref)
    assert list(out['board']) == [0, 1, 3]
    with pytest.raises(ValueError):
        decoding._frame_from_cols({'evt': [0], 'elink': [0, 1]}, dtypes)
