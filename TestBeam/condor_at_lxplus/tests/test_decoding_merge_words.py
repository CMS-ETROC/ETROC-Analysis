"""Tests of the decoder's word merging (merge_words) and packet assembly (extract_event_data), run against both
copies of the decoder: core/decoding.py and BeamTestHelpers/decode_tamalero.py. Empty FIFO entries are dropped;
every real trailer is kept, including a one-hit trailer whose CRC byte is 0 and zero-hit trailers, so their hits
and status rows survive; a data word is never dropped; a stray small word without the end-of-frame flag
does not close a packet.

Run from TestBeam/condor_at_lxplus/:  python -m pytest tests
"""
import importlib.util
from pathlib import Path

import pytest

TESTBEAM = Path(__file__).resolve().parents[2]
DECODERS = {
    'core': TESTBEAM / 'condor_at_lxplus' / 'core' / 'decoding.py',
    'helpers': TESTBEAM / 'BeamTestHelpers' / 'decode_tamalero.py',
}

EOF_FLAG = 1 << 49


@pytest.fixture(scope='module', params=sorted(DECODERS))
def dec(request):
    spec = importlib.util.spec_from_file_location(f'decoder_{request.param}', DECODERS[request.param])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def header(elink, bcid, l1a):
    return (elink << 40) | 0x3C5C000000 | (l1a << 14) | bcid


def hit(elink, row, col, toa=300, tot=100, cal=150):
    return (elink << 40) | (1 << 39) | (col << 33) | (row << 29) | (toa << 19) | (tot << 10) | cal


def trailer(elink, hits, crc):
    return EOF_FLAG | (elink << 40) | (hits << 8) | crc


def as_fifo(words64, pad_after=()):
    """Split 64-bit words into the 32-bit FIFO order (lower half first); insert empty entries after the given indices."""
    out = []
    for i, w in enumerate(words64):
        out += [w & 0xFFFFFFFF, w >> 32]
        if i in pad_after:
            out += [0, 0]
    return out


def decode(dec, words32):
    read = dec.create_tamalero_decoder(dec.format_dict)
    words = [int(w) for w in dec.merge_words(words32)]  # a list or a uint64 array; the reader takes Python ints
    hits, status = dec.extract_event_data(read(w) for w in words)[:2]
    return hits, status


def test_empty_entries_are_dropped(dec):
    assert list(dec.merge_words([0, 0, 0, 0])) == []


def test_one_hit_trailer_with_crc_zero_keeps_its_hit(dec):
    stream = as_fifo([header(0, 100, 7), hit(0, row=5, col=9), trailer(0, hits=1, crc=0)], pad_after=(2,))
    hits, status = decode(dec, stream)
    assert (hits['row'], hits['col']) == ([5], [9])
    assert (status['hits'], status['crc']) == ([1], [0])


def test_zero_hit_trailers_give_one_status_row_per_packet(dec):
    stream = as_fifo([header(4, 200, 8), trailer(4, hits=0, crc=0x5A),
                      header(0, 201, 9), trailer(0, hits=0, crc=0)])
    hits, status = decode(dec, stream)
    assert hits['row'] == []
    assert status['elink'] == [4, 0]
    assert status['hits'] == [0, 0]
    assert status['crc'] == [0x5A, 0]
    assert status['evt'] == [0, 1]


def test_empty_entries_inside_a_packet_do_not_split_it(dec):
    # elink 0: an empty entry, if kept, reads as a trailer on elink 0 and would close this packet early.
    stream = as_fifo([header(0, 300, 10), hit(0, row=1, col=2), hit(0, row=1, col=3), trailer(0, hits=2, crc=0x11)],
                     pad_after=(0, 1, 2))
    hits, status = decode(dec, stream)
    assert hits['col'] == [2, 3]
    assert status['hits'] == [2]


def test_stray_small_word_without_end_of_frame_does_not_close_a_packet(dec):
    stray = 0x05  # nonzero, lower half <= 256, no end-of-frame flag: reads as a trailer on elink 0 if kept
    stream = as_fifo([header(0, 400, 11), hit(0, row=2, col=4), stray, hit(0, row=2, col=5), trailer(0, hits=2, crc=0x22)])
    hits, status = decode(dec, stream)
    assert hits['col'] == [4, 5]
    assert status['hits'] == [2]


def test_data_word_with_a_small_lower_half_is_kept(dec):
    # TOA, TOT and the low row bits 0: the lower half is the CAL code alone, <= 256
    stream = as_fifo([header(0, 500, 12), hit(0, row=0, col=6, toa=0, tot=0, cal=100), trailer(0, hits=1, crc=0x33)])
    hits, status = decode(dec, stream)
    assert (hits['col'], hits['cal']) == ([6], [100])
    assert status['hits'] == [1]
