"""realign_event_stream and DecodeBinary on .bin files whose words were cut 1-3 bytes off the word boundary."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
import decoding  # noqa: E402

KEY = 0b0001
BOARD = 0x17f0f
TRAILER = 0b001011 << 26


def be(words):
    return b''.join(int(w).to_bytes(4, 'big') for w in words)


def stored(stream):
    """The file as the DAQ writes it: each 4-byte group of the transmission-order stream as a little-endian word."""
    stream += b'\x00' * (-len(stream) % 4)
    return np.frombuffer(stream, dtype='>u4').astype('<u4').tobytes()


def event(evt, hits, payload=None, key=KEY, trailer=TRAILER):
    """One event on channel 0: header, second word, 40-bit frames packed big-endian, event trailer."""
    frames = [0x3C5C000000 | (5 << 14) | (evt & 0xfff)]
    frames += [(1 << 39) | (c << 33) | (r << 29) | (toa << 19) | (tot << 10) | cal for r, c, toa, tot, cal in hits]
    frames.append((BOARD << 22) | (len(hits) << 8))
    body = payload if payload is not None else b''.join(f.to_bytes(5, 'big') for f in frames)
    n40 = len(body) // 5
    body += b'\x00' * (-len(body) % 4)
    return be([0xc3a3c3a1, (key << 28) | ((evt & 0xffff) << 12) | (n40 << 2)]) + body + be([trailer])


def fillers(n, first=0, idle=0):
    """n clock fillers (0x559, payload counting from first), each followed by `idle` idle fillers (0x556)."""
    return b''.join(be([(0x559 << 20) | ((first + i) & 0xfffff)] + [(0x556 << 20) | 0xcff03] * idle) for i in range(n))


def idles(n, payload=0xcff03):
    """n idle fillers (0x556) carrying the 20-bit payload."""
    return be([(0x556 << 20) | payload] * n)


def stream_of(n, first=0):
    """n events with 0-3 random hits each, a clock filler after each."""
    rng = np.random.default_rng(first)
    out = b''
    for e in range(first, first + n):
        hits = [tuple(int(v) for v in (rng.integers(16), rng.integers(16), rng.integers(1024), rng.integers(512),
                                       rng.integers(1024))) for _ in range(int(rng.integers(0, 4)))]
        out += event(e, hits) + fillers(1, first=e)
    return out


def decode(tmp_path, name, data):
    path = tmp_path / name
    path.write_bytes(data)
    dec = decoding.DecodeBinary(firmware_key=KEY, board_id=[BOARD] * 4, file_list=[path], save_nem=None,
                                skip_fw_filler=True, skip_event_df=True, skip_crc_df=True)
    hits, _, _, filler = dec.decode_files()
    return hits.reset_index(drop=True), filler.reset_index(drop=True)


def decode_run(tmp_path, parts):
    """The hits and fillers of the files holding `parts`, decoded in order as the files of one run."""
    paths = []
    for i, data in enumerate(parts):
        paths.append(tmp_path / f'run_{i}.bin')
        paths[-1].write_bytes(data)
    dec = decoding.DecodeBinary(firmware_key=KEY, board_id=[BOARD] * 4, file_list=paths, save_nem=None,
                                skip_fw_filler=True, skip_event_df=True, skip_crc_df=True)
    hits, _, _, filler = dec.decode_files()
    return hits.reset_index(drop=True), filler.reset_index(drop=True)


def same_decode(tmp_path, raw, reference):
    """raw decodes to the same hits and fillers as the aligned stream `reference`; returns those."""
    hits_ref, filler_ref = decode(tmp_path, 'file_0.bin', stored(reference))
    hits, filler = decode(tmp_path, 'file_1.bin', raw)
    pd.testing.assert_frame_equal(hits, hits_ref)
    pd.testing.assert_frame_equal(filler, filler_ref)
    return hits_ref, filler_ref


def test_aligned_file_comes_back_unchanged():
    raw = stored(stream_of(40))
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert out is raw
    assert stats == {'events_by_shift': [40, 0, 0, 0], 'stretches_cut': 0, 'rebuilt': False, 'bytes_dropped': 0,
                     'carry': b''}


def test_aligned_file_without_events_comes_back_unchanged():
    raw = stored(be([0x5555ffff, 0x559abcde, 0] * 50))
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert out is raw
    assert not stats['rebuilt']


@pytest.mark.parametrize('n', [0, 1, 3])
def test_empty_or_tiny_file(tmp_path, n):
    raw = b'\x01' * n
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert out is raw and not stats['rebuilt']
    hits, filler = decode(tmp_path, 'file_0.bin', raw)
    assert len(hits) == 0 and len(filler) == 0


def test_stray_words_leave_an_aligned_file_unchanged():
    """Bytes that read as one clock filler one byte off the grid (0x559abcde) move nothing."""
    stray = b'\x00\x55\x9a\xbc\xde\x00\x00\x00'
    s1, s2 = stream_of(20, first=0), stream_of(20, first=20)
    raw = stored(stray + s1 + stray + be([0x12345678]) + s2 + stray)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert out is raw
    assert stats['stretches_cut'] == 0


@pytest.mark.parametrize('k', [1, 2, 3])
def test_shifted_file_decodes_like_the_aligned_one(tmp_path, k):
    s = stream_of(40)
    raw = stored(b'\xab' * k + s)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['rebuilt']
    assert stats['events_by_shift'][k] == 40
    assert out == stored(s)
    hits, _ = same_decode(tmp_path, raw, s)
    assert len(hits) > 0


def cuts_after_the_first_event(k, s):
    """The stored-word boundaries of stored(k shift bytes + s) after its first event and the clock filler after it."""
    first = k + len(stream_of(1))
    return range(first + -first % 4, len(stored(b'\xab' * k + s)), 4)


@pytest.mark.parametrize('k', [0, 1, 2, 3])
def test_a_run_cut_into_two_files_decodes_like_one_file(tmp_path, k):
    """The DAQ cuts a run into files at stored-word boundaries, inside events too; in a shifted run the word at the cut
    has bytes in both files. Every cut once the first file holds an event (which shows the offset) decodes the same
    hits and fillers as the uncut file."""
    s = stream_of(5)
    raw = stored(b'\xab' * k + s)
    hits_ref, filler_ref = decode(tmp_path, 'file_0.bin', raw)
    assert len(hits_ref) > 0
    bad = []
    for cut in cuts_after_the_first_event(k, s):
        hits, filler = decode_run(tmp_path, [raw[:cut], raw[cut:]])
        if not (hits.equals(hits_ref) and filler.equals(filler_ref)):
            bad.append(cut)
    assert bad == []


@pytest.mark.parametrize('k', [0, 1, 2, 3])
def test_the_carry_puts_the_word_at_the_cut_back_together(k):
    """The first file leaves the bytes after its last whole word (4 - k in a run shifted by k = 1-3, none unshifted);
    the second, read after them, realigns to the words that follow the first file's and reports its events at
    offset k."""
    s = stream_of(5)
    raw = stored(b'\xab' * k + s)
    for cut in cuts_after_the_first_event(k, s):
        out_a, stats_a = decoding.realign_event_stream(raw[:cut], KEY)
        assert stats_a['carry'] == bytes(reversed(raw[cut - 4:cut]))[4 - (4 - k) % 4:]   # stored little-endian
        out_b, stats_b = decoding.realign_event_stream(raw[cut:], KEY, carry=stats_a['carry'])
        assert out_a + out_b == stored(s)
        assert stats_b['events_by_shift'][k] == sum(stats_b['events_by_shift'])


def test_offset_change_between_two_events(tmp_path):
    s1, s2 = stream_of(30, first=0), stream_of(30, first=30)
    raw = stored(b'\xab' + s1 + b'\xcd\xef' + s2)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [0, 30, 0, 30]
    assert out == stored(s1 + s2)
    assert stats['bytes_dropped'] == len(raw) - len(out)
    same_decode(tmp_path, raw, s1 + s2)


def test_aligned_events_then_shifted_ones(tmp_path):
    s1, s2 = stream_of(30, first=0), stream_of(30, first=30)
    raw = stored(s1 + b'\xab' + s2)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [30, 30, 0, 0]
    assert out == stored(s1 + s2)
    same_decode(tmp_path, raw, s1 + s2)


@pytest.mark.parametrize('k', [1, 2, 3])
def test_fillers_on_both_sides_of_an_offset_change_inside_a_filler_stretch(tmp_path, k):
    """The real case: the offset changes inside a long run of idle and clock fillers between two events."""
    s1, s2 = stream_of(10, first=0), stream_of(10, first=10)
    gap1, gap2 = fillers(5, first=100, idle=20), fillers(7, first=200, idle=20)
    raw = stored(s1 + gap1 + b'\xab' * k + gap2 + s2)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'][k] == 10
    assert stats['stretches_cut'] == 1
    assert out == stored(s1 + gap1 + gap2 + s2)
    _, filler = same_decode(tmp_path, raw, s1 + gap1 + gap2 + s2)
    assert len(filler) == 10 + 5 + 7 + 10


@pytest.mark.parametrize('k', [1, 2, 3])
def test_fillers_before_the_first_event_at_another_offset(tmp_path, k):
    head, s = fillers(6, first=100, idle=5), stream_of(10)
    raw = stored(head + b'\xab' * k + s)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'][k] == 10
    assert stats['stretches_cut'] == 1
    assert out == stored(head + s)
    same_decode(tmp_path, raw, head + s)


@pytest.mark.parametrize('k', [1, 2, 3])
def test_fillers_before_the_first_event_at_its_offset(tmp_path, k):
    head, s = fillers(5, first=100), stream_of(10)
    raw = stored(b'\xab' * k + head + s)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['stretches_cut'] == 0
    assert out == stored(head + s)
    _, filler = same_decode(tmp_path, raw, head + s)
    assert len(filler) == 15


@pytest.mark.parametrize('k', [1, 2, 3])
def test_fillers_after_the_last_event_at_another_offset(tmp_path, k):
    s, tail = stream_of(10), fillers(6, first=100, idle=5)
    raw = stored(s + b'\xab' * k + tail)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [10, 0, 0, 0]
    assert stats['stretches_cut'] == 1
    assert out == stored(s + tail)
    same_decode(tmp_path, raw, s + tail)


@pytest.mark.parametrize('k', [1, 2, 3])
def test_shifted_file_without_events(tmp_path, k):
    body = fillers(20, idle=10)
    raw = stored(b'\xab' * k + body)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [0, 0, 0, 0]
    assert stats['rebuilt']
    assert out == stored(body)
    _, filler = same_decode(tmp_path, raw, body)
    assert len(filler) == 20


@pytest.mark.parametrize('kw', [dict(key=0b0010), dict(trailer=0)], ids=['wrong_key', 'no_trailer'])
def test_a_candidate_failing_a_check_is_not_an_event(kw):
    """A whole event one byte off the grid, with a wrong key or no trailer, between two aligned stretches."""
    fake = b'\xee' + event(99, [(1, 2, 3, 4, 5)], **kw) + b'\xee' * 3
    raw = stored(stream_of(20, first=0) + fake + stream_of(20, first=20))
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [40, 0, 0, 0]
    assert out is raw


def test_an_event_inside_another_event_is_not_an_event():
    """A complete event one byte off the grid inside another event's payload belongs to that payload."""
    inner = be([0xc3a3c3a1, KEY << 28, TRAILER])   # header, second word with no 40-bit words, trailer
    raw = stored(stream_of(5, first=0) + event(7, [], payload=b'\x00' + inner + b'\x00' * 3) + stream_of(5, first=8))
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [11, 0, 0, 0]
    assert out is raw


def test_header_bytes_inside_a_payload_do_not_cut_the_event():
    payload = b'\x11\x22' + b'\xc3\xa3\xc3\xa7' + b'\x10\x00\x00\x00'   # a header pattern two bytes into the payload
    s = event(7, [], payload=payload) + stream_of(3, first=8)
    out, stats = decoding.realign_event_stream(stored(b'\xab' + s), KEY)
    assert stats['events_by_shift'] == [0, 4, 0, 0]
    assert out == stored(s)


def test_a_detour_to_another_offset_inside_a_stretch(tmp_path):
    """The offset goes 0 -> 1 -> 0 inside the filler stretch between two events at offset 0."""
    s1, s2 = stream_of(10, first=0), stream_of(10, first=10)
    g1, g2, g3 = fillers(4, first=100, idle=20), fillers(6, first=200, idle=20), fillers(5, first=300, idle=20)
    raw = stored(s1 + g1 + b'\xab' + g2 + b'\xcd' * 3 + g3 + s2)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [20, 0, 0, 0]
    assert stats['stretches_cut'] == 1
    assert out == stored(s1 + g1 + g2 + g3 + s2)
    _, filler = same_decode(tmp_path, raw, s1 + g1 + g2 + g3 + s2)
    assert len(filler) == 10 + 4 + 6 + 5 + 10


def test_two_offset_changes_inside_one_stretch(tmp_path):
    """The offset goes 0 -> 1 -> 2 inside the filler stretch between an event at offset 0 and one at offset 2."""
    s1, s2 = stream_of(10, first=0), stream_of(10, first=10)
    g1, g2, g3 = fillers(4, first=100, idle=20), fillers(6, first=200, idle=20), fillers(5, first=300, idle=20)
    raw = stored(s1 + g1 + b'\xab' + g2 + b'\xcd' + g3 + s2)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [10, 0, 10, 0]
    assert stats['stretches_cut'] == 1
    assert out == stored(s1 + g1 + g2 + g3 + s2)
    _, filler = same_decode(tmp_path, raw, s1 + g1 + g2 + g3 + s2)
    assert len(filler) == 35


def test_two_offset_changes_after_the_last_event(tmp_path):
    """The offset goes 0 -> 2 -> 3 in the fillers after the last event."""
    s = stream_of(10)
    g1, g2, g3 = fillers(4, first=100, idle=20), fillers(6, first=200, idle=20), fillers(5, first=300, idle=20)
    raw = stored(s + g1 + b'\xab' * 2 + g2 + b'\xcd' + g3)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [10, 0, 0, 0]
    assert stats['stretches_cut'] == 1
    assert out == stored(s + g1 + g2 + g3)
    _, filler = same_decode(tmp_path, raw, s + g1 + g2 + g3)
    assert len(filler) == 25


def test_clock_fillers_on_both_sides_of_a_long_idle_detour_before_the_first_event(tmp_path):
    """Before the first event the offset goes 0 -> 3 -> 0: clock fillers, many idle fillers, clock fillers again
    (one real file has 29, 57,453 and 86). Both clock segments are kept."""
    c1, idle, c2, s = fillers(6, first=100), idles(400), fillers(9, first=200), stream_of(10)
    raw = stored(c1 + b'\xab' * 3 + idle + b'\xcd' + c2 + s)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [10, 0, 0, 0]
    assert stats['stretches_cut'] == 1
    assert out == stored(c1 + idle + c2 + s)
    _, filler = same_decode(tmp_path, raw, c1 + idle + c2 + s)
    assert len(filler) == 6 + 9 + 10


def test_idle_fillers_read_two_bytes_off_as_clock_fillers_do_not_move_an_offset_change(tmp_path):
    """Idle fillers 0x556c5593 read 2 bytes off give 0x5593556c, a clock filler; around an offset change the fillers
    stay on their own grids and no clock filler is made up."""
    s1, s2 = stream_of(10, first=0), stream_of(10, first=10)
    i1, i2 = idles(30, payload=0xc5593), idles(40, payload=0xc5593)
    raw = stored(s1 + i1 + b'\xab' + i2 + s2)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [10, 10, 0, 0]
    assert out == stored(s1 + i1 + i2 + s2)
    _, filler = same_decode(tmp_path, raw, s1 + i1 + i2 + s2)
    assert len(filler) == 20


def test_idle_fillers_read_two_bytes_off_as_clock_fillers_leave_an_aligned_file_unchanged():
    i = idles(30, payload=0xc5593)
    raw = stored(stream_of(10, first=0) + i + be([0x12345678]) + i + stream_of(10, first=10))
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert out is raw
    assert stats['stretches_cut'] == 0


def test_bytes_lost_inside_an_event_trailer(tmp_path):
    """The last 3 bytes of an event's trailer word are lost, so the next header starts 3 bytes before the end of the
    event: both events are found, and the hits decode as without the loss."""
    s1, s2 = stream_of(10, first=0), stream_of(10, first=11)
    lossy = event(10, [(1, 2, 3, 4, 5)])
    raw = stored(s1 + lossy[:-3] + s2)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [11, 10, 0, 0]
    hits, _ = decode(tmp_path, 'file_1.bin', raw)
    hits_ref, _ = decode(tmp_path, 'file_0.bin', stored(s1 + lossy + s2))
    pd.testing.assert_frame_equal(hits, hits_ref)


def test_a_word_that_is_not_a_filler_costs_nothing_between_fillers_at_one_offset(tmp_path):
    """Before the first event: 3 clock fillers at offset 1, then fillers at the event's offset 0 with one word that is
    not a filler among them. Keeping the 3 at offset 1 gains 3 words for one change, enough to keep them."""
    head = fillers(3, first=100) + b'\xcd' * 3 + fillers(4, first=200) + be([0x12345678]) + fillers(4, first=300)
    s = stream_of(10)
    raw = stored(b'\xab' + head + s)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['stretches_cut'] == 1
    assert out == stored(fillers(3, first=100) + fillers(4, first=200) + be([0x12345678]) + fillers(4, first=300) + s)


def test_words_after_the_last_filler_run_stay_at_the_end_of_the_file():
    """After an offset change past the last event, the words that end the file stay, at the new offset."""
    s, g1, g2 = stream_of(10), fillers(4, first=100, idle=20), fillers(6, first=200, idle=20)
    end = be([0x12345678, 0x9abcdef0])
    raw = stored(s + g1 + b'\xab' * 2 + g2 + end)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert out == stored(s + g1 + g2 + end)


def test_an_idle_filler_cut_after_its_first_byte_before_a_clock_filler(tmp_path):
    """Seen in real files: the last 3 bytes of an idle filler are lost where a clock filler follows. The byte left over
    and the first 3 bytes of the clock filler read as a firmware filler (0x555590ff) at the old offset, overlapping the
    clock filler at the new one; the clock filler is kept, before the first event and between two events."""
    i1, i2 = idles(30, payload=0x0ff01), idles(40, payload=0x0ff01)
    c1, c2 = fillers(5, first=0x0ff01), fillers(1, first=0x0ff01)
    s1, s2 = stream_of(10, first=0), stream_of(10, first=10)
    cut = idles(1, payload=0x0ff01)[:1]
    raw = stored(i1 + cut + c1 + s1 + i2 + cut + c2 + s2)
    out, stats = decoding.realign_event_stream(raw, KEY)
    assert stats['events_by_shift'] == [0, 10, 10, 0]
    assert stats['stretches_cut'] == 2
    fake = be([0x555590ff])
    assert out == stored(i1 + fake + c1 + s1 + i2 + fake + c2 + s2)
    _, filler = same_decode(tmp_path, raw, i1 + c1 + s1 + i2 + c2 + s2)
    assert len(filler) == 5 + 10 + 1 + 10
