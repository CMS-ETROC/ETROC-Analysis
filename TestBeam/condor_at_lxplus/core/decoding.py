from pathlib import Path
from crc import Calculator, Configuration
from tqdm import tqdm
from natsort import natsorted

import numpy as np
import pandas as pd
import json
import struct, time
import io
import re
import bisect
import argparse
import gc # Import the garbage collector

## --------------- Tamalero Decoding Class -----------------------
## --------------------------------------
format_dict = {
    'nbits': 40,
    'bitorder': 'reversed',
    'identifiers': {
        'header': {
            'frame': 0x3C5C000000,
            'mask': 0xFFFFC00000,
        },
        'data': {
          'frame': 0x8000000000,
          'mask': 0x8000000000,
        },
        'filler': {
          'frame': 0x3C5C800000,
          'mask': 0xFFFFC00000,
        },
        'trailer': {
          'frame': 0x0000000000,
          'mask': 0x8000000000,
        },
    },
    'types': ['ea', 'col_id', 'row_id', 'toa', 'cal', 'tot', 'elink', 'full', 'any_full', 'global_full'],
    'data': {
        'header': {
            'elink': {
                'mask': 0xFF0000000000,
                'shift': 40,
            },
            'sof': {
                'mask': 0x1000000000000,
                'shift': 48,
            },
            'eof': {
                'mask': 0x2000000000000,
                'shift': 49,
            },
            'full': {
                'mask': 0x4000000000000,
                'shift': 50,
            },
            'any_full': {
                'mask': 0x8000000000000,
                'shift': 51,
            },
            'global_full': {
                'mask': 0xF0000000000000,
                'shift': 52,
            },
            'l1counter': {
                'mask': 0x00003FC000,
                'shift': 14,
            },
            'type': {
                'mask': 0x0000003000,
                'shift': 12,
            },
            'bcid': {
                'mask': 0x0000000FFF,
                'shift': 0,
            },
        },
        'data': {
            'elink': {
                'mask': 0xFF0000000000,
                'shift': 40
            },
            'sof': {
                'mask': 0x1000000000000,
                'shift': 48
            },
            'eof': {
                'mask': 0x2000000000000,
                'shift': 49
            },
            'full': {
                'mask': 0x4000000000000,
                'shift': 50
            },
            'any_full': {
                'mask': 0x8000000000000,
                'shift': 51
            },
            'global_full': {
                'mask': 0xF0000000000000,
                'shift': 52
            },
            'ea': {
                'mask': 0x6000000000,
                'shift': 37
            },
            'col_id': {
                'mask': 0x1E00000000,
                'shift': 33
            },
            'row_id': {
                'mask': 0x01E0000000,
                'shift': 29
            },
            # random test pattern specific
            'col_id2': {
                'mask': 0x001E000000,
                'shift': 25
            },
            'row_id2': {
                'mask': 0x0001E00000,
                'shift': 21
            },
            'bcid': {
                'mask': 0x00001FFE00,
                'shift': 9
            },
            'counter_a': {
                'mask': 0x00000001FF,
                'shift': 0
            },
            'counter_b': {
                'mask': 0x1FFE00,
                'shift': 9
            },
            'test_pattern': {
                'mask': 0xff,  # should be 9 bits according to manual, but bit 9 is (almost) always 1
                'shift': 0
            },
            # generic portion of the data
            'data': {
                'mask': 0x001FFFFFFF,
                'shift': 0
            },
            'toa': {
                'mask': 0x1ff80000,
                'shift': 19
            },
            'tot': {
                'mask': 0x0007fc00,
                'shift': 10
            },
            'cal': {
                'mask': 0x000003ff,
                'shift': 0
            }
        },
        'trailer': {
            'elink': {
                'mask': 0xFF0000000000,
                'shift': 40
            },
            'sof': {
                'mask': 0x1000000000000,
                'shift': 48
            },
            'eof': {
                'mask': 0x2000000000000,
                'shift': 49
            },
            'full': {
                'mask': 0x4000000000000,
                'shift': 50
            },
            'any_full': {
                'mask': 0x8000000000000,
                'shift': 51
            },
            'global_full': {
                'mask': 0xF0000000000000,
                'shift': 52
            },
            'chipid': {
                'mask': 0x7FFFC00000,
                'shift': 24
            },
            'status': {
                'mask': 0x00003F0000,
                'shift': 16
            },
            'hits': {
                'mask': 0x000000FF00,
                'shift': 8
            },
            'crc': {
                'mask': 0x00000000FF,
                'shift': 0
            }
        },
        'filler': {
            'elink': {
                'mask': 0xFF0000000000,
                'shift': 40
            },
            'sof': {
                'mask': 0x1000000000000,
                'shift': 48
            },
            'eof': {
                'mask': 0x2000000000000,
                'shift': 49
            },
            'full': {
                'mask': 0x4000000000000,
                'shift': 50
            },
            'any_full': {
                'mask': 0x8000000000000,
                'shift': 51
            },
            'global_full': {
                'mask': 0xF0000000000000,
                'shift': 52
            },
            'l1counter': {
                'mask': 0x00003FC000,
                'shift': 14
            },
            'ebs': {
                'mask': 0x0000003000,
                'shift': 12
            },
            'bcid': {
                'mask': 0x0000000FFF,
                'shift': 0
            }
        }
    }
}

def create_tamalero_decoder(fmt_dict):
    """Factory function with pre-compiled extractor lambdas."""

    # 1. Pre-calculate ID rules
    id_rules = [
        (id_name, val['frame'], val['mask'])
        for id_name, val in fmt_dict['identifiers'].items()
    ]

    # 2. Build the rule lists
    raw_rules = {}
    for data_type, fields in fmt_dict['data'].items():
        raw_rules[data_type] = [
            (d, fields[d]['mask'], fields[d]['shift']) for d in fields
        ]

    raw_rules['data'] = [
        (d, fmt_dict['data']['data'][d]['mask'], fmt_dict['data']['data'][d]['shift'])
        for d in fmt_dict['types']
    ]

    # 3. PRE-COMPILE EXTRACTORS
    # We turn the rule lists into highly optimized lambda functions.
    # The default argument `r=rules` binds the specific ruleset to the lambda's local scope,
    # meaning the lambda doesn't have to look up `rules` in the outer scope.
    extractors = {
        d_type: lambda v, r=rules: {d: (v & m) >> s for d, m, s in r}
        for d_type, rules in raw_rules.items()
    }

    # 4. Define the read function
    def read(val, quiet=True):
        data_type = None

        # Identify type
        for id_name, frame, mask in id_rules:
            if frame == (val & mask):
                data_type = id_name
                break

        if data_type is None:
            if not quiet:
                print("Found data of type None:", val)
            return None, {}

        # O(1) LOOKUP & EXECUTION: Instantly generate the dictionary
        res = extractors[data_type](val)

        if not quiet:
            res['raw'] = hex(val & 0xFFFFFFFFFF)
            res['raw_full'] = hex(val)
            res['meta'] = hex((val >> 40) & 0xFFFFFF)
            print(f"Found data of type {data_type}:", res)

        return data_type, res

    return read

## --------------------------------------
def merge_words(res):
    """
    Optimized merge_words: Converts to NumPy array only once and prevents
    unnecessary memory copying during bitwise operations. (Optimization 1)
    """
    if len(res) == 0:
        return []

    arr0 = np.array(res[0::2], dtype=np.uint64)
    arr1 = np.array(res[1::2], dtype=np.uint64)

    len_cut = min(len(arr0), len(arr1))
    arr0, arr1 = arr0[:len_cut], arr1[:len_cut]

    # Keep a word if its lower half is above 256, if it is a data word (bit 39 of the 64-bit word, 0x80 in the
    # upper half), or if it carries the end-of-frame flag (bit 49, 0x20000 in the upper half), which every
    # trailer carries. A threshold on the lower half alone dropped zero-hit trailers and one-hit trailers whose
    # CRC byte is 0 (lower half <= 256), and with them those packets and their hits. Dropped: empty FIFO entries
    # (both halves zero) and stray trailer-shaped words with a small lower half and no flag, which would close
    # packets early. Headers always have a lower half above 256.
    keep = (arr0 > 256) | ((arr1 & np.uint64(0x20080)) != 0)

    return arr0[keep] | (arr1[keep] << 32)


def _iter_words(words, chunk=1 << 20):
    """Python ints of a uint64 array, converted one chunk at a time (a full .tolist() cost ~40 B per word)."""
    for i in range(0, len(words), chunk):
        yield from words[i:i + chunk].tolist()


def _frame_from_cols(cols, dtype_map):
    """pd.DataFrame(cols) -> ['board'] = elink // 4 -> drop elink -> astype(dtype_map, errors='ignore'), one column at a
    time so each Python list is freed as soon as it is converted."""
    if len({len(v) for v in cols.values()}) > 1:
        raise ValueError('All arrays must be of the same length')
    out = {}
    elink = None
    for k in list(cols):
        s = pd.Series(cols.pop(k))
        if k == 'elink':
            elink = s
            continue
        out[k] = s.astype(dtype_map[k], errors='ignore') if k in dtype_map else s
        del s
    board = elink // 4
    del elink
    out['board'] = board.astype(dtype_map['board'], errors='ignore')
    return pd.DataFrame(out)

def extract_event_data(unpacked_data_list):
    """
    Single-pass columnar accumulator that builds BOTH hit and status data simultaneously.
    Allows status generation even if the packet contains zero hit data.
    """
    # Pre-allocate dictionaries for both DataFrames
    hit_cols = {
        'evt': [], 'bcid': [], 'l1a_counter': [], 'ea': [],
        'row': [], 'col': [], 'toa': [], 'tot': [], 'cal': [], 'elink': []
    }

    status_cols = {
        'evt': [], 'bcid': [], 'l1a_counter': [], 'elink': [],
        'sof': [], 'eof': [], 'full': [], 'any_full': [], 'global_full': [],
        'chipid': [], 'status': [], 'hits': [], 'crc': []
    }

    pending_packets = {}
    event_counter = -1
    current_bcid = -1
    current_l1acounter = -1
    dropped_packets = 0

    for record_type, record_data in unpacked_data_list:
        if not record_type or not record_data:
            continue

        elink = record_data.get('elink')
        if elink is None:
            continue

        if record_type == 'header':
            if elink in pending_packets:
                # Previous header on this elink never got a matching trailer; its data is lost.
                dropped_packets += 1
            pending_packets[elink] = {'header': record_data, 'data': []}

        elif record_type == 'data':
            if elink in pending_packets:
                pending_packets[elink]['data'].append(record_data)

        elif record_type == 'trailer':
            if elink in pending_packets:
                packet = pending_packets.pop(elink)

                packet_bcid = packet['header'].get('bcid')
                packet_l1acounter = packet['header'].get('l1counter')

                if packet_bcid is None:
                    continue

                # Event counter logic
                if packet_bcid != current_bcid and packet_l1acounter != current_l1acounter:
                    event_counter += 1
                current_bcid = packet_bcid
                current_l1acounter = packet_l1acounter

                # 1. POPULATE HIT COLUMNS
                # If packet['data'] is empty, this loop safely skips and nothing is appended to hit_cols
                for data_hit in packet['data']:
                    hit_cols['evt'].append(event_counter)
                    hit_cols['bcid'].append(current_bcid)
                    hit_cols['l1a_counter'].append(current_l1acounter)
                    hit_cols['ea'].append(data_hit.get('ea'))
                    hit_cols['row'].append(data_hit.get('row_id'))
                    hit_cols['col'].append(data_hit.get('col_id'))
                    hit_cols['toa'].append(data_hit.get('toa'))
                    hit_cols['tot'].append(data_hit.get('tot'))
                    hit_cols['cal'].append(data_hit.get('cal'))
                    hit_cols['elink'].append(data_hit.get('elink'))

                # 2. POPULATE STATUS COLUMNS
                # This always runs for every valid header-trailer pair, regardless of hit count
                status_cols['evt'].append(event_counter)
                status_cols['bcid'].append(current_bcid)
                status_cols['l1a_counter'].append(current_l1acounter)
                status_cols['elink'].append(packet['header'].get('elink'))
                status_cols['sof'].append(record_data.get('sof'))
                status_cols['eof'].append(record_data.get('eof'))
                status_cols['full'].append(record_data.get('full'))
                status_cols['any_full'].append(record_data.get('any_full'))
                status_cols['global_full'].append(record_data.get('global_full'))
                status_cols['chipid'].append(record_data.get('chipid'))
                status_cols['status'].append(record_data.get('status'))
                status_cols['hits'].append(record_data.get('hits'))
                status_cols['crc'].append(record_data.get('crc'))

    if dropped_packets:
        print(f"  -> Warning: {dropped_packets} packet(s) dropped (header without matching trailer).")

    return hit_cols, status_cols

## --------------------------------------
def process_tamalero_outputs(input_files: list):

    start_time = time.monotonic()
    print("\n" + "="*35)
    print("Decode binary format to feather")
    print("="*35)

    all_merged_data = []  # one uint64 array per input file
    print("\n[1/5] Reading and merging binary data...")

    for ifile in input_files:
        with open(ifile, 'rb') as f:
            bin_data = f.read()
            # uint32 view of the file (no copy); a tuple of Python ints cost ~10x the file size in RAM
            raw_data = np.frombuffer(bin_data, dtype='<u4')

        # Merge data and add directly to our master flat list
        all_merged_data.append(np.asarray(merge_words(raw_data), dtype=np.uint64))
        del raw_data, bin_data

    all_merged_data = np.concatenate(all_merged_data) if all_merged_data else np.empty(0, dtype=np.uint64)
    print(f"  -> Total words merged: {len(all_merged_data):,}")

    print("\n[2/5] Initializing functional decoder...")
    fast_read_func = create_tamalero_decoder(format_dict)

    print("\n[3/5] Decoding stream and accumulating columns...")
    unpacked_data_gen = (fast_read_func(x) for x in _iter_words(all_merged_data))
    hit_cols, status_cols = extract_event_data(unpacked_data_gen)

    # Clean up the master list to free massive amounts of RAM
    del all_merged_data
    del unpacked_data_gen
    gc.collect()

    print("\n[4/5] Constructing initial DataFrames...")
    hit_dtype_map = {
        'evt': np.uint32, 'bcid': np.uint16, 'l1a_counter': np.uint16,
        'ea': np.uint8, 'board': np.uint8,
        'row': np.uint8, 'col': np.uint8,
        'toa': np.uint16, 'tot': np.uint16, 'cal': np.uint16,
    }
    status_dtype_map_early = {
        'evt': np.uint32, 'bcid': np.uint16, 'l1a_counter': np.uint16,
        'sof': np.uint8, 'eof': np.uint8,
        'full': np.uint8, 'any_full': np.uint8, 'global_full': np.uint8,
        'chipid': np.uint16, 'status': np.uint8, 'hits': np.uint8, 'crc': np.uint8,
        'board': np.uint8,
    }
    hit_df = _frame_from_cols(hit_cols, hit_dtype_map) if hit_cols['evt'] else pd.DataFrame(hit_cols)
    gc.collect()
    status_df = _frame_from_cols(status_cols, status_dtype_map_early) if status_cols['evt'] else pd.DataFrame(status_cols)

    del hit_cols
    del status_cols
    gc.collect()

    print("\n[5/5] Downcasting and post-processing...")
    # --- Post-processing for Hit DataFrame ---
    if not hit_df.empty:
        if 'elink' in hit_df.columns:
            hit_df['board'] = hit_df['elink'] // 4
            hit_df.drop(columns=['elink'], inplace=True)

        dtype_map = {
            'evt': np.uint32, 'bcid': np.uint16, 'l1a_counter': np.uint16,
            'ea': np.uint8, 'board': np.uint8,
            'row': np.uint8, 'col': np.uint8,  # Changed to Unsigned ints (uint8)
            'toa': np.uint16, 'tot': np.uint16, 'cal': np.uint16,
        }
        hit_df = hit_df.astype(dtype_map, errors='ignore')
    else:
        print("No hit data found.")

    # --- Post-processing for Status DataFrame ---
    if not status_df.empty:
        if 'elink' in status_df.columns:
            status_df['board'] = status_df['elink'] // 4
            status_df.drop(columns=['elink'], inplace=True)

        status_dtype_map = {
            'evt': np.uint32, 'bcid': np.uint16, 'l1a_counter': np.uint16,
            'sof': np.uint8, 'eof': np.uint8,
            'full': np.uint8, 'any_full': np.uint8, 'global_full': np.uint8,
            'chipid': np.uint16, 'status': np.uint8, 'hits': np.uint8, 'crc': np.uint8,
            'board': np.uint8,
        }
        status_df = status_df.astype(status_dtype_map, errors='ignore')
    else:
        print("No status data found.")

    elapsed_time = time.monotonic() - start_time
    print("\n" + "="*35)
    print(f"Processing complete in {elapsed_time:.2f} seconds.")
    print("="*35 + "\n")

    return hit_df, status_df


## --------------- Decoding Class -----------------------
## --------------------------------------
## --------------- Byte-shift re-alignment of .bin event streams -----------------
## --------------------------------------
_EVENT_HEADER = re.compile(rb'(?=\xc3\xa3\xc3[\xa0-\xaf])')   # header word 0xc3a3c3aX, transmission byte order
_CHANGE_PENALTY = 2   # filler words each change of word grid between two events costs


def _filler_flags(stream, k):
    """Filler flags of the whole words of stream on word grid k (the words starting at byte offset k mod 4): firmware
    filler (top 16 bits 0x5555), idle filler (top 12 bits 0x556), clock filler (0x559)."""
    n = max((len(stream) - k) // 4, 0)
    flags = np.zeros(n, dtype=bool)
    for i in range(0, n, 1 << 22):
        m = min(1 << 22, n - i)
        top = np.ndarray((m,), dtype='>u2', buffer=stream, offset=k + 4 * i, strides=(4,)).astype(np.uint16)
        t = top >> 4
        flags[i:i + m] = (top == 0x5555) | (t == 0x556) | (t == 0x559)
    return flags


def _range_sums(flags, j0, j1):
    """The number of set flags in flags[j0[i]:j1[i]] for each i, 0 where j1[i] <= j0[i]. The ranges are increasing and
    disjoint, and lie inside flags."""
    out = np.zeros(len(j0), dtype=np.int64)
    ok = np.flatnonzero(j1 > j0)
    if len(ok):
        idx = np.empty(2 * len(ok), dtype=np.int64)
        idx[0::2], idx[1::2] = j0[ok], j1[ok]
        if idx[-1] == len(flags):
            idx = idx[:-1]
        out[ok] = np.add.reduceat(flags, idx, dtype=np.int64)[0::2]
    return out


def _stretch_parts(flags, a, b, k_left, k_right):
    """How to regroup stream[a:b], the bytes between two events, into words. Returns (parts, moved).

    k_left and k_right are the word grids (byte offsets mod 4) of the events on either side, None at the start or the
    end of the file; a file without events passes k_left=0. The stretch holds filler words on the true grid, which can
    change one or more times inside it. The maximal runs of filler words on the four grids (flags, from _filler_flags)
    are chosen in order to keep the most filler words, each change of grid costing _CHANGE_PENALTY words, including
    the changes from the event on the left and to the event on the right. Consecutive chosen runs on one grid keep
    everything between them. At a change the new grid starts at its first word after the last chosen run, and the 1-3
    bytes between are dropped. A run on a new grid may also start up to 3 bytes before the end of the last chosen run,
    where bytes were lost at the end of that run's last word: an idle filler cut after its first byte reads, with the
    first 3 bytes of the clock filler after it, as a firmware filler (top 16 bits 0x5555). The new grid then starts at
    the run, and those 1-3 bytes are read twice. The first chosen grid extends back to a, the last one forward to b.

    parts are the (start, stop) byte ranges to keep, in order. Between events on the same grid, and at the ends of the
    file, the stretch stays whole on the grid of its event (k_left, else k_right) unless the chosen runs keep more
    filler words; moved says whether they did, and is True between events on different grids.
    """
    runs = []                                      # (stop byte, start byte, grid, filler words)
    total = [0, 0, 0, 0]
    for k in range(4):
        j0, j1 = (a - k + 3) // 4, (b - k) // 4
        if j1 <= j0:
            continue
        edges = np.flatnonzero(np.diff(flags[k][j0:j1], prepend=False, append=False))
        s, e = edges[0::2], edges[1::2]
        total[k] = int((e - s).sum())
        first = k + 4 * j0
        runs += zip((first + 4 * e).tolist(), (first + 4 * s).tolist(), [k] * len(s), (e - s).tolist())
    runs.sort()
    pen = _CHANGE_PENALTY
    stops, upto = [], []                           # stops of the runs scored so far; the best (value, run) up to each
    last = [None] * 4                              # the best (value, run) ending on each grid so far
    prev = []
    for i, (e, s, k, w) in enumerate(runs):
        v, q = (0 if k_left in (None, k) else -pen), -1
        if last[k] is not None and last[k][0] > v:
            v, q = last[k]
        j = bisect.bisect_right(stops, s + 3) - 1          # runs on other grids may overlap this one by 1-3 bytes
        if j >= 0 and upto[j][0] - pen > v:
            v, q = upto[j][0] - pen, upto[j][1]
        prev.append(q)
        last[k] = (v + w, i)
        stops.append(e)
        upto.append(last[k] if not upto or v + w > upto[-1][0] else upto[-1])
    if k_right is None:
        v, q = upto[-1] if upto and upto[-1][0] > 0 else (0, -1)
    else:
        v, q = (0 if k_left in (None, k_right) else -pen), -1
        if last[k_right] is not None and last[k_right][0] > v:
            v, q = last[k_right]
        if upto and upto[-1][0] - pen > v:
            v, q = upto[-1][0] - pen, upto[-1][1]
    chain = []
    while q >= 0:
        chain.append(runs[q])
        q = prev[q]
    groups = [[k_left, a, a]] if k_left is not None else []       # [grid, start, stop]
    for e, s, k, w in reversed(chain):
        if groups and groups[-1][0] == k:
            groups[-1][2] = e
        else:
            c = groups[-1][2] if groups else a
            groups.append([k, min(c + (k - c) % 4, s), e])
    if k_right is not None:
        if groups and groups[-1][0] == k_right:
            groups[-1][2] = b
        else:
            c = groups[-1][2] if groups else a
            groups.append([k_right, c + (k_right - c) % 4, b])
    elif groups:
        groups[-1][2] = b - (b - groups[-1][0]) % 4
    parts = [(lo, hi) for _, lo, hi in groups if hi > lo]
    if k_left is not None and k_right is not None and k_left != k_right:
        return parts, True
    kd = k_left if k_left is not None else k_right
    if v > total[kd]:
        return parts, True
    lo, hi = a + (kd - a) % 4, (b if k_right is not None else b - (b - kd) % 4)
    return ([(lo, hi)] if hi > lo else []), False


def realign_event_stream(raw: bytes, firmware_key: int, trailer_pattern: int = 0b001011, carry: bytes = b''):
    """Undo byte shifts in a .bin file of 32-bit words (the format DecodeBinary reads).

    The file stores the DAQ's 32-bit words little-endian. In some files the words were cut from the DAQ byte stream
    1, 2 or 3 bytes off the true word boundary, so no stored word matches the event header and nothing decodes; the
    offset can change inside a file, also more than once between two events. Reversing the bytes of each stored word
    gives the stream in transmission order. Every event is cut out of it at its own header and regrouped into words.
    An event counts when its second word carries firmware_key in the top nibble and the word after its 40-bit payload
    is an event trailer, the checks decode_files applies. A header may start up to 3 bytes before the end of the
    previous event, where bytes were lost inside that event's trailer word; those bytes are then read twice.

    The stretches between events, before the first, after the last, and in a file without events hold idle, clock and
    firmware filler words, which show the offset there too. _stretch_parts regroups each one along the filler runs it
    finds on the four word grids. A stretch between events at the same offset, or at an end of the file, stays whole
    on the offset of its event (0 in a file without events) unless runs on other offsets keep more filler words, net
    of _CHANGE_PENALTY per change.

    The files of a run are cut from one byte stream at stored-word boundaries, so in a shifted run the word that
    crosses the cut has its first bytes at the end of one file and the rest at the start of the next; regrouping each
    file alone would drop it from both. carry is what the previous file of the run left after its last whole word (its
    stats['carry'], 0-3 bytes in transmission order); it is read before the first byte of raw, which puts that word
    back together and keeps the next file on the grid the previous one ended on.

    Returns (data, stats). data is raw itself when carry is empty, every event starts on a word boundary and no stretch
    moved, so such files decode exactly as before. stats: 'events_by_shift' (events found at byte offsets 0-3 of raw),
    'stretches_cut' (stretches cut at an offset change or moved off their default offset), 'rebuilt', 'bytes_dropped'
    (bytes of carry and raw left out of data, the new carry included), 'carry' (the bytes after the last whole word of
    data, for the next file of the run).
    """
    nwords = len(raw) // 4
    stream = np.frombuffer(raw, dtype='<u4', count=nwords).astype('>u4').tobytes()
    if carry:
        stream = carry + stream
    events = []
    end = 0
    for match in _EVENT_HEADER.finditer(stream):
        start = match.start()
        if start < end - 3 or start + 12 > len(stream):
            continue
        second = int.from_bytes(stream[start + 4:start + 8], 'big')
        if second >> 28 != firmware_key:
            continue
        n40 = (second >> 2) & 0x3ff
        stop = start + 4 * (3 + -(-40 * n40 // 32))
        if stop > len(stream) or int.from_bytes(stream[stop - 4:stop], 'big') >> 26 != trailer_pattern:
            continue
        events.append((start, stop))
        end = stop
    by_shift = [0, 0, 0, 0]
    for start, _ in events:
        by_shift[(start - len(carry)) % 4] += 1
    stats = {'events_by_shift': by_shift, 'stretches_cut': 0, 'rebuilt': False, 'bytes_dropped': 0, 'carry': b''}
    flags = [_filler_flags(stream, k) for k in range(4)]
    if not events:
        pieces, moved = _stretch_parts(flags, 0, len(stream), 0, None)
        if not moved and not carry:
            return raw, stats
        stats['stretches_cut'] = int(moved)
    else:
        ev = np.array(events, dtype=np.int64)
        lo, hi = ev[:-1, 1], ev[1:, 0]                            # the stretches between events
        k_lo, k_hi = lo % 4, hi % 4
        special = {}                                              # stretch before event i -> its parts
        for i in np.flatnonzero(k_lo != k_hi).tolist():
            special[i + 1] = _stretch_parts(flags, int(lo[i]), int(hi[i]), int(k_lo[i]), int(k_hi[i]))[0]
        for k in range(4):
            sel = np.flatnonzero((k_lo == k) & (k_hi == k))
            j0, j1 = (lo[sel] - k) // 4, (hi[sel] - k) // 4
            sel = sel[_range_sums(flags[k], j0, j1) < j1 - j0]     # holding a word that is not a filler
            other = sum(_range_sums(flags[g], (lo[sel] - g + 3) // 4, (hi[sel] - g) // 4) for g in range(4) if g != k)
            for i in sel[other > 2 * _CHANGE_PENALTY].tolist():     # leaving grid k and coming back costs two changes
                parts, moved = _stretch_parts(flags, int(lo[i]), int(hi[i]), k, k)
                if moved:
                    special[i + 1] = parts
        head, head_moved = _stretch_parts(flags, 0, events[0][0], None, events[0][0] % 4)
        tail, tail_moved = _stretch_parts(flags, events[-1][1], len(stream), events[-1][1] % 4, None)
        stats['stretches_cut'] = len(special) + int(head_moved) + int(tail_moved)
        if not carry and by_shift[0] == len(events) and stats['stretches_cut'] == 0:
            return raw, stats
        pieces = head
        for i, (start, stop) in enumerate(events):
            if i:
                pieces += special.get(i, [(events[i - 1][1], start)])
            pieces.append((start, stop))
        pieces += tail
    del flags
    merged = []
    for p, q in pieces:
        if q <= p:
            continue
        if merged and merged[-1][1] == p:
            merged[-1][1] = q
        else:
            merged.append([p, q])
    out = b''.join(stream[p:q] for p, q in merged)
    covered = reach = 0
    for p, q in merged:
        covered += max(q - max(p, reach), 0)
        reach = max(reach, q)
    stats['rebuilt'] = True
    stats['bytes_dropped'] = len(carry) + len(raw) - covered
    stats['carry'] = stream[merged[-1][1] if merged else 0:]   # 0-3 bytes: the last part ends at the last whole word
    return np.frombuffer(out, dtype='>u4').astype('<u4').tobytes(), stats


class DecodeBinary:
    def copy_dict_by_json(self, d):
        return json.loads(json.dumps(d))

    def __init__(self, firmware_key,
                 board_id: list[int],
                 file_list: list[Path],
                 save_nem: Path = None,
                 skip_fw_filler: bool = False,
                 skip_event_df: bool = False,
                 skip_crc_df: bool = False,
        ):
        self.firmware_key            = firmware_key
        self.header_pattern          = 0xc3a3c3a
        self.trailer_pattern         = 0b001011
        self.channel_header_pattern  = 0x3c5c0 >> 2
        self.firmware_filler_pattern = 0x5555
        self.firmware_filler_pattern_new = 0x556
        self.check_link_filler_pattern = 0x559
        self.previous_event          = -1
        self.event_counter           = 0
        self.board_ids               = board_id
        self.files_to_process        = file_list
        self.save_nem                = save_nem
        self.nem_file                = None
        self.skip_fw_filler          = skip_fw_filler
        self.skip_event_df           = skip_event_df
        self.skip_crc_df             = skip_crc_df

        self.file_count = 0
        self.line_count = 0
        self.max_file_lines = 1e6

        self.in_event                = False
        self.eth_words_in_event      = -1
        self.words_in_event          = -1
        self.current_word            = -1
        self.event_number            = -1
        self.enabled_channels        = -1
        self.running_word            = None
        self.position_40bit          = 0
        self.current_channel         = -1
        self.in_40bit                = False
        self.data                    = {}
        self.version                 = None
        self.event_type              = None
        self.reset_params()

        self.data_template = {
            'evt': [],
            'bcid': [],
            'l1a_counter': [],
            'ea': [],
            'board': [],
            'row': [],
            'col': [],
            'toa': [],
            'tot': [],
            'cal': [],
        }

        self.crc_data_template = {
            'evt': [],
            'bcid': [],
            'l1a_counter': [],
            'board': [],
            'CRC': [],
            'CRC_calc': [],
            'CRC_mismatch': [],
        }

        self.event_data_template = {
            'evt': [],
            'bcid': [],
            'l1a_counter': [],
            'fpga_evt_number': [],
            'hamming_count': [],
            'overflow_count': [],
            'CRC': [],
            'CRC_calc': [],
            'CRC_mismatch': [],
        }

        self.data_to_load = self.copy_dict_by_json(self.data_template)
        self.crc_data_to_load = self.copy_dict_by_json(self.crc_data_template)
        self.event_data_to_load = self.copy_dict_by_json(self.event_data_template)

        if not self.skip_crc_df:
            config = Configuration(
                width=8,
                polynomial=0x2F, # Normal representation
                #polynomial=0x97, # Reversed reciprocal representation (the library uses normal representation, so do not use this)
                init_value=0x00,
                final_xor_value=0x00,
                reverse_input=False,
                reverse_output=False,
            )

        if not self.skip_crc_df:
            self.CRCcalculator = Calculator(config, optimized=True)

        self.event_in_filler_counter = 0  # To count events between fillers
        self.filler_idx = 0
        self.filler_prev_event = -1

        self.event_in_filler_40_counter = 0  # To count events between fillers
        self.filler_40_idx = 0
        self.filler_40_prev_event = -1

        self.filler_data_template = {
            'idx': [],
            'type': [],
            'events': [],
            'prev_event': [],
            'last_event': [],
            'filler_data': [],
        }

        self.filler_data = self.copy_dict_by_json(self.filler_data_template)

    def set_dtype(self):
        tmp = self.data_to_load

        self.data_to_load = {
            'evt': np.array(tmp['evt'], dtype=np.uint64),
            'bcid': np.array(tmp['bcid'], dtype=np.uint16),
            'l1a_counter': np.array(tmp['l1a_counter'], dtype=np.uint8),
            'ea': np.array(tmp['ea'], dtype=np.uint8),
            'board': np.array(tmp['board'], dtype=np.uint8),
            'row': np.array(tmp['row'], dtype=np.uint8),
            'col': np.array(tmp['col'], dtype=np.uint8),
            'toa': np.array(tmp['toa'], dtype=np.uint16),
            'tot': np.array(tmp['tot'], dtype=np.uint16),
            'cal': np.array(tmp['cal'], dtype=np.uint16),
        }

    def set_crc_dtype(self):
        tmp = self.crc_data_to_load

        self.crc_data_to_load = {
            'evt': np.array(tmp['evt'], dtype=np.uint64),
            'bcid': np.array(tmp['bcid'], dtype=np.uint16),
            'l1a_counter': np.array(tmp['l1a_counter'], dtype=np.uint8),
            'board': np.array(tmp['board'], dtype=np.uint8),
            'CRC': np.array(tmp['CRC'], dtype=np.uint8),
            'CRC_calc': np.array(tmp['CRC_calc'], dtype=np.uint8),
            'CRC_mismatch': np.array(tmp['CRC_mismatch'], dtype=np.bool_),
        }

    def set_event_dtype(self):
        tmp = self.event_data_to_load

        self.event_data_to_load = {
            'evt': np.array(tmp['evt'], dtype=np.uint64),
            'bcid': np.array(tmp['bcid'], dtype=np.uint16),
            'l1a_counter': np.array(tmp['l1a_counter'], dtype=np.uint8),
            'fpga_evt_number': np.array(tmp['fpga_evt_number'], dtype=np.uint64),
            'hamming_count': np.array(tmp['hamming_count'], dtype=np.uint8),
            'overflow_count': np.array(tmp['overflow_count'], dtype=np.uint8),
            'CRC': np.array(tmp['CRC'], dtype=np.uint8),
            'CRC_calc': np.array(tmp['CRC_calc'], dtype=np.uint8),
            'CRC_mismatch': np.array(tmp['CRC_mismatch'], dtype=np.bool_),
        }

    def set_filler_dtype(self):
        tmp = self.filler_data

        self.filler_data = {
            'idx': np.array(tmp['idx'], dtype=np.uint64),
            'type': np.array(tmp['type'], dtype=np.string_),
            'events': np.array(tmp['events'], dtype=np.uint32),
            'prev_event': np.array(tmp['prev_event'], dtype=np.int32),
            'last_event': np.array(tmp['last_event'], dtype=np.int32),
            'filler_data': np.array(tmp['filler_data'], dtype=np.string_),
        }

    def reset_params(self):
        self.in_event                = False
        self.eth_words_in_event      = -1
        self.words_in_event          = -1
        self.current_word            = -1
        self.event_number            = -1
        self.enabled_channels        = -1
        self.running_word            = None
        self.position_40bit          = 0
        self.current_channel         = -1
        self.in_40bit                = False
        self.data                    = {}
        self.crc_data                = {}
        self.event_data              = {}
        self.version                 = None
        self.event_type              = None
        self.CRCdata_40bit           = []
        self.CRCdata                 = []  # Datao mentions the initial value for the event CRC is the CRC output value of the previous event... so it is hard to implement a CRC check for events if this is true

    def open_next_file(self):
        if self.save_nem is not None:
            if self.nem_file is not None:
                self.nem_file.close()

            base_dir = self.save_nem.parent
            file_name = self.save_nem.stem
            suffix = self.save_nem.suffix

            file_name = f'{file_name}_{self.file_count}{suffix}'

            self.nem_file = open(base_dir / file_name, "w")
            self.file_count += 1
            self.line_count = 0
        else:
            self.nem_file = None
            self.line_count = 0
            self.file_count = 0

    def close_file(self):
        if self.save_nem is not None:
            if self.nem_file is not None:
                self.nem_file.close()
        self.nem_file = None
        self.line_count = 0
        self.file_count = 0

    def write_to_nem(self, write_str: str):
        if self.nem_file is not None:
            self.nem_file.write(write_str)
            self.line_count += 1

            if self.line_count >= self.max_file_lines:
                self.open_next_file()

    def div_ceil(self, x,y):
        return -(x//(-y))

    def decode_40bit(self, word):
        # Header
        if word >> 22 == self.channel_header_pattern and not self.in_40bit:
            self.current_channel += 1
            while not ((self.enabled_channels >> self.current_channel) & 0b1):
                self.current_channel += 1
                if self.current_channel > 3:
                    print('Found more headers than number of channels')
                    if self.nem_file is not None:
                        self.write_to_nem(f"THIS IS A BROKEN EVENT SINCE MORE HEADERS THAN MASK FOUND\n")
                    self.reset_params()
                    return
            self.bcid = (word & 0xfff)
            self.l1acounter = ((word >> 14) & 0xff)
            self.data[self.current_channel] = self.copy_dict_by_json(self.data_template)
            self.crc_data[self.current_channel] = self.copy_dict_by_json(self.crc_data_template)
            self.in_40bit = True
            Type = (word >> 12) & 0x3

            if not self.skip_crc_df:
                self.CRCdata_40bit = [
                    (word >> 32) & 0xff,
                    (word >> 24) & 0xff,
                    (word >> 16) & 0xff,
                    (word >> 8) & 0xff,
                    (word ) & 0xff,
                    ]

            if self.nem_file is not None:
                self.write_to_nem(f"H {self.current_channel} {self.l1acounter} 0b{Type:02b} {self.bcid}\n")
        # Data
        elif (word >> 39) == 1 and self.in_40bit:
            EA = (word >> 37) & 0b11
            ROW = (word >> 29) & 0b1111
            COL = (word >> 33) & 0b1111
            TOA = (word >> 19) & 0x3ff
            TOT = (word >> 10) & 0x1ff
            CAL = (word) & 0x3ff
            #self.data[self.current_channel]['evt_number'].append(self.event_number)
            self.data[self.current_channel]['bcid'].append(self.bcid)
            self.data[self.current_channel]['l1a_counter'].append(self.l1acounter)
            self.data[self.current_channel]['evt'].append(self.event_counter)
            self.data[self.current_channel]['ea'].append(EA)
            self.data[self.current_channel]['board'].append(self.current_channel)
            self.data[self.current_channel]['row'].append(ROW)
            self.data[self.current_channel]['col'].append(COL)
            self.data[self.current_channel]['toa'].append(TOA)
            self.data[self.current_channel]['tot'].append(TOT)
            self.data[self.current_channel]['cal'].append(CAL)

            if not self.skip_crc_df:
                self.CRCdata_40bit += [
                    (word >> 32) & 0xff,
                    (word >> 24) & 0xff,
                    (word >> 16) & 0xff,
                    (word >> 8) & 0xff,
                    (word ) & 0xff,
                    ]

            if self.nem_file is not None:
                self.write_to_nem(f"D {self.current_channel} 0b{EA:02b} {ROW} {COL} {TOA} {TOT} {CAL}\n")

        # Trailer
        elif (word >> 22) & 0x3ffff == self.board_ids[self.current_channel] and self.in_40bit:
            hits   = (word >> 8) & 0xff
            status = (word >> 16) & 0x3f
            CRC    = (word) & 0xff
            self.in_40bit = False

            if len(self.data[self.current_channel]['evt']) != hits:
                print('Number of hits does not match!')
                self.reset_params()
                return

            if not self.skip_crc_df:
                self.CRCdata_40bit += [
                    (word >> 32) & 0xff,
                    (word >> 24) & 0xff,
                    (word >> 16) & 0xff,
                    (word >> 8) & 0xff,
                    #(word ) & 0xff,
                    ]
                data = bytes(self.CRCdata_40bit)
                check = self.CRCcalculator.checksum(data)

            if not self.skip_crc_df:
                self.crc_data[self.current_channel]['bcid'].append(self.bcid)
                self.crc_data[self.current_channel]['l1a_counter'].append(self.l1acounter)
                self.crc_data[self.current_channel]['evt'].append(self.event_counter)
                self.crc_data[self.current_channel]['board'].append(self.current_channel)
                self.crc_data[self.current_channel]['CRC'].append(CRC)
                self.crc_data[self.current_channel]['CRC_calc'].append(check)
                self.crc_data[self.current_channel]['CRC_mismatch'].append(bool(CRC != check))

            if self.nem_file is not None:
                mismatch = ""
                if CRC != check:
                    mismatch = " CRC Mismatch"
                self.write_to_nem(f"T {self.current_channel} {status} {hits} 0b{CRC:08b}{mismatch}\n")


        # Something else
        else:
            binary = format(word, '040b')
            print(f'Warning! Found 40 bits word which is not matched with the pattern {binary}')
            self.reset_params()
            return

    def decode_files(self):
        if self.save_nem is not None:
            self.open_next_file()

        self.data_to_load = self.copy_dict_by_json(self.data_template)
        self.set_dtype()
        df = pd.DataFrame(self.data_to_load)
        self.data_to_load = self.copy_dict_by_json(self.data_template)

        self.crc_data = self.copy_dict_by_json(self.crc_data_template)
        self.set_crc_dtype()
        crc_df = pd.DataFrame(self.crc_data_to_load)
        self.crc_data_to_load = self.copy_dict_by_json(self.crc_data_template)

        self.event_data_to_load = self.copy_dict_by_json(self.event_data_template)
        self.set_event_dtype()
        event_df = pd.DataFrame(self.event_data_to_load)
        self.event_data_to_load = self.copy_dict_by_json(self.event_data_template)

        self.filler_data = self.copy_dict_by_json(self.filler_data_template)
        self.set_filler_dtype()
        filler_df = pd.DataFrame(self.filler_data)
        self.filler_data = self.copy_dict_by_json(self.filler_data_template)

        decoding = False
        self.realign_stats = []
        carry = b''   # the files are consecutive pieces of one run, as the decoding state carried between them assumes
        for ifile in self.files_to_process:
            with open(file=ifile, mode='rb') as raw_file:
                raw = raw_file.read()
            aligned, stats = realign_event_stream(raw, self.firmware_key, self.trailer_pattern, carry)
            carry = stats['carry']
            del raw
            self.realign_stats.append((str(ifile), stats))
            if stats['rebuilt']:
                print(f"Realigned {ifile}: events at byte offsets 0-3: {stats['events_by_shift']}, "
                      f"{stats['stretches_cut']} filler stretches cut or moved, {stats['bytes_dropped']} bytes dropped",
                      flush=True)
            with io.BytesIO(aligned) as infile:
                while True:
                    in_data = infile.read(4)
                    # print(in_data)
                    if in_data == b'':
                        break
                    word = int.from_bytes(in_data, byteorder='little')
                    if not decoding and word == 0:
                        continue
                    if not decoding:
                        decoding = True

                    ## Event header
                    if (word >> 4) == self.header_pattern:
                        self.reset_params()
                        self.enabled_channels = word & 0b1111
                        self.in_event = True
                        # print('Event header')
                        if not self.skip_crc_df:
                            self.CRCdata = [
                                (word >> 24) & 0xff,
                                (word >> 16) & 0xff,
                                (word >> 8) & 0xff,
                                (word ) & 0xff,
                            ]
                        continue

                    # Event Header Line Two Found
                    elif(self.in_event and (self.words_in_event == -1) and (word >> 28 == self.firmware_key)):
                        self.current_word       = 0
                        self.event_type         = (word) & 0x3
                        self.event_number       = (word >> 12) & 0xffff
                        self.words_in_event     = (word >> 2) & 0x3ff
                        self.version            = (word >> 28) & 0xf
                        self.eth_words_in_event = self.div_ceil(40*self.words_in_event, 32)
                        # print(f"Num Words {self.words_in_event} & Eth Words {self.eth_words_in_event}")
                        # Set valid_data to true once we see fresh data
                        if(self.event_number==1 or self.event_number==0):
                            self.valid_data = True
                        self.event_data = self.copy_dict_by_json(self.event_data_template)
                        if not self.skip_crc_df:
                            self.CRCdata += [
                                (word >> 24) & 0xff,
                                (word >> 16) & 0xff,
                                (word >> 8) & 0xff,
                                (word ) & 0xff,
                            ]
                        # print('Event Header Line Two Found')
                        # print(self.event_number)
                        if self.nem_file is not None:
                            self.write_to_nem(f"EH 0b{self.version:04b} {self.event_number} {self.words_in_event} {self.event_type:02b}\n")
                        continue

                    # Event Header Line Two NOT Found after the Header
                    elif(self.in_event and (self.words_in_event == -1) and (word >> 28 != self.firmware_key)):
                        # print('Event Header Line Two NOT Found after the Header')
                        self.reset_params()
                        continue

                    # Event Trailer NOT Found after the required number of ethernet words was read
                    elif(self.in_event and (self.eth_words_in_event==self.current_word) and (word >> 26 != self.trailer_pattern)):
                        # print('Event Trailer NOT Found after the required number of ethernet words was read')
                        self.reset_params()
                        continue

                    # Event Trailer Found - DO NOT CONTINUE
                    elif(self.in_event and (self.eth_words_in_event==self.current_word) and (word >> 26 == self.trailer_pattern)):
                        for key in self.data_to_load:
                            for board in self.data:
                                self.data_to_load[key] += self.data[board][key]
                        for key in self.crc_data_to_load:
                            for board in self.crc_data:
                                self.crc_data_to_load[key] += self.crc_data[board][key]
                        # print(self.event_number)
                        # print(self.data)

                        if not self.skip_crc_df:
                            self.CRCdata += [
                                (word >> 24) & 0xff,
                                (word >> 16) & 0xff,
                                (word >> 8) & 0xff,
                            ]

                            data = bytes(self.CRCdata)
                            check = self.CRCcalculator.checksum(data)

                        crc            = (word) & 0xff
                        overflow_count = (word >> 11) & 0x7
                        hamming_count  = (word >> 8) & 0x7

                        if not self.skip_event_df:
                            self.event_data['evt'].append(self.event_counter)
                            self.event_data['bcid'].append(self.bcid)
                            self.event_data['l1a_counter'].append(self.l1acounter)
                            self.event_data['fpga_evt_number'].append(self.event_number)
                            self.event_data['hamming_count'].append(hamming_count)
                            self.event_data['overflow_count'].append(overflow_count)
                            self.event_data['CRC'].append(crc)
                            self.event_data['CRC_calc'].append(check)
                            self.event_data['CRC_mismatch'].append(bool(crc != check))

                        for key in self.event_data_to_load:
                            self.event_data_to_load[key] += self.event_data[key]
                        self.event_counter += 1
                        self.event_in_filler_counter += 1
                        self.event_in_filler_40_counter += 1

                        if len(self.data_to_load['evt']) >= 10000:
                            self.set_dtype()
                            df = pd.concat([df, pd.DataFrame(self.data_to_load)], ignore_index=True)
                            self.data_to_load = self.copy_dict_by_json(self.data_template)

                            if not self.skip_crc_df:
                                self.set_crc_dtype()
                                crc_df = pd.concat([crc_df, pd.DataFrame(self.crc_data_to_load)], ignore_index=True)
                                self.crc_data_to_load = self.copy_dict_by_json(self.crc_data_template)

                            if not self.skip_event_df:
                                self.set_event_dtype()
                                event_df = pd.concat([event_df, pd.DataFrame(self.event_data_to_load)], ignore_index=True)
                                self.event_data_to_load = self.copy_dict_by_json(self.event_data_template)

                        if self.nem_file is not None:
                            mismatch = ""
                            if crc != check:
                                mismatch = " CRC Mismatch"
                            self.write_to_nem(f"ET {self.event_number} {overflow_count} {hamming_count} 0b{crc:08b}{mismatch}\n")

                    # Event Data Word
                    elif(self.in_event):
                        # print(self.current_word)
                        # print(format(word, '032b'))

                        if not self.skip_crc_df:
                            self.CRCdata += [
                                (word >> 24) & 0xff,
                                (word >> 16) & 0xff,
                                (word >> 8) & 0xff,
                                (word ) & 0xff,
                            ]

                        if self.position_40bit == 4:
                            self.word_40 = self.word_40 | word
                            self.decode_40bit(self.word_40)
                            self.position_40bit = 0
                            self.current_word += 1
                            continue
                        if self.position_40bit >= 1:
                            self.word_40 = self.word_40 | (word >> (8*(4-self.position_40bit)))
                            self.decode_40bit(self.word_40)
                        self.word_40 = (word << ((self.position_40bit + 1)*8)) & 0xffffffffff
                        self.position_40bit += 1
                        self.current_word += 1
                        continue

                    # If Firmware filler
                    elif (word >> 16) == self.firmware_filler_pattern:
                        if self.nem_file is not None and not self.skip_fw_filler:
                            self.write_to_nem(f"Filler: 0b{word & 0xffff:016b}\n")

                    # New firmware filler
                    elif (word >> 20) == self.firmware_filler_pattern_new:
                        if not self.skip_fw_filler:
                            self.filler_data['idx'].append(self.filler_idx)
                            self.filler_data['type'].append("FW")
                            self.filler_data['events'].append(self.event_in_filler_counter)
                            self.filler_data['prev_event'].append(self.filler_prev_event)
                            self.filler_data['last_event'].append(self.event_counter)
                            self.filler_data['filler_data'].append(f"0b{word & 0xfffff:020b}")
                            self.filler_idx += 1
                            self.event_in_filler_counter = 0
                            self.filler_prev_event = self.event_counter
                        if self.nem_file is not None and not self.skip_fw_filler:
                            self.write_to_nem(f"FW Filler: 0b{word & 0xfffff:020b}\n")

                    # Check link filler
                    elif (word >> 20) == self.check_link_filler_pattern:
                        self.filler_data['idx'].append(self.filler_40_idx)
                        self.filler_data['type'].append("40")
                        self.filler_data['events'].append(self.event_in_filler_40_counter)
                        self.filler_data['prev_event'].append(self.filler_40_prev_event)
                        self.filler_data['last_event'].append(self.event_counter)
                        self.filler_data['filler_data'].append(f"0b{word & 0xfffff:020b}")
                        self.filler_40_idx += 1
                        self.event_in_filler_40_counter = 0
                        self.filler_40_prev_event = self.event_counter
                        if self.nem_file is not None:
                            self.write_to_nem(f"40Hz Filler: 0b{word & 0xfffff:020b}\n")

                    if len(self.filler_data['idx']) > 10000:
                        self.set_filler_dtype()
                        filler_df = pd.concat([filler_df, pd.DataFrame(self.filler_data)], ignore_index=True)
                        self.filler_data= self.copy_dict_by_json(self.filler_data_template)

                    # Reset anyway!
                    self.reset_params()

                if len(self.data_to_load['evt']) > 0:
                    self.set_dtype()
                    df = pd.concat([df, pd.DataFrame(self.data_to_load)], ignore_index=True)
                    self.data_to_load = self.copy_dict_by_json(self.data_template)

                if len(self.crc_data_to_load['evt']) > 0:
                    if not self.skip_crc_df:
                        self.set_crc_dtype()
                        crc_df = pd.concat([crc_df, pd.DataFrame(self.crc_data_to_load)], ignore_index=True)
                        self.crc_data_to_load = self.copy_dict_by_json(self.crc_data_template)

                if len(self.event_data_to_load['evt']) > 0:
                    if not self.skip_event_df:
                        self.set_event_dtype()
                        event_df = pd.concat([event_df, pd.DataFrame(self.event_data_to_load)], ignore_index=True)
                        self.event_data_to_load = self.copy_dict_by_json(self.event_data_template)

                if len(self.filler_data['idx']) > 0:
                    self.set_filler_dtype()
                    filler_df = pd.concat([filler_df, pd.DataFrame(self.filler_data)], ignore_index=True)
                    self.filler_data= self.copy_dict_by_json(self.filler_data_template)

        self.close_file()
        return df, event_df, crc_df, filler_df

## --------------------------------------
if __name__ == "__main__":


    parser = argparse.ArgumentParser(
                prog='convert',
                description='converting binary to feather',
            )

    parser.add_argument(
        '-d',
        '--input_dir',
        metavar = 'NAME',
        type = str,
        help = 'input directory containing .bin',
        required = True,
        dest = 'input_dir',
    )

    parser.add_argument(
        '-o',
        '--output_name',
        metavar = 'NAME',
        help = 'Name for output file',
        default = None,
        dest = 'output_name',
    )

    args = parser.parse_args()

    input_path = Path(args.input_dir)
    files_to_process = []
    processing_mode = None

    constellation_files = natsorted(input_path.glob('file*.bin'))
    if constellation_files:
        processing_mode = 'constellation'
        files_to_process = constellation_files
    else:
        ce_files = natsorted(input_path.glob('file*.dat'))
        if ce_files:
            processing_mode = 'ce'
            files_to_process = ce_files

    if not processing_mode:
        print(f"Error: No 'file*.bin' or 'file*.dat' files found in {input_path}.")
        exit() # Use 'return' if in a function, 'exit()' if in a main script

    print(f"--> Found {len(files_to_process)} files. Processing in '{processing_mode}' mode.")

    # 3. Processing logic is now separated based on the detected mode.
    #    Initialize dataframes to None.
    df = None
    filler_df = None

    # Determine output name once. This is more concise.
    output_base_name = args.output_name or input_path.name
    output_path = f'{output_base_name}.feather'
    status_output_path = f'status_{output_base_name}.feather'
    filler_output_path = f'filler_{output_base_name}.feather'

    if processing_mode == 'constellation':
        decoder = DecodeBinary(
            firmware_key=0b0001,
            board_id=[0x17f0f, 0x17f0f, 0x17f0f, 0x17f0f],
            file_list=files_to_process,
            save_nem=None,
            skip_fw_filler=True,
            skip_event_df=True,
            skip_crc_df=True,
        )
        # Use a try-except block for robustness in case decoding fails
        try:
            df, _, _, filler_df = decoder.decode_files()

            # Save the main DataFrame
            if df is not None and not df.empty:
                df.to_feather(output_path)
                print(f"Successfully saved main data to: {output_path}")
            else:
                print('No main data was recorded!')

            # Save the filler DataFrame only if it was created (in constellation mode)
            if filler_df is not None and not filler_df.empty:
                filler_df.to_feather(filler_output_path)
                print(f"Successfully saved filler data to: {filler_output_path}")

        except Exception as e:
            print(f"An error occurred during 'constellation' decoding: {e}")

    elif processing_mode == 'ce':
        try:
            hit_df, status_df = process_tamalero_outputs(files_to_process)
        except Exception as e:
            print(f"An error occurred during 'ce' processing: {e}")

        dir1 = Path('./hits')
        dir2 = Path('./status')

        dir1.mkdir(exist_ok=True)
        dir2.mkdir(exist_ok=True)

        if not hit_df.empty:
            hit_df.to_feather(dir1 / output_path)

        if not status_df.empty:
            status_df.to_feather(dir2 / status_output_path)

    # 4. Centralized and non-repetitive saving logic.
    print("\n--- Saving Results ---")