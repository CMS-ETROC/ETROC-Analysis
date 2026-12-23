import argparse
import sys
import yaml
import warnings
import numpy as np
import pandas as pd
from pathlib import Path
from tqdm import tqdm
from natsort import natsorted
from itertools import combinations

import io_utils

# --- Configuration ---
warnings.filterwarnings("ignore")

# --- Helper Functions ---

def calculate_toa_correlation(
    df: pd.DataFrame,
    col1: str,
    col2: str
) -> tuple[np.ndarray, pd.Series]:
    """Calculates linear fit and perpendicular distance for correlation cut."""
    x = df[col1]
    y = df[col2]

    # Fit a line to the TOA correlation between two boards
    slope, intercept = np.polyfit(x, y, 1)
    # Calculate distance of each point from the fit line
    dist = (x * slope - y + intercept) / np.sqrt(slope**2 + 1)

    return (slope, intercept), dist

def apply_correlation_cut(
    df: pd.DataFrame,
    factor: float,
    active_roles: list[str],
) -> pd.DataFrame:
    """Removes events that fall outside the TOA correlation distance factor."""
    if df.empty or len(active_roles) < 2:
        return df

    pairs = list(combinations(active_roles, 2))
    mask = pd.Series(True, index=df.index)

    for r1, r2 in pairs:
        c1, c2 = f'toa_{r1}', f'toa_{r2}'
        if c1 not in df.columns or c2 not in df.columns:
            continue

        _, dist = calculate_toa_correlation(df, c1, c2)

        # Median of the absolute deviations from the median
        median_val = np.nanmedian(dist)
        mad = np.nanmedian(np.abs(dist - median_val))

        # Convert MAD to a sigma-equivalent
        limit = factor * mad * 1.4826

        # Center the mask on the median, not zero, for robustness
        mask &= (np.abs(dist - median_val) < limit)

    # Preserve the caller's original row labels (no reset) so downstream code can
    # reliably map filtered rows back to the pre-cut dataframe by index.
    return df.loc[mask]

# Name of the provenance column that records, for every saved row, the row LABEL
# it had in this step's input (the step-9 track table). See process_single_file().
SRC_ROW_COL = 'src_row'


def join_step9_rows(step10_df: pd.DataFrame, step9_df: pd.DataFrame) -> pd.DataFrame:
    """Return the step-9 rows corresponding to `step10_df`, aligned to its rows.

    THE EXACT CODE, and the only supported way to do this join. Do NOT use
    `step9_df.loc[step10_df.index]`: the saved step-10 table carries a plain
    RangeIndex (process_single_file() resets it so the parquet is tidy), so that
    expression silently returns the WRONG rows - measured at 39-45 % agreement on
    four real track files, and it cannot be caught by a "were all keys found"
    check because a wrong step-9 row is still a valid row. That mistake is what
    invalidated the ambiguous-key rate quoted by the isolation-category test
    (notes/fourboard-lsq-test.md, section 1).

    Rows written before SRC_ROW_COL existed cannot be joined at all - there is no
    record of which rows survived the cuts - so this raises rather than guessing.
    """
    if SRC_ROW_COL not in step10_df.columns:
        raise KeyError(
            "step-10 table has no '%s' column: it was written by a pipeline version that did not "
            "record the input row label, so its rows cannot be mapped back to step 9. Re-run step 10 "
            "for this track, or use the raw-code inversion instead (see utils/fourboard_pairing.py)."
            % SRC_ROW_COL)
    missing = ~step10_df[SRC_ROW_COL].isin(step9_df.index)
    if missing.any():
        raise KeyError("%d of %d step-10 rows reference step-9 labels that are not in the given frame"
                       % (int(missing.sum()), len(step10_df)))
    return step9_df.loc[step10_df[SRC_ROW_COL].to_numpy()]


def convert_to_time(df: pd.DataFrame, all_roles: dict[str, int]) -> pd.DataFrame:
    """Calculates physical time units, ensuring bin_size is calculated per-file.

    Besides the converted toa_<role>/tot_<role> (ps), the output carries two
    provenance columns straight through from the input: the step-8/9 'file'
    index and the raw per-event cal_<role> codes. 'file' is the only
    time-ordering handle a track file has (rows are otherwise unordered
    events from the whole run), so keeping it is what makes a
    resolution-vs-time-in-run study possible after this step; cal_<role> is
    the one input to the conversion that cannot be recovered from the ps
    values (bin_size below is a per-file MEAN, so the per-event CAL is lost
    otherwise), and lets the conversion be audited or redone per event.
    Steps 11-13 only use toa_*/tot_*/HasNeighbor_*/trackNeighbor (or just
    row counts) and ignore extra columns, so this is purely additive.
    """
    if df.empty:
        # Every row was cut upstream: apply_raw_tdc_cuts() then returns a frame with no
        # columns, so there is no 'file' to group by. Empty in, empty out.
        return pd.DataFrame()

    processed_chunks = []

    # Group by 'file' to handle calibration drifts between data runs
    for _, group in df.groupby('file'):
        out_chunk = pd.DataFrame(index=group.index)

        for role in all_roles.keys():
            # Mean CAL is used to derive the bin_size for this specific file
            mean_cal = group[f'cal_{role}'].mean()
            bin_size = 3.125 / mean_cal if mean_cal != 0 else 0.2

            # Conversion formulas to nanoseconds and picoseconds
            raw_tot = group[f'tot_{role}']
            out_chunk[f'tot_{role}'] = ((2 * raw_tot - np.floor(raw_tot / 32.)) * bin_size) * 1e3

            raw_toa = group[f'toa_{role}']
            out_chunk[f'toa_{role}'] = (12.5 - raw_toa * bin_size) * 1e3

        # Provenance pass-through (see docstring): same rows, same index, so the
        # HasNeighbor merge-by-index in process_single_file() is unaffected.
        out_chunk['file'] = group['file']
        for role in all_roles.keys():
            out_chunk[f'cal_{role}'] = group[f'cal_{role}']

        processed_chunks.append(out_chunk)

    return pd.concat(processed_chunks).sort_index() if processed_chunks else pd.DataFrame()

def get_tot_range(data, mad_factor=5.0, sigma_factor=3.0, max_iterations=10):
    """
    Determines a robust cut range with an explicit convergence check.
    """
    clean_data = data.dropna().values
    if len(clean_data) == 0:
        return None, None

    # Step 1: Initial MAD-based Pass
    median = np.median(clean_data)
    mad = np.median(np.abs(clean_data - median)) * 1.4826

    initial_mask = (clean_data > (median - mad_factor * mad)) & \
                   (clean_data < (median + mad_factor * mad))
    final_data = clean_data[initial_mask]

    # Step 2: Iterative Sigma Clipping with Convergence
    prev_count = len(final_data)

    for i in range(max_iterations):
        if len(final_data) < 2:
            break

        mean = np.mean(final_data)
        std = np.std(final_data)

        lower = mean - sigma_factor * std
        upper = mean + sigma_factor * std

        # Apply the new cut
        mask = (final_data >= lower) & (final_data <= upper)
        final_data = final_data[mask]

        # --- CONVERGENCE CHECK ---
        current_count = len(final_data)

        # Option A: Check if the number of points stopped changing
        if current_count == prev_count:
            break

        prev_count = current_count

    if len(final_data) == 0:
        return data.min(), data.max()

    return np.min(final_data), np.max(final_data)

def apply_raw_tdc_cuts(
    df: pd.DataFrame,
    all_roles: dict[str, int],
    args: argparse.Namespace
) -> pd.DataFrame:
    """Filters raw TDC values using file-specific thresholds and config roles."""
    trig_role = 'ref' if 'ref' in all_roles else 'trig'
    chunks = []

    # Iterate per file to ensure quantile cuts are relative to local distributions.
    # groupby computes the file->rows partition once, instead of rescanning the
    # whole 'file' column on every iteration the way df.loc[df['file'] == fid] did.
    for fid, sub in df.groupby('file', sort=False):
        mask = pd.Series(True, index=sub.index)

        for role in all_roles.keys():
            tot_col = sub[f'tot_{role}']
            low, high = get_tot_range(tot_col)

            # Apply TOA window primarily for the trigger-assigned board
            toa_low = args.TOALower if role == trig_role else 0
            toa_high = args.TOAUpper if role == trig_role else 1100

            board_mask = (
                sub[f'cal_{role}'].between(0, 1100) &
                sub[f'toa_{role}'].between(toa_low, toa_high) &
                sub[f'tot_{role}'].between(low, high)
            )
            mask &= board_mask

        sub_cut = sub.loc[mask]
        if not sub_cut.empty:
            chunks.append(sub_cut)

    # ignore_index=False: keep original row labels so downstream code can map
    # filtered rows back to the pre-cut dataframe by index.
    return pd.concat(chunks) if chunks else pd.DataFrame()

def apply_time_domain_cuts(
    df: pd.DataFrame,
    active_roles: list[str],
    args: argparse.Namespace
) -> pd.DataFrame:
    """Applies cuts in the physical time domain (picoseconds)."""
    # Use 'toa_ref' if present, otherwise fallback to 'toa_trig'
    ref_col = 'toa_ref' if 'toa_ref' in df else 'toa_trig'
    low_ps = args.TOALowerTime * 1e3
    high_ps = args.TOAUpperTime * 1e3

    df = df.loc[df[ref_col].between(low_ps, high_ps)]
    if df.empty:
        return df

    mask = pd.Series(True, index=df.index)

    for role in active_roles:
        col = f'tot_{role}'
        if col not in df.columns:
            continue

        tot_col = df[col]
        low, high = get_tot_range(tot_col)
        mask &= df[col].between(low, high)

    # No reset here either: keep original row labels intact through the whole cut chain.
    df = df.loc[mask]

    return apply_correlation_cut(df, args.distance_factor, active_roles)

def process_single_file(
    filepath: Path,
    args: argparse.Namespace,
    all_roles: dict[str, int],
) -> str:
    """Worker function for Parquet-only processing."""
    try:
        # Load flat Parquet table
        df = pd.read_parquet(filepath)
        if df.empty:
            return f"Empty: {filepath.name}"

        # --- NEW LOGIC: Dynamic Column Checking ---
        # Only keep roles if their actual data columns exist in THIS file
        # We check for 'tot_{role}' as a proxy for the board's data being present
        # (e.g. a reduced 3-board track file is missing one role entirely).
        valid_all_roles = {
            role: bid for role, bid in all_roles.items()
            if f'tot_{role}' in df.columns
        }
        active_roles = list(valid_all_roles.keys())

        # 1. Routing logic for conversion and cuts
        if args.convert_first:
            time_df = convert_to_time(df, valid_all_roles)
            final_df = apply_time_domain_cuts(time_df, active_roles, args)
        else:
            cut_df = apply_raw_tdc_cuts(df, valid_all_roles, args)
            correlated_df = apply_correlation_cut(cut_df, args.distance_factor, active_roles)
            final_df = convert_to_time(correlated_df, valid_all_roles)

        # Neither cut path resets the index anywhere upstream, so final_df.index is
        # always a genuine subset of the original df's row labels - this reliably
        # fetches HasNeighbor_* for the SAME physical rows that survived the cuts,
        # regardless of which branch produced final_df.
        raw_df_to_use = df.loc[final_df.index] if not final_df.empty else pd.DataFrame()

        # 2. Add Neighbor tracking
        if not final_df.empty and not raw_df_to_use.empty:
            for role in valid_all_roles.keys():
                col_name = f'HasNeighbor_{role}'
                if col_name in raw_df_to_use.columns:
                    final_df[col_name] = raw_df_to_use[col_name].astype(bool)

            # Track-level neighbor flag
            neighbor_columns = [col for col in final_df.columns if col.startswith('HasNeighbor')]
            final_df['trackNeighbor'] = final_df[neighbor_columns].any(axis=1)

            # PRESERVE THE INPUT ROW LABEL. The saved index itself is reset (a tidy
            # RangeIndex is what every downstream reader expects, and a parquet
            # round-trip is no place to carry meaning), so the label is written as
            # its own column first. Without it there is no record of WHICH input
            # rows survived the cuts, and code that assumed the index survived the
            # reset joined 39-45 % of its rows to the wrong events
            # (notes/fourboard-lsq-test.md). Use join_step9_rows() to consume it.
            final_df[SRC_ROW_COL] = final_df.index.to_numpy(dtype='int64')
            final_df = final_df.reset_index(drop=True)  # tidy index for the saved output

            out_name = f"{filepath.stem}.parquet"
            io_utils.write_parquet(final_df, out_name, compression='lz4')

            return f"Saved: {out_name}"
        else:
            return f"Filtered to Empty: {filepath.name}"

    except Exception as e:
        return f"Error processing {filepath.name}: {str(e)}"

# --- Main ---

def main():
    parser = argparse.ArgumentParser(description="Apply cuts to Parquet track files.")

    parser.add_argument('-d', '--inputdir', required=True, help='Directory containing track parquet files')
    parser.add_argument('-c', '--config', required=True, help='YAML config file')
    parser.add_argument('-r', '--runName', required=True, help='Run name in config')

    parser.add_argument('--distance_factor', type=float, default=3.0)
    parser.add_argument('--TOALower', type=int, default=100)
    parser.add_argument('--TOAUpper', type=int, default=500)
    parser.add_argument('--TOALowerTime', type=float, default=2)
    parser.add_argument('--TOAUpperTime', type=float, default=10)

    parser.add_argument('--convert-first', action='store_true')

    args = parser.parse_args()

    # 1. Load Config & Mapping
    with open(args.config) as f:
        config = yaml.safe_load(f)

    all_roles = {}
    for bid, info in config[args.runName].items():
        role = info.get('role')
        if role:
            all_roles[role] = bid

    # 2. Find Files (Parquet Only)
    input_path = Path(args.inputdir)
    files = natsorted(input_path.glob('track_*.parquet'))

    if not files:
        print("No parquet files found. Exit.")
        sys.exit(0)

    # 3. Process
    failures = 0
    for f in tqdm(files, desc="Processing Tracks"):
        result = process_single_file(f, args, all_roles)
        print(result)
        if result.startswith("Error"):
            failures += 1

    if failures:
        print(f"\n{failures}/{len(files)} file(s) FAILED to process.")
        sys.exit(1)

if __name__ == "__main__":
    main()