"""Inspect EEG columns and raw event markers without changing the CSV."""

import argparse
from pathlib import Path

import pandas as pd


EEG_CHANNELS = ("Fz", "C3", "Cz", "C4", "PO7", "Pz", "PO8", "Oz")
DEFAULT_CSV = Path(__file__).resolve().parent / "Training set" / "S001-001_eeg.csv"


def find_marker_column(df):
    """Find the documented marker column or its observed name in S001."""
    for name in ("Event Marker", "Marker_val"):
        if name in df.columns:
            return name
    raise ValueError(f"No marker column found. Actual columns: {df.columns.tolist()}")


def print_overview(df, marker_column):
    """Print the requested dataframe preview and unmodified marker values."""
    print("df.head():")
    print(df.head().to_string())
    print("\ndf.columns:")
    print(df.columns)
    print(f"\nData shape: {df.shape}")
    print(f"Marker column: {marker_column!r}")
    if marker_column != "Event Marker":
        print("'Event Marker' is absent; inspecting the actual marker column above.")
    print("First 50 unique marker values (encounter order, including NaN):")
    print(df[marker_column].unique()[:50])
    print("\nAll marker counts (including empty cells):")
    print(df[marker_column].value_counts(dropna=False).to_string())


def print_eeg_channels(df):
    """Check all eight named EEG channels; exclude time and marker columns."""
    missing = [name for name in EEG_CHANNELS if name not in df.columns]
    if missing:
        raise ValueError(f"Missing EEG channels: {missing}")
    print(f"\nEEG channels ({len(EEG_CHANNELS)}): {list(EEG_CHANNELS)}")
    print(f"EEG data shape: {df.loc[:, list(EEG_CHANNELS)].shape}")


def print_start_followups(markers, start_names):
    """Report the next sample row and next nonempty event for each start."""
    starts = markers[markers.isin(start_names)]
    events = markers.dropna()
    print(f"\nStart markers: {list(start_names)}")
    print(f"Total start indices: {len(starts)}")
    print(f"Start indices (zero-based data rows): {starts.index.tolist()}")
    if starts.empty:
        print("No matching starts; no following markers to report.")
        return

    rows = []
    for index, start_marker in starts.items():
        following = events.loc[events.index > index]
        rows.append(
            {
                "start_index": index,
                "start_marker": start_marker,
                "next_row_marker": (
                    markers.iloc[index + 1] if index + 1 < len(markers) else "<EOF>"
                ),
                "next_nonempty_index": following.index[0] if not following.empty else None,
                "next_nonempty_marker": following.iloc[0] if not following.empty else None,
            }
        )
    report = pd.DataFrame(rows)
    print("Following markers (NaN means an empty cell in the next sample row):")
    print(report.to_string(index=False))
    print("Next nonempty marker counts:")
    print(report["next_nonempty_marker"].value_counts(dropna=False).to_string())


def print_label_counts(markers):
    """Count only literal rest/move markers across the complete CSV."""
    counts = markers[markers.isin(("rest", "move"))].value_counts()
    print("\nLabel counts in the marker column:")
    print(counts.reindex(("rest", "move"), fill_value=0).to_string())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=DEFAULT_CSV)
    args = parser.parse_args()
    print(f"CSV: {args.csv.resolve()}")
    df = pd.read_csv(args.csv)
    marker_column = find_marker_column(df)
    print_overview(df, marker_column)
    print_eeg_channels(df)
    markers = df[marker_column]
    print_start_followups(markers, ("cue_start",))
    if not markers.eq("cue_start").any():
        print("\nActual format: no literal 'cue_start' markers.")
        print("Inspecting 'trial_start' and 'trail_start' exactly as spelled in the CSV.")
        print_start_followups(markers, ("trial_start", "trail_start"))
    print_label_counts(markers)


if __name__ == "__main__":
    main()
