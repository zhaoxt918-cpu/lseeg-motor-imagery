"""Plot original and bandpass-filtered EEG from the same S001 cue window."""

import argparse
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator, StrMethodFormatter
import numpy as np

from data_utils import extract_trials, load_run
from preprocess import bandpass_filter


RAW_COLOR = "#718096"
FILTERED_COLOR = "#008577"


def configure_plot_style():
    """Use an installed Chinese font and a consistent, readable plot style."""
    font_dir = Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts"
    for filename in ("msyh.ttc", "simhei.ttf", "simsun.ttc"):
        font_path = font_dir / filename
        if font_path.is_file():
            font_manager.fontManager.addfont(str(font_path))
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=font_path).get_name()
            break
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.unicode_minus": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#CBD5E0",
            "axes.labelcolor": "#334155",
            "xtick.color": "#475569",
            "ytick.color": "#475569",
            "grid.color": "#E2E8F0",
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def style_time_axis(ax, duration):
    """Apply shared time bounds and unobtrusive grid lines."""
    ax.set_xlim(0, duration)
    ax.set_xticks(np.arange(0, duration + 0.01, 1))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=3))
    ax.grid(True, alpha=0.8)


def plot_raw_and_filtered(raw, filtered, channels, fs, title, output_path):
    """Show true original CSV values beside the filtered signal for all channels."""
    time = np.arange(raw.shape[-1]) / fs
    duration = raw.shape[-1] / fs
    fig, axes = plt.subplots(8, 2, figsize=(15, 16), sharex=True, layout="constrained")
    fig.suptitle(f"{title}\n同一个 5 秒 cue 窗口 · 250 Hz · 1250 个采样点", fontsize=17)
    axes[0, 0].set_title("原始信号（保留直流偏置）", color=RAW_COLOR, fontsize=13, pad=12)
    axes[0, 1].set_title("8–30 Hz 带通滤波后（零相位）", color=FILTERED_COLOR, fontsize=13, pad=12)
    filtered_limit = max(float(np.abs(filtered).max()) * 1.08, 1e-6)
    for row, channel in enumerate(channels):
        left, right = axes[row]
        left.plot(time, raw[row], color=RAW_COLOR, linewidth=0.7)
        right.plot(time, filtered[row], color=FILTERED_COLOR, linewidth=0.8)
        left.set_ylabel(f"{channel}\nCSV 幅值", fontsize=11)
        right.set_ylabel("CSV 幅值")
        left.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        right.set_ylim(-filtered_limit, filtered_limit)
        for ax in (left, right):
            style_time_axis(ax, duration)
    axes[-1, 0].set_xlabel("距标签行的时间（秒）")
    axes[-1, 1].set_xlabel("距标签行的时间（秒）")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_centered_comparison(raw, filtered, channels, fs, title, output_path):
    """Overlay centered raw data and unnormalized filtered data on identical axes."""
    time = np.arange(raw.shape[-1]) / fs
    centered = raw.astype(np.float64) - raw.mean(axis=-1, keepdims=True, dtype=np.float64)
    duration = raw.shape[-1] / fs
    fig, axes = plt.subplots(8, 1, figsize=(15, 14), sharex=True, layout="constrained")
    fig.suptitle(
        f"{title} · 波形对比\n原始曲线仅减去各通道均值用于显示；两条曲线均未做 z-score",
        fontsize=16,
    )
    limit = max(float(np.abs(centered).max()), float(np.abs(filtered).max()), 1e-6) * 1.05
    for row, (ax, channel) in enumerate(zip(axes, channels)):
        ax.plot(time, centered[row], color=RAW_COLOR, linewidth=0.75, alpha=0.7, label="原始信号（去均值显示）")
        ax.plot(time, filtered[row], color=FILTERED_COLOR, linewidth=0.9, label="8–30 Hz 滤波后")
        ax.set_ylabel(f"{channel}\nCSV 幅值", fontsize=11)
        ax.set_ylim(-limit, limit)
        style_time_axis(ax, duration)
        if row == 0:
            ax.legend(loc="upper right", ncols=2, framealpha=0.95, fontsize=9)
    axes[-1].set_xlabel("距标签行的时间（秒）")
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=int, choices=(1, 2, 3), default=1)
    parser.add_argument("--trial", type=int, default=1, help="Trial number, starting at 1.")
    parser.add_argument("--output-dir", type=Path, default=root / "plots")
    args = parser.parse_args()
    df, channels = load_run(root / "Training set" / f"S001-{args.run:03d}_eeg.csv")
    X, y, _ = extract_trials(df, channels, sfreq=250, win_sec=5.0)
    if not 1 <= args.trial <= len(X):
        parser.error(f"--trial must be between 1 and {len(X)}")
    raw = X[args.trial - 1]
    filtered = bandpass_filter(raw[np.newaxis])[0]
    assert raw.shape == filtered.shape == (8, 1250)
    assert np.isfinite(raw).all() and np.isfinite(filtered).all()
    label = ("rest", "move")[int(y[args.trial - 1])]
    title = f"S001 · Run {args.run} · 试次 {args.trial} · {label}"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stem = f"s001_run{args.run}_trial{args.trial}"
    comparison_path = args.output_dir / f"{stem}_raw_vs_filtered.png"
    centered_path = args.output_dir / f"{stem}_waveform_comparison.png"
    configure_plot_style()
    plot_raw_and_filtered(raw, filtered, channels, 250, title, comparison_path)
    plot_centered_comparison(raw, filtered, channels, 250, title, centered_path)
    print(f"Selected trial: {args.trial}; label: {label}; shape: {raw.shape}")
    print(f"Raw min/max: {raw.min():.6f} / {raw.max():.6f}")
    print(f"Filtered min/max: {filtered.min():.6f} / {filtered.max():.6f}")
    print(f"Saved: {comparison_path.resolve()}")
    print(f"Saved: {centered_path.resolve()}")


if __name__ == "__main__":
    main()
