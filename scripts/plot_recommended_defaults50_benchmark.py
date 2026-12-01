"""Render the 50-pair Chai-recommended-settings context-parallel benchmark."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "recommended_defaults_50_per_input.csv"
OUT = ROOT / "benchmarks" / "recommended_defaults50_score_and_timing.png"


def main() -> None:
    df = pd.read_csv(DATA)
    pearson = df["stock_iptm"].corr(df["two_gpu_iptm"], method="pearson")
    mean_delta = df["iptm_difference"].mean()
    max_abs_delta = df["iptm_difference"].abs().max()
    wall_ratio = df["two_gpu_wall_seconds"] / df["one_gpu_seconds"]
    gpu_ratio = df["gpu_time_ratio"]

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), constrained_layout=False)
    fig.subplots_adjust(top=0.88, left=0.06, right=0.985, bottom=0.12, wspace=0.24)
    fig.suptitle(
        "Chai-1 recommended-settings benchmark: 50/50 matched hybrid inputs",
        fontsize=18,
        y=0.965,
    )

    span = df["protein_length_aa"].max() - df["protein_length_aa"].min()
    scaled_lengths = (df["protein_length_aa"] - df["protein_length_aa"].min()) / max(span, 1)
    colors = plt.get_cmap("viridis")(scaled_lengths)

    ax = axes[0]
    ax.scatter(df["stock_iptm"], df["two_gpu_iptm"], c=colors, s=45, edgecolor="white", linewidth=0.45)
    limits = [
        min(df["stock_iptm"].min(), df["two_gpu_iptm"].min()) - 0.025,
        max(df["stock_iptm"].max(), df["two_gpu_iptm"].max()) + 0.025,
    ]
    ax.plot(limits, limits, "--", color="#64748B", lw=1.3)
    ax.set(xlim=limits, ylim=limits, xlabel="One GPU ipTM", ylabel="Two GPUs ipTM", title="Matched score agreement")
    ax.text(
        0.03, 0.97,
        f"Pearson r = {pearson:.5f}\nMean ΔipTM = {mean_delta:+.6f}\nMax |ΔipTM| = {max_abs_delta:.6f}",
        transform=ax.transAxes, ha="left", va="top", fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1", "alpha": 0.94},
    )

    ax = axes[1]
    ax.scatter(df["one_gpu_seconds"], df["two_gpu_wall_seconds"], c=colors, s=45, edgecolor="white", linewidth=0.45)
    limit = max(df["one_gpu_seconds"].max(), df["two_gpu_wall_seconds"].max()) + 25
    ax.plot([0, limit], [0, limit], "--", color="#64748B", lw=1.3)
    ax.set(xlim=(0, limit), ylim=(0, limit), xlabel="One GPU wall time (s)", ylabel="Two GPUs wall time (s)", title="Time per prediction")
    ax.text(
        0.03, 0.97,
        f"Median wall-time ratio = {wall_ratio.median():.3f}×\nMedian total GPU-time ratio = {gpu_ratio.median():.3f}×",
        transform=ax.transAxes, ha="left", va="top", fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1", "alpha": 0.94},
    )

    ax = axes[2]
    ax.scatter(df["protein_length_aa"], gpu_ratio, c=colors, s=55, edgecolor="white", linewidth=0.6)
    ax.axhline(1, ls="--", color="#64748B", lw=1.3)
    ax.set(xlabel="Protein length (aa)", ylabel="Two-GPU / one-GPU GPU-time ratio", title="Total compute used")
    ax.set_ylim(0.96, max(gpu_ratio.max() + 0.05, 2.0))

    fig.savefig(OUT, dpi=240, bbox_inches="tight")


if __name__ == "__main__":
    main()
