"""Render the 50-longest single-GPU-capable Chai benchmark with key metrics."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "longest50_per_input.csv"
OUT = ROOT / "benchmarks" / "longest50_score_and_timing.png"


def main() -> None:
    df = pd.read_csv(DATA)
    pearson = df["stock_iptm"].corr(df["two_gpu_iptm"], method="pearson")
    mean_delta = df["iptm_difference"].mean()
    max_abs_delta = df["iptm_difference"].abs().max()
    median_wall_ratio = (df["two_gpu_wall_seconds"] / df["one_gpu_seconds"]).median()
    median_gpu_time_ratio = df["gpu_time_ratio"].median()

    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.5), constrained_layout=False)
    fig.subplots_adjust(top=0.88, left=0.06, right=0.985, bottom=0.12, wspace=0.24)
    fig.suptitle("Chai-1 long-protein benchmark: 50/50 matched hybrid inputs", fontsize=18, y=0.965)

    cmap = plt.get_cmap("viridis")
    colors = cmap((df["protein_length_aa"] - df["protein_length_aa"].min()) /
                  (df["protein_length_aa"].max() - df["protein_length_aa"].min()))

    ax = axes[0]
    ax.scatter(df["stock_iptm"], df["two_gpu_iptm"], c=colors, s=45, edgecolor="white", linewidth=0.45)
    limits = [min(df["stock_iptm"].min(), df["two_gpu_iptm"].min()) - .025,
              max(df["stock_iptm"].max(), df["two_gpu_iptm"].max()) + .025]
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
    limits = [0, max(df["one_gpu_seconds"].max(), df["two_gpu_wall_seconds"].max()) + 4]
    ax.plot(limits, limits, "--", color="#64748B", lw=1.3)
    ax.set(xlim=limits, ylim=limits, xlabel="One GPU wall time (s)", ylabel="Two GPUs wall time (s)", title="Time per prediction")
    ax.text(
        0.03, 0.97,
        f"Median wall-time ratio = {median_wall_ratio:.3f}×\nMedian total GPU-time ratio = {median_gpu_time_ratio:.3f}×",
        transform=ax.transAxes, ha="left", va="top", fontsize=10,
        bbox={"boxstyle": "round,pad=0.35", "facecolor": "#FFFFFF", "edgecolor": "#CBD5E1", "alpha": 0.94},
    )

    ax = axes[2]
    ax.scatter(df["protein_length_aa"], df["two_gpu_gpu_seconds"] / 3600, c=colors, s=45, edgecolor="white", linewidth=0.45)
    ax.axhline(1, ls="--", color="#64748B", lw=1.3)
    ax.set(xlabel="Protein length (aa)", ylabel="Two-GPU GPU-hours / one-GPU GPU-hours", title="Total compute used")
    ax.set_ylim(0.96, max((df["two_gpu_gpu_seconds"] / 3600).max() + .03, 1.75))
    fig.savefig(OUT, dpi=240, bbox_inches="tight")


if __name__ == "__main__":
    main()
