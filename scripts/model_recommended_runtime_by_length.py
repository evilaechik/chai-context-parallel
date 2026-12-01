"""Fit transparent length-based runtime models for the 50-pair default Chai panel."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "benchmarks" / "recommended_defaults_50_per_input.csv"
OUT_TABLE = ROOT / "benchmarks" / "recommended_defaults50_length_runtime_predictions.csv"
OUT_SUMMARY = ROOT / "benchmarks" / "recommended_defaults50_length_runtime_model.tsv"
OUT_FIGURE = ROOT / "benchmarks" / "recommended_defaults50_time_vs_length.png"


def fit_linear(x: np.ndarray, y: np.ndarray) -> tuple[float, float, float, float]:
    slope, intercept = np.polyfit(x, y, 1)
    predicted = intercept + slope * x
    r2 = 1 - np.sum((y - predicted) ** 2) / np.sum((y - y.mean()) ** 2)
    return float(intercept), float(slope), float(r2), float(np.sqrt(np.mean((y - predicted) ** 2)))


def main() -> None:
    df = pd.read_csv(DATA)
    length = df["protein_length_aa"].to_numpy(float)
    stock = df["one_gpu_seconds"].to_numpy(float)
    two_wall = df["two_gpu_wall_seconds"].to_numpy(float)
    two_gpu_seconds = df["two_gpu_gpu_seconds"].to_numpy(float)
    ratio = df["gpu_time_ratio"].to_numpy(float)

    stock_model = fit_linear(length, stock)
    wall_model = fit_linear(length, two_wall)
    gpu_model = fit_linear(length, two_gpu_seconds)
    ratio_model = fit_linear(length, ratio)

    df["predicted_one_gpu_seconds"] = stock_model[0] + stock_model[1] * length
    df["predicted_two_gpu_wall_seconds"] = wall_model[0] + wall_model[1] * length
    df["predicted_two_gpu_gpu_seconds"] = gpu_model[0] + gpu_model[1] * length
    df["predicted_gpu_time_ratio"] = ratio_model[0] + ratio_model[1] * length
    df.to_csv(OUT_TABLE, index=False)

    # Where the fitted total GPU-seconds lines cross. It is an exploratory
    # estimate, not a cutoff, because the ratio fit has modest explanatory power.
    break_even = (stock_model[0] - gpu_model[0]) / (gpu_model[1] - stock_model[1])
    summary = [
        ("Panel", "50 matched hybrid inputs; 3 recycles, 200 steps, 5 samples"),
        ("One-GPU seconds model", f"{stock_model[0]:.3f} + {stock_model[1]:.6f} × length aa"),
        ("One-GPU time model R²", f"{stock_model[2]:.3f}"),
        ("Two-GPU wall seconds model", f"{wall_model[0]:.3f} + {wall_model[1]:.6f} × length aa"),
        ("Two-GPU wall-time model R²", f"{wall_model[2]:.3f}"),
        ("Two-GPU total GPU-seconds model", f"{gpu_model[0]:.3f} + {gpu_model[1]:.6f} × length aa"),
        ("Two-GPU total GPU-time model R²", f"{gpu_model[2]:.3f}"),
        ("GPU-time ratio model", f"{ratio_model[0]:.3f} + {ratio_model[1]:.7f} × length aa"),
        ("GPU-time ratio model R²", f"{ratio_model[2]:.3f}"),
        ("Exploratory fitted break-even length aa", f"{break_even:.0f}"),
        ("Interpretation", "Total GPU-seconds are estimated as two-GPU wall time × 2; use the ratio trend descriptively, not as a scheduling rule."),
    ]
    pd.DataFrame(summary, columns=["metric", "value"]).to_csv(OUT_SUMMARY, sep="\t", index=False)

    grid = np.linspace(length.min(), length.max(), 200)
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6.2), constrained_layout=False)
    fig.subplots_adjust(top=0.85, left=0.065, right=0.985, bottom=0.14, wspace=0.26)
    fig.suptitle("Chai recommended settings: runtime and estimated GPU use versus protein length", fontsize=17, y=0.96)

    ax = axes[0]
    ax.scatter(length, stock, s=46, color="#276FBF", alpha=.85, edgecolor="white", linewidth=.45, label="One GPU wall time")
    ax.scatter(length, two_wall, s=46, color="#D97706", alpha=.85, edgecolor="white", linewidth=.45, label="Two-GPU wall time")
    ax.plot(grid, stock_model[0] + stock_model[1] * grid, color="#276FBF", lw=2)
    ax.plot(grid, wall_model[0] + wall_model[1] * grid, color="#D97706", lw=2)
    ax.set(xlabel="Protein length (aa)", ylabel="Wall time (s)", title="Prediction time")
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.03, .05, f"One GPU R² = {stock_model[2]:.2f}\nTwo GPUs R² = {wall_model[2]:.2f}", transform=ax.transAxes,
            bbox={"boxstyle":"round,pad=.3", "facecolor":"white", "edgecolor":"#CBD5E1"})

    ax = axes[1]
    ax.scatter(length, stock, s=46, color="#276FBF", alpha=.85, edgecolor="white", linewidth=.45, label="One GPU")
    ax.scatter(length, two_gpu_seconds, s=46, color="#7C3AED", alpha=.85, edgecolor="white", linewidth=.45, label="Two GPUs × wall time")
    ax.plot(grid, stock_model[0] + stock_model[1] * grid, color="#276FBF", lw=2)
    ax.plot(grid, gpu_model[0] + gpu_model[1] * grid, color="#7C3AED", lw=2)
    ax.axvline(break_even, color="#64748B", ls="--", lw=1.2)
    ax.set(xlabel="Protein length (aa)", ylabel="Estimated allocated GPU-seconds", title="Total GPU-time estimate")
    ax.legend(frameon=False, loc="upper left")
    ax.text(0.03, .05, f"Fitted crossover ≈ {break_even:.0f} aa\nTwo-GPU estimate R² = {gpu_model[2]:.2f}", transform=ax.transAxes,
            bbox={"boxstyle":"round,pad=.3", "facecolor":"white", "edgecolor":"#CBD5E1"})

    ax = axes[2]
    ax.scatter(length, ratio, s=50, color="#0F766E", alpha=.88, edgecolor="white", linewidth=.45)
    ax.plot(grid, ratio_model[0] + ratio_model[1] * grid, color="#0F766E", lw=2)
    ax.axhline(1, color="#64748B", ls="--", lw=1.2)
    ax.set(xlabel="Protein length (aa)", ylabel="Two-GPU / one-GPU estimated GPU-time", title="GPU-time ratio")
    ax.text(0.03, .05, f"Ratio model R² = {ratio_model[2]:.2f}\nNear 1 = similar allocated GPU-time", transform=ax.transAxes,
            bbox={"boxstyle":"round,pad=.3", "facecolor":"white", "edgecolor":"#CBD5E1"})

    fig.savefig(OUT_FIGURE, dpi=240, bbox_inches="tight")


if __name__ == "__main__":
    main()
