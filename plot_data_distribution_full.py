"""
Analyze distribution of drilling time-series data.

Input:
    timeseries.npy  (List[np.ndarray], each shape (T, 3))

Outputs:
    - Histograms for f_ext, velocity, displacement
    - CSV table with mean, median, std, skewness, kurtosis
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import skew, kurtosis


# ----------------------------
# Load data
# ----------------------------
OUTPUT_FOLDER = "raw_data_distributions"
TIMESERIES_PATH = "timeseries.npy"

timeseries_list = np.load(TIMESERIES_PATH, allow_pickle=True).tolist()

print(f"Loaded {len(timeseries_list)} runs")

# Concatenate all runs safely (time dimension only)
all_data = np.concatenate(timeseries_list, axis=0)  # shape (N, 3)

f_ext = all_data[:, 0]
velocity = all_data[:, 1]
displacement = all_data[:, 2]


# ----------------------------
# Compute statistics
# ----------------------------

def compute_stats(x):
    return {
        "mean": np.mean(x),
        "median": np.median(x),
        "std": np.std(x),
        "skewness": skew(x),
        "kurtosis": kurtosis(x, fisher=True),  # Fisher = excess kurtosis
    }

stats = {
    "f_ext": compute_stats(f_ext),
    "velocity": compute_stats(velocity),
    "displacement": compute_stats(displacement),
}

df_stats = pd.DataFrame(stats).T

print("\n=== Distribution Statistics ===")
print(df_stats.round(4))

# Save table
df_stats.to_csv("timeseries_distribution_stats.csv")
print("\nSaved stats table to 'timeseries_distribution_stats.csv'")


# ----------------------------
# Plot histograms
# ----------------------------

def plot_histogram_with_stats(data, name, bins=100):
    mean = np.mean(data)
    median = np.median(data)
    std = np.std(data)
    min_val = np.min(data)
    max_val = np.max(data)

    plt.figure(figsize=(7, 4))

    # Histogram
    plt.hist(data, bins=bins, density=True, alpha=0.75)

    # Vertical lines
    plt.axvline(mean, linestyle="--", linewidth=2, label=f"Mean = {mean:.3f}", color = 'black')
    plt.axvline(median, linestyle="-.", linewidth=2, label=f"Median = {median:.3f}", color = 'red')
    plt.axvline(mean + std, linestyle=":", linewidth=1.5, label=f"+1σ = {mean+std:.3f}", color = 'yellow')
    plt.axvline(mean - std, linestyle=":", linewidth=1.5, label=f"-1σ = {mean-std:.3f}", color = 'yellow')

    plt.axvline(min_val, linestyle="-", linewidth=1.5, label=f"Min = {min_val:.3f}", color= 'green')
    plt.axvline(max_val, linestyle="-", linewidth=1.5, label=f"Max = {max_val:.3f}", color= 'green')

    # Labels
    plt.xlabel(name)
    plt.ylabel("Density")
    plt.title(f"Distribution of {name}")

    plt.legend(fontsize=9)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(f"{OUTPUT_FOLDER}/hist_{name}.png")
    plt.close()


plot_histogram_with_stats(f_ext, "f_ext")
plot_histogram_with_stats(velocity, "velocity")
plot_histogram_with_stats(displacement, "displacement")

print("\nSaved histogram plots:")
print("  - hist_f_ext.png")
print("  - hist_velocity.png")
print("  - hist_displacement.png")
