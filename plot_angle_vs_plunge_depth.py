import os
import json
import numpy as np
import matplotlib.pyplot as plt
from collections import defaultdict

TRAINING_DATA_DIR = "training_data_raw"

# -----------------------------
# Collect data
# -----------------------------

# Structure:
# data_all[(bone_type, angle)] = list of STP values
data_all = defaultdict(list)

for file in os.listdir(TRAINING_DATA_DIR):
    if not file.endswith(".json"):
        continue

    filepath = os.path.join(TRAINING_DATA_DIR, file)
    with open(filepath, "r") as f:
        data = json.load(f)

    # Metadata (constant per run)
    stp = data[0]["soft_tissue_penetration_mm"]
    angle = int(data[0]["drilling_angle"])
    bone_type = data[0]["bone_type"]

    data_all[(bone_type, angle)].append(stp)

print(f"Loaded data from {len(set(data_all.keys()))} bone-angle combinations")

# -----------------------------
# Helper: compute stats
# -----------------------------

def compute_stats(values):
    values = np.asarray(values)
    return {
        "mean": np.mean(values),
        "median": np.median(values),
        "std": np.std(values),
        "n": len(values),
    }

# -----------------------------
# Print statistics
# -----------------------------

print("\n=== Soft Tissue Penetration Statistics (mm) ===")
for (bone, angle), values in sorted(data_all.items()):
    stats = compute_stats(values)
    print(
        f"Bone={bone:8s} | Angle={angle:3d}° | "
        f"N={stats['n']:3d} | "
        f"Mean={stats['mean']:.3f} | "
        f"Median={stats['median']:.3f} | "
        f"Std={stats['std']:.3f}"
    )

# -----------------------------
# Plot: All bones together
# -----------------------------

plt.figure(figsize=(8, 6))

for (bone, angle), values in sorted(data_all.items()):
    stats = compute_stats(values)
    angles = np.full(len(values), angle)

    label = (
        f"{bone} @ {angle}° "
        f"(μ={stats['mean']:.2f}, "
        f"med={stats['median']:.2f}, "
        f"σ={stats['std']:.2f})"
    )

    plt.scatter(angles, values, alpha=0.7, label=label)

plt.xlabel("Drilling Angle (deg)")
plt.ylabel("Soft Tissue Penetration (mm)")
plt.title("Soft Tissue Penetration vs Drilling Angle (All Bones)")
plt.grid(True)
plt.legend(fontsize=8)
plt.tight_layout()
plt.savefig("stp_vs_angle_all_bones.png")
plt.close()

print("\nSaved plot: stp_vs_angle_all_bones.png")

# -----------------------------
# Plot: Separate per bone type
# -----------------------------

bone_types = ["GENERIC", "FEMUR", "ULNA"]

for bone in bone_types:
    plt.figure(figsize=(7, 5))

    for angle in [60, 70, 80, 90]:
        values = data_all.get((bone, angle), [])
        if len(values) == 0:
            continue

        stats = compute_stats(values)
        angles = np.full(len(values), angle)

        label = (
            f"{angle}° "
            f"(μ={stats['mean']:.2f}, "
            f"med={stats['median']:.2f}, "
            f"σ={stats['std']:.2f})"
        )

        plt.scatter(angles, values, alpha=0.8, label=label)

    plt.xlabel("Drilling Angle (deg)")
    plt.ylabel("Soft Tissue Penetration (mm)")
    plt.title(f"Soft Tissue Penetration vs Angle — {bone}")
    plt.grid(True)
    plt.legend(fontsize=9)
    plt.tight_layout()
    plt.savefig(f"stp_vs_angle_{bone.lower()}.png")
    plt.close()

    print(f"Saved plot: stp_vs_angle_{bone.lower()}.png")
