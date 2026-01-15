"""
Train / Test preprocessing script for drilling time-series data.

Outputs:
- testset.npy  : List[np.ndarray], raw runs (no preprocessing)
- trainset.npy : List[np.ndarray], preprocessed runs

Each run has shape (T, 3):
    [f_ext_desired, velocity_desired, relative_displacement]
"""

import json
import numpy as np
from pathlib import Path
from typing import List, Optional, Set
import matplotlib.pyplot as plt

DATA_ROOT = "training_data_raw"
TEST_SET_JSON = "review_data/cross_validation_results/test_set_info.json"

def normalize_run_id(name: str) -> str:
    """
    Strip everything before 'participant' in a run name.
    """
    idx = name.find("participant")
    if idx == -1:
        return name
    return name[idx:]


def plot_velocity_distributions(
    train_runs: List[np.ndarray],
    test_runs: List[np.ndarray],
    bins: int = 100,
):
    """
    Plot velocity distributions for train and test sets
    in the same figure.
    """
    if not train_runs or not test_runs:
        print("Skipping velocity distribution plot (empty dataset).")
        return

    train_vels = np.concatenate([r[:, 1] for r in train_runs])
    test_vels = np.concatenate([r[:, 1] for r in test_runs])

    # Compute mean and std for legend
    train_mean, train_std = float(np.mean(train_vels)), float(np.std(train_vels))
    test_mean, test_std = float(np.mean(test_vels)), float(np.std(test_vels))

    plt.figure(figsize=(8, 5))
    plt.hist(
        train_vels,
        bins=bins,
        density=True,
        alpha=0.6,
        label=f"Train (preprocessed) μ={train_mean:.3f}, σ={train_std:.3f}",
    )
    plt.hist(
        test_vels,
        bins=bins,
        density=True,
        alpha=0.6,
        label=f"Test (raw) μ={test_mean:.3f}, σ={test_std:.3f}",
    )

    plt.xlabel("Velocity")
    plt.ylabel("Density")
    plt.title("Velocity Distribution: Train vs Test")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

# ----------------------------
# Load single run (raw)
# ----------------------------

def load_run_raw(json_path: Path) -> Optional[np.ndarray]:
    """
    Load a drilling run JSON file with NO preprocessing.
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    if not data or len(data) < 2:
        return None

    p0 = np.array([
        data[0]["ee_pose"]["position"]["x"],
        data[0]["ee_pose"]["position"]["y"],
        data[0]["ee_pose"]["position"]["z"],
    ], dtype=np.float32)

    T = len(data)
    forces = np.zeros(T, dtype=np.float32)
    velocities = np.zeros(T, dtype=np.float32)
    displacements = np.zeros(T, dtype=np.float32)

    for i, sample in enumerate(data):
        forces[i] = float(sample["f_ext_desired"])
        velocities[i] = float(sample["velocity_desired"])

        p = np.array([
            sample["ee_pose"]["position"]["x"],
            sample["ee_pose"]["position"]["y"],
            sample["ee_pose"]["position"]["z"],
        ], dtype=np.float32)

        displacements[i] = np.linalg.norm(p - p0)

    ts = np.stack([forces, velocities, displacements], axis=1)

    if not np.all(np.isfinite(ts)):
        return None

    return ts


# ----------------------------
# Load single run (train preprocessing)
# ----------------------------

def load_run_train(json_path: Path) -> Optional[np.ndarray]:
    """
    Load and preprocess a single training run.

    Guarantees:
    - Cut strictly at real_breakthrough_idx (no leakage)
    - Clip per-run velocity outliers to mean ± 1*std (preserve timestamps)
    - Force, velocity, and displacement remain perfectly aligned
    """
    with open(json_path, "r") as f:
        data = json.load(f)

    if not data or len(data) < 2:
        return None

    # ----------------------------
    # Breakthrough cutoff
    # ----------------------------
    break_idx = data[0].get("real_breakthrough_idx", None)
    if break_idx is not None:
        break_idx = min(break_idx, len(data))
        data = data[:break_idx]

    if len(data) < 2:
        return None

    # ----------------------------
    # Build full observation tensor
    # ----------------------------
    p0 = np.array([
        data[0]["ee_pose"]["position"]["x"],
        data[0]["ee_pose"]["position"]["y"],
        data[0]["ee_pose"]["position"]["z"],
    ], dtype=np.float32)

    T = len(data)
    ts = np.zeros((T, 3), dtype=np.float32)

    for i, sample in enumerate(data):
        ts[i, 0] = float(sample["f_ext_desired"])
        ts[i, 1] = float(sample["velocity_desired"])

        p = np.array([
            sample["ee_pose"]["position"]["x"],
            sample["ee_pose"]["position"]["y"],
            sample["ee_pose"]["position"]["z"],
        ], dtype=np.float32)

        ts[i, 2] = np.linalg.norm(p - p0)

    # ----------------------------
    # Per-run velocity clipping (preserve timestamps)
    # ----------------------------
    vel = ts[:, 1]
    vel_mean = float(np.mean(vel))
    vel_std = float(np.std(vel))

    # Clip velocity values to [mean - std, mean + std] but keep rows
    ts[:, 1] = np.clip(vel, vel_mean - vel_std, vel_mean + vel_std)

    # ----------------------------
    # Sanity checks
    # ----------------------------
    if ts.shape[0] < 2:
        return None
    if not np.all(np.isfinite(ts)):
        return None

    return ts



# ----------------------------
# Main dataset builder
# ----------------------------

def build_datasets(
    data_root: Path,
    test_ids: Set[str],
):
    train_runs: List[np.ndarray] = []
    test_runs: List[np.ndarray] = []

    files = sorted(data_root.rglob("*.json"))
    files = list(files)
    total = len(files)

    # Try to use tqdm for progress, otherwise fall back to periodic prints
    use_tqdm = False
    try:
        from tqdm import tqdm as _tqdm  # type: ignore
        iterator = _tqdm(files, desc="Processing JSON files", unit="file")
        use_tqdm = True
    except Exception:
        iterator = iter(files)

    processed = 0
    skipped = 0

    for json_file in iterator:
        processed += 1
        run_id = normalize_run_id(json_file.stem)

        if run_id in test_ids:
            ts = load_run_raw(json_file)
            if ts is not None:
                test_runs.append(ts)
            else:
                skipped += 1
                if not use_tqdm:
                    print(f"test run: {run_id} not found")
        else:
            ts = load_run_train(json_file)
            if ts is not None:
                train_runs.append(ts)
            else:
                skipped += 1

        # Periodic progress print when tqdm isn't available
        if (not use_tqdm) and (processed % 100 == 0 or processed == total):
            print(
                f"Processed {processed}/{total} files. Train: {len(train_runs)}, Test: {len(test_runs)}, Skipped: {skipped}"
            )

    # Final summary when tqdm wasn't used (tqdm shows final state itself)
    if not use_tqdm:
        print(f"Finished processing {total} files. Train: {len(train_runs)}, Test: {len(test_runs)}, Skipped: {skipped}")

    return train_runs, test_runs



# ----------------------------
# Script entry point
# ----------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--data_root", type=str, default=DATA_ROOT)
    parser.add_argument("--test_json", type=str, default=TEST_SET_JSON)
    parser.add_argument("--train_out", type=str, default="nn_trainset.npy")
    parser.add_argument("--test_out", type=str, default="nn_testset.npy")
    args = parser.parse_args()

    data_root = Path(args.data_root)

    with open(args.test_json, "r") as f:
        test_info = json.load(f)
    # Normalize test ids from JSON to match filenames normalized by
    # `normalize_run_id(json_file.stem)` (strip any prefix before 'participant').
    test_ids = set(normalize_run_id(t) for t in test_info["test_ids"])

    train_runs, test_runs = build_datasets(data_root, test_ids)
    plot_velocity_distributions(train_runs, test_runs)


    np.save(args.train_out, np.array(train_runs, dtype=object))
    np.save(args.test_out, np.array(test_runs, dtype=object))

    print(f"Train runs: {len(train_runs)}")
    print(f"Test runs:  {len(test_runs)}")
    print(f"Saved train set to: {args.train_out}")
    print(f"Saved test set to:  {args.test_out}")
