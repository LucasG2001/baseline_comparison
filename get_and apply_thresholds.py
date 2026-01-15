import json
import glob
import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ---------- CONFIG ----------
DATA_DIR = "training_data/"
OUTPUT_DIR = "output_thresholded"
DISPLACEMENT_THRESHOLD = -0.001  # -1 mm
TRAIN_RATIO = 0.7
RANDOM_STATE = 42
# ----------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "train"), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, "val"), exist_ok=True)

json_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))

def parse_participant_run(filepath):
    parts = filepath.split(os.sep)
    participant = parts[-2] if len(parts) > 1 else "unknown"
    run = os.path.splitext(parts[-1])[0]
    return participant, run

# =====================================================
# Load and organize data by participant-run pairs
# =====================================================
all_data = []

for filepath in json_files:
    with open(filepath, "r") as f:
        data = json.load(f)
    
    if not data:
        continue
    
    participant, run = parse_participant_run(filepath)
    bp_idx = data[0]["real_breakthrough_idx"]
    
    all_data.append({
        'filepath': filepath,
        'data': data,
        'bp_idx': bp_idx,
        'participant': participant,
        'run': run,
        'id': f"{participant}_{run}"
    })

print(f"Total valid runs loaded: {len(all_data)}")

# =====================================================
# Train/Val Split - keeping runs together
# =====================================================
ids = [item['id'] for item in all_data]
train_ids, val_ids = train_test_split(
    ids, 
    train_size=TRAIN_RATIO, 
    random_state=RANDOM_STATE,
    shuffle=True
)

train_data = [item for item in all_data if item['id'] in train_ids]
val_data = [item for item in all_data if item['id'] in val_ids]

print(f"\nTrain set: {len(train_data)} runs")
print(f"Val set: {len(val_data)} runs")
print(f"Split ratio: {len(train_data)/len(all_data):.2%} / {len(val_data)/len(all_data):.2%}")

# =====================================================
# TRAIN PHASE: collect breakpoint values for thresholds
# =====================================================
print("\n" + "="*50)
print("TRAINING PHASE")
print("="*50)

bp_velocity = []
bp_f_ext = []
bp_dt_f_ext = []

for item in train_data:
    data = item['data']
    bp_idx = item['bp_idx']

    # skip if no breakthrough is in this run
    if bp_idx == None:
        continue
    
    e = data[bp_idx]
    bp_velocity.append(e["velocity_desired"])
    bp_f_ext.append(e["f_ext_desired"])
    bp_dt_f_ext.append(e["dt_Fext_desired"])

# Compute thresholds from training data
velocity_th = min(bp_velocity)
f_ext_th = min(bp_f_ext)
dt_f_ext_th = min(bp_dt_f_ext)

print("\nThresholds learned from training data:")
print(f" velocity: {velocity_th:.6f}")
print(f" f_ext:    {f_ext_th:.6f}")
print(f" dt_fext:  {dt_f_ext_th:.6f}")

# Compute initial statistics for CI methods from training data
all_train_velocity = []
all_train_f_ext = []
all_train_dt_f_ext = []

for item in train_data:
    data = item['data']
    all_train_velocity.extend([e["velocity_desired"] for e in data])
    all_train_f_ext.extend([e["f_ext_desired"] for e in data])
    all_train_dt_f_ext.extend([e["dt_Fext_desired"] for e in data])

train_velocity_mean = np.mean(all_train_velocity)
train_velocity_std = np.std(all_train_velocity)
train_f_ext_mean = np.mean(all_train_f_ext)
train_f_ext_std = np.std(all_train_f_ext)
train_dt_f_ext_mean = np.mean(all_train_dt_f_ext)
train_dt_f_ext_std = np.std(all_train_dt_f_ext)

print("\nInitial statistics from training data (for CI methods):")
print(f" velocity: mean={train_velocity_mean:.6f}, std={train_velocity_std:.6f}")
print(f" f_ext:    mean={train_f_ext_mean:.6f}, std={train_f_ext_std:.6f}")
print(f" dt_fext:  mean={train_dt_f_ext_mean:.6f}, std={train_dt_f_ext_std:.6f}")

# =====================================================
# Helper functions
# =====================================================
def compute_displacement(data):
    p0 = data[0]["ee_pose"]["position"]
    p0_norm = np.linalg.norm([p0["x"], p0["y"], p0["z"]])

    disp = []
    for e in data:
        p = e["ee_pose"]["position"]
        p_norm = np.linalg.norm([p["x"], p["y"], p["z"]])
        disp.append(p_norm - p0_norm)

    return np.array(disp)

# =====================================================
# Prediction functions
# =====================================================
def stateful_rolling_ci_detector(
    values,
    displacement,
    velocity,
    f_ext,
    initial_mean,
    initial_std,
    window=200,
    ci_factor=1.96,
    displacement_threshold=-0.001
):
    values = np.asarray(values)
    N = len(values)

    lower_ci = np.zeros(N)
    # Use training statistics for initial window
    lower_ci[:window] = initial_mean - ci_factor * initial_std

    for i in range(window, N):
        w = values[i-window:i]
        mu = w.mean()
        std = w.std() if w.std() > 0 else initial_std
        lower_ci[i] = mu - ci_factor * std

    idxs = []
    armed = True

    for i in range(1, N):
        if not armed and velocity[i] > 0:
            armed = True

        if not armed:
            continue

        if (
            values[i] < lower_ci[i] and
            values[i-1] < lower_ci[i-1] and
            displacement[i] < displacement_threshold and
            velocity[i] < 0 and
            f_ext[i] < 0
        ):
            idxs.append(i)
            armed = False

    return idxs, lower_ci


def find_predicted_breakthrough(
    values,
    threshold,
    displacement,
    velocities,
    f_exts,
    displacement_threshold=-0.001
):
    predicted_idxs = []
    armed = True

    for i in range(1, len(values)):
        if not armed and velocities[i] > 0:
            armed = True

        if not armed:
            continue

        if (
            values[i] < threshold and
            values[i - 1] < threshold and
            displacement[i] < displacement_threshold and
            velocities[i] < 0 and
            f_exts[i] < 0
        ):
            predicted_idxs.append(i)
            armed = False

    return predicted_idxs

# =====================================================
# Plotting
# =====================================================
def plot_signal_with_displacement(
    t,
    signal,
    threshold_line,
    predicted_idxs,
    real_bp,
    displacement,
    title,
    ylabel,
    out_path
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    
    fig, (ax1, ax2) = plt.subplots(
        2, 1, sharex=True, figsize=(10, 6),
        gridspec_kw={"height_ratios": [3, 1]}
    )

    ax1.plot(t, signal, label=ylabel)
    ax1.plot(t, threshold_line, "r:", label="threshold / CI")
    if real_bp:
        ax1.axvline(real_bp, color="green", linestyle="--", label="real breakthrough")

    if predicted_idxs:
        ax1.scatter(
            predicted_idxs,
            signal[predicted_idxs],
            marker="x",
            color="black",
            label="predicted breakthrough"
        )

    ax1.set_ylabel(ylabel)
    ax1.legend()
    ax1.grid(True)

    ax2.plot(t, displacement)
    ax2.axhline(-0.001, color="gray", linestyle=":")
    ax2.set_ylabel("rel. disp [m]")
    ax2.set_xlabel("time index")
    ax2.grid(True)

    plt.suptitle(title)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()

# =====================================================
# Processing function for a dataset
# =====================================================
def process_dataset(dataset, dataset_name, is_train=True):
    from collections import defaultdict
    results = defaultdict(lambda: defaultdict(dict))
    
    print(f"\n{'='*50}")
    print(f"Processing {dataset_name.upper()} set")
    print(f"{'='*50}")
    
    for item in dataset:
        filepath = item['filepath']
        data = item['data']
        real_bp = item['bp_idx']
        participant = item['participant']
        run = item['run']

        base = os.path.splitext(os.path.basename(filepath))[0]
        t = np.arange(len(data))

        velocity = np.array([e["velocity_desired"] for e in data])
        f_ext = np.array([e["f_ext_desired"] for e in data])
        dt_f_ext = np.array([e["dt_Fext_desired"] for e in data])
        displacement = compute_displacement(data)

        subdir = "train" if is_train else "val"

        # ================= VELOCITY =================
        pred_v_th = find_predicted_breakthrough(
            velocity, velocity_th, displacement, velocity, f_ext
        )
        plot_signal_with_displacement(
            t, velocity, np.full_like(velocity, velocity_th),
            pred_v_th, real_bp, displacement,
            f"{base} – velocity (threshold) [{dataset_name}]",
            "velocity_desired",
            os.path.join(OUTPUT_DIR, subdir, "v_threshold", f"{base}_velocity_threshold.png")
        )

        second = pred_v_th[1] if len(pred_v_th) >= 2 else 0
        results[participant][run]["velocity_threshold"] = {
            "predicted_breakthrough": int(second),
            "real_breakthrough": real_bp,
            "dt": int(second - real_bp) if real_bp else None
        }

        pred_v_ci, ci_v = stateful_rolling_ci_detector(
            velocity, displacement, velocity, f_ext,
            train_velocity_mean, train_velocity_std
        )
        plot_signal_with_displacement(
            t, velocity, ci_v,
            pred_v_ci, real_bp, displacement,
            f"{base} – velocity (rolling CI) [{dataset_name}]",
            "velocity_desired",
            os.path.join(OUTPUT_DIR, subdir, "v_ci", f"{base}_velocity_rolling_ci.png")
        )

        second = pred_v_ci[1] if len(pred_v_ci) >= 2 else 0
        results[participant][run]["velocity_rolling_ci"] = {
            "predicted_breakthrough": int(second),
            "real_breakthrough": real_bp,
            "dt": int(second - real_bp) if real_bp else None if real_bp else None
        }

        # ================= F_EXT =================
        pred_f_th = find_predicted_breakthrough(
            f_ext, f_ext_th, displacement, velocity, f_ext
        )
        plot_signal_with_displacement(
            t, f_ext, np.full_like(f_ext, f_ext_th),
            pred_f_th, real_bp, displacement,
            f"{base} – f_ext (threshold) [{dataset_name}]",
            "f_ext_desired",
            os.path.join(OUTPUT_DIR, subdir, "f_ext_threshold", f"{base}_f_ext_threshold.png")
        )

        second = pred_f_th[1] if len(pred_f_th) >= 2 else 0
        results[participant][run]["f_ext_threshold"] = {
            "predicted_breakthrough": int(second),
            "real_breakthrough": real_bp, # can be None
            "dt": int(second - real_bp) if real_bp else None # handle cases with no real_bp (early trigger)
        }

        pred_f_ci, ci_f = stateful_rolling_ci_detector(
            f_ext, displacement, velocity, f_ext,
            train_f_ext_mean, train_f_ext_std
        )
        plot_signal_with_displacement(
            t, f_ext, ci_f,
            pred_f_ci, real_bp, displacement,
            f"{base} – f_ext (rolling CI) [{dataset_name}]",
            "f_ext_desired",
            os.path.join(OUTPUT_DIR, subdir, "f_ext_ci", f"{base}_f_ext_rolling_ci.png")
        )

        second = pred_f_ci[1] if len(pred_f_ci) >= 2 else 0
        results[participant][run]["f_ext_rolling_ci"] = {
            "predicted_breakthrough": int(second),
            "real_breakthrough": real_bp,
            "dt": int(second - real_bp) if real_bp else None
        }

        # ================= DT_FEXT =================
        pred_dt_th = find_predicted_breakthrough(
            dt_f_ext, dt_f_ext_th, displacement, velocity, f_ext
        )
        plot_signal_with_displacement(
            t, dt_f_ext, np.full_like(dt_f_ext, dt_f_ext_th),
            pred_dt_th, real_bp, displacement,
            f"{base} – dt_fext (threshold) [{dataset_name}]",
            "dt_Fext_desired",
            os.path.join(OUTPUT_DIR, subdir, "dt_f_ext_threshold", f"{base}_dt_fext_threshold.png")
        )

        second = pred_dt_th[1] if len(pred_dt_th) >= 2 else 0
        results[participant][run]["dt_fext_threshold"] = {
            "predicted_breakthrough": int(second),
            "real_breakthrough": real_bp,
            "dt": int(second - real_bp) if real_bp else None
        }

        pred_dt_ci, ci_dt = stateful_rolling_ci_detector(
            dt_f_ext, displacement, velocity, f_ext,
            train_dt_f_ext_mean, train_dt_f_ext_std
        )
        plot_signal_with_displacement(
            t, dt_f_ext, ci_dt,
            pred_dt_ci, real_bp, displacement,
            f"{base} – dt_fext (rolling CI) [{dataset_name}]",
            "dt_Fext_desired",
            os.path.join(OUTPUT_DIR, subdir, "dt_f_ext_ci", f"{base}_dt_fext_rolling_ci.png")
        )

        second = pred_dt_ci[1] if len(pred_dt_ci) >= 2 else 0
        results[participant][run]["dt_fext_rolling_ci"] = {
            "predicted_breakthrough": int(second),
            "real_breakthrough": real_bp,
            "dt": int(second - real_bp) if real_bp else None
        }
    
    return results

# =====================================================
# MAIN PROCESSING
# =====================================================
if __name__ == "__main__":
    
    # Process training set
    train_results = process_dataset(train_data, "train", is_train=True)
    
    # Process validation set
    val_results = process_dataset(val_data, "validation", is_train=False)
    
    # Save results
    with open(os.path.join(OUTPUT_DIR, "train_results.json"), "w") as f:
        json.dump(train_results, f, indent=2)
    
    with open(os.path.join(OUTPUT_DIR, "val_results.json"), "w") as f:
        json.dump(val_results, f, indent=2)
    
    # Save split information
    split_info = {
        "train_ids": sorted(train_ids),
        "val_ids": sorted(val_ids),
        "train_count": len(train_ids),
        "val_count": len(val_ids),
        "random_state": RANDOM_STATE
    }
    with open(os.path.join(OUTPUT_DIR, "split_info.json"), "w") as f:
        json.dump(split_info, f, indent=2)
    
    print(f"\n{'='*50}")
    print("COMPLETE")
    print(f"{'='*50}")
    print(f"Train results saved to: {OUTPUT_DIR}/train_results.json")
    print(f"Validation results saved to: {OUTPUT_DIR}/val_results.json")
    print(f"Split information saved to: {OUTPUT_DIR}/split_info.json")
    print(f"All plots saved in '{OUTPUT_DIR}/train/' and '{OUTPUT_DIR}/val/'")