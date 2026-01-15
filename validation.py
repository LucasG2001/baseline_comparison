import json
import glob
import os
import numpy as np
import matplotlib.pyplot as plt
import csv
from collections import defaultdict

# ---------- CONFIG ----------
DATA_DIR = "review_data/training_data_review_raw_v2/"
CV_OUTPUT_DIR = "review_data/cross_validation_results_user_study_train_user_study_test" # output of cross-validation
FINAL_OUTPUT_DIR = "review_data/validation_user_study_train_test"
DISPLACEMENT_THRESHOLD = -0.001  # -1 mm
RANDOM_STATE = 42
SUCCESS_WINDOW = 500  # 1 second = 1000 time steps
# If True, evaluate on a separate validation dataset (same format as training JSONs)
# and provided by `EXTERNAL_VALIDATION_DIR`. When False, evaluate on held-out test set
# from cross-validation (`test_set_info.json`).
USE_EXTERNAL_VALIDATION = True
EXTERNAL_VALIDATION_DIR = "training_data_raw/"
# If True, run and evaluate the rolling-CI algorithms (velocity_ci, f_ext_ci, dt_f_ext_ci).
# Set to False to skip CI algorithm evaluation/plots.
EVALUATE_CI = True
CSV_PATH = os.path.join(FINAL_OUTPUT_DIR, "test_results_summary_user_study.csv")
# ----------------------------

os.makedirs(FINAL_OUTPUT_DIR, exist_ok=True)

def parse_participant_run(filepath):
    parts = filepath.split(os.sep)
    participant = parts[-2] if len(parts) > 1 else "unknown"
    run = os.path.splitext(parts[-1])[0]
    return participant, run

# =====================================================
# Load best hyperparameters from CV
# =====================================================
print("Loading best hyperparameters from cross-validation...")
with open(os.path.join(CV_OUTPUT_DIR, "best_hyperparameters.json"), "r") as f:
    best_hyperparams = json.load(f)

with open(os.path.join(CV_OUTPUT_DIR, "test_set_info.json"), "r") as f:
    test_info = json.load(f)

with open(os.path.join(CV_OUTPUT_DIR, "cv_config.json"), "r") as f:
    cv_config = json.load(f)

if EVALUATE_CI:
    # Determine CI factors to evaluate: prefer cv_config['ci_factors'], fall back to single ci_factor or defaults
    if 'ci_factors' in cv_config and cv_config['ci_factors']:
        # Expecting list of dicts like {'level': 95, 'z': 1.96}
        ci_factors = cv_config['ci_factors']
    else:
        if 'ci_factor' in cv_config:
            ci_factors = [{'level': None, 'z': cv_config['ci_factor']}]
        else:
            ci_factors = [
                # {'level': 95, 'z': 1.96},
                # {'level': 98, 'z': 2.326},
                # {'level': 99, 'z': 2.576},
                {'level': 99.9, 'z': 3.291}
                ]
            
else:
    ci_factors = []
print("\nBest Hyperparameters:")
for method, params in best_hyperparams.items():
    if 'threshold' in method:
        print(f"  {method}: multiplier = {params['multiplier']:.1f}x, F1 = {params['f1_score']:.3f}")
    else:
        print(f"  {method}: window = {params['window']}, F1 = {params['f1_score']:.3f}")

# =====================================================
# Load data
# =====================================================
print("\nLoading data...")
json_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))
all_data = []

for filepath in json_files:
    with open(filepath, "r") as f:
        try:
            data = json.load(f)
        except json.decoder.JSONDecodeError as e:
            # Report file and snippet to help debugging, then skip
            f.seek(0)
            snippet = f.read(300)
            print(f"Warning: JSON decode error in '{filepath}': {e}. Skipping file. Snippet:\n{snippet[:300]}")
            continue
        except Exception as e:
            print(f"Warning: Could not read JSON file '{filepath}': {e}. Skipping file.")
            continue
    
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

# Split into train and test
test_ids = set(test_info['test_ids'])
train_data = [item for item in all_data if item['id'] not in test_ids]

# If external validation is requested, load those files and use as test_data
if USE_EXTERNAL_VALIDATION:
    ext_json_files = sorted(glob.glob(os.path.join(EXTERNAL_VALIDATION_DIR, "*.json")))
    ext_data = []
    for filepath in ext_json_files:
        with open(filepath, 'r') as f:
            try:
                data = json.load(f)
            except json.decoder.JSONDecodeError as e:
                f.seek(0)
                snippet = f.read(300)
                print(f"Warning: JSON decode error in external file '{filepath}': {e}. Skipping file. Snippet:\n{snippet[:300]}")
                continue
            except Exception as e:
                print(f"Warning: Could not read external JSON file '{filepath}': {e}. Skipping file.")
                continue
        if not data:
            continue
        participant, run = parse_participant_run(filepath)
        bp_idx = data[0].get("real_breakthrough_idx")
        ext_data.append({
            'filepath': filepath,
            'data': data,
            'bp_idx': bp_idx,
            'participant': participant,
            'run': run,
            'id': f"{participant}_{run}"
        })

    test_data = ext_data
    print(f"Train set: {len(train_data)} runs (from {DATA_DIR})")
    print(f"External validation set: {len(test_data)} runs (from {EXTERNAL_VALIDATION_DIR})")
else:
    test_data = [item for item in all_data if item['id'] in test_ids]
    print(f"Train set: {len(train_data)} runs")
    print(f"Test set: {len(test_data)} runs")

# =====================================================
# Compute thresholds and statistics from FULL train set
# =====================================================
print("\nComputing thresholds and statistics from full training set...")

bp_velocity = []
bp_f_ext = []
bp_dt_f_ext = []

for item in train_data:
    data = item['data']
    bp_idx = item['bp_idx']
    
    # Only use valid breakthroughs for threshold computation
    if bp_idx is None or bp_idx >= len(data):
        continue
    
    e = data[bp_idx]
    bp_velocity.append(e["velocity_desired"])
    bp_f_ext.append(e["f_ext_desired"])
    bp_dt_f_ext.append(e["dt_Fext_desired"])

if not bp_velocity:
    raise ValueError("No valid breakthroughs found in training data!")

base_velocity_th = min(bp_velocity)
base_f_ext_th = min(bp_f_ext)
base_dt_f_ext_th = min(bp_dt_f_ext)

print(f"Base thresholds:")
print(f"  velocity: {base_velocity_th:.6f}")
print(f"  f_ext: {base_f_ext_th:.6f}")
print(f"  dt_f_ext: {base_dt_f_ext_th:.6f}")

# Compute statistics for CI methods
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

train_stats = {
    'velocity': (train_velocity_mean, train_velocity_std),
    'f_ext': (train_f_ext_mean, train_f_ext_std),
    'dt_f_ext': (train_dt_f_ext_mean, train_dt_f_ext_std)
}

print(f"\nStatistics for CI methods:")
print(f"  velocity: mean={train_velocity_mean:.6f}, std={train_velocity_std:.6f}")
print(f"  f_ext: mean={train_f_ext_mean:.6f}, std={train_f_ext_std:.6f}")
print(f"  dt_f_ext: mean={train_dt_f_ext_mean:.6f}, std={train_dt_f_ext_std:.6f}")

# Apply best multipliers to get final thresholds
final_thresholds = {
    'velocity': base_velocity_th * best_hyperparams['velocity_threshold']['multiplier'],
    'f_ext': base_f_ext_th * best_hyperparams['f_ext_threshold']['multiplier'],
    'dt_f_ext': base_dt_f_ext_th * best_hyperparams['dt_f_ext_threshold']['multiplier']
}

print(f"\nFinal thresholds (with best multipliers):")
for signal, threshold in final_thresholds.items():
    mult = best_hyperparams[f'{signal}_threshold']['multiplier']
    print(f"  {signal}: {threshold:.6f} (base × {mult:.1f})")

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

def stateful_rolling_ci_detector(
    values,
    displacement,
    velocity,
    f_ext,
    initial_mean,
    initial_std,
    window=200,
    ci_factor=1.99,
    displacement_threshold=-0.001
):
    values = np.asarray(values)
    N = len(values)

    lower_ci = np.zeros(N)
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
    prediction_counter = 0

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
            armed = False
            prediction_counter += 1
            predicted_idxs.append(i)

    return predicted_idxs

def classify_prediction(pred_bp, real_bp, success_window=1000):
    """
    Classify a prediction as TP, FP, or FN
    
    Rules:
    - If pred_bp is None and real_bp is None: No detection needed, skip
    - If pred_bp is None and real_bp is not None: False Negative (missed)
    - If pred_bp is not None and real_bp is None: False Positive (early trigger)
    - If pred_bp < real_bp (dt < 0): False Positive (too early)
    - If pred_bp >= real_bp and dt <= success_window: True Positive (successful)
    - If pred_bp >= real_bp and dt > success_window: False Negative (too late)
    """
    if real_bp is None:
        if pred_bp is None:
            return 'skip', None  # No breakthrough in data, no prediction needed
        else:
            return 'fp', None  # Predicted breakthrough but none exists (early trigger)
    
    if pred_bp is None:
        return 'fn', None  # Missed the breakthrough
    
    dt = pred_bp - real_bp
    
    if dt < 0 and abs(dt) >= 0.066: # 2 frames of uncertainty
        return 'fp', dt  # Too early (before actual breakthrough)
    elif dt <= success_window:
        return 'tp', dt  # Successful detection within window
    else:
        return 'fn', dt  # Too late (outside success window)

# =====================================================
# Plotting
# =====================================================
def plot_signal_with_displacement(
    t,
    velocity,
    f_ext,
    threshold_line,
    predicted_idxs,
    real_bp,
    displacement,
    title,
    out_path,
    trigger_idx=None,
    classification=None,
    primary="velocity",
    force_label="f_ext_desired"
):
    """Plot three stacked subplots: velocity, f_ext, displacement.

    - `primary` determines which subplot the `threshold_line` and prediction markers apply to:
      - 'velocity' -> plot threshold on velocity subplot
      - 'f_ext' or 'dt_f_ext' -> plot threshold on f_ext subplot
    """
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    fig, (ax_vel, ax_fext, ax_disp) = plt.subplots(
        3, 1, sharex=True, figsize=(10, 7),
        gridspec_kw={"height_ratios": [3, 2, 1]}
    )

    # Velocity (top)
    if velocity is not None:
        ax_vel.plot(t, velocity, label="velocity_desired", alpha=0.7)
    # F_ext (middle)
    if f_ext is not None:
        ax_fext.plot(t, f_ext, label=force_label, alpha=0.8)

    # Decide where to draw threshold & predicted markers
    primary_lower = (primary or "").lower()
    if primary_lower.startswith("velocity"):
        target_ax = ax_vel
    else:
        target_ax = ax_fext

    # Plot threshold line on the appropriate axis (if provided)
    if threshold_line is not None:
        try:
            target_ax.plot(t, threshold_line, "r:", label="threshold / CI", linewidth=2)
        except Exception:
            # threshold_line might be scalar or NaNs; try horizontal line
            try:
                val = float(np.nanmean(threshold_line))
                target_ax.axhline(val, color="r", linestyle=":" , label="threshold / CI", linewidth=2)
            except Exception:
                pass

    # Real breakthrough vertical line and success window
    if real_bp is not None:
        for ax in (ax_vel, ax_fext, ax_disp):
            ax.axvline(real_bp, color="green", linestyle="--", linewidth=2)
        # success window drawn on top velocity axis for emphasis
        ax_vel.axvspan(real_bp, real_bp + SUCCESS_WINDOW, alpha=0.1, color='green', label='success window')

    # Trigger index vertical line across all axes
    if trigger_idx is not None:
        for ax in (ax_vel, ax_fext, ax_disp):
            ax.axvline(trigger_idx, color="orange", linestyle='-.', linewidth=2)

    # Displacement (bottom)
    ax_disp.plot(t, displacement)
    ax_disp.axhline(DISPLACEMENT_THRESHOLD, color="gray", linestyle=":", label=f"threshold ({DISPLACEMENT_THRESHOLD}m)")

    # Predicted indices markers on the primary axis
    if predicted_idxs:
        target_ax.scatter(
            predicted_idxs,
            (velocity if target_ax is ax_vel else f_ext)[predicted_idxs],
            marker="x",
            color="black",
            s=100,
            label="predicted breakthrough",
            zorder=5
        )

    # Annotate trigger on velocity axis if present
    if trigger_idx is not None and trigger_idx < len(t):
        try:
            trig_y = velocity[trigger_idx] if velocity is not None else None
        except Exception:
            trig_y = None
        if trig_y is not None:
            ax_vel.annotate(f'Trigger\n@t={trigger_idx}', xy=(trigger_idx, trig_y), xytext=(10, -30),
                             textcoords='offset points', color='orange', fontsize=9,
                             bbox=dict(boxstyle="round,pad=0.3", facecolor='orange', alpha=0.15),
                             arrowprops=dict(arrowstyle='->', color='orange', alpha=0.6))

    ax_vel.set_ylabel("velocity_desired")
    ax_vel.legend()
    ax_vel.grid(True, alpha=0.3)

    ax_fext.set_ylabel(force_label)
    ax_fext.legend()
    ax_fext.grid(True, alpha=0.3)

    ax_disp.set_ylabel("rel. disp [m]")
    ax_disp.set_xlabel("time index")
    ax_disp.legend()
    ax_disp.grid(True, alpha=0.3)
    # Add classification to title if provided
    if classification:
        title = f"{title} [{classification.upper()}]"
    
    plt.suptitle(title, fontsize=12)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

# =====================================================
# Evaluate on test set
# =====================================================
print(f"\n{'='*60}")
print("Evaluating on Test Set with Best Hyperparameters")
print(f"{'='*60}")

test_results = defaultdict(lambda: defaultdict(dict))

# Storage for computing overall metrics
method_predictions = defaultdict(lambda: {
    'tp_dts': [],
    'n_fp': 0,
    'n_fn': 0,
    'n_tn': 0
})

for item in test_data:
    filepath = item['filepath']
    data = item['data']
    real_bp = item['bp_idx']
    participant = item['participant']
    run = item['run']
    
    # Check if real_bp is valid
    if real_bp is not None and real_bp >= len(data):
        real_bp = None

    base = os.path.splitext(os.path.basename(filepath))[0]
    t = np.arange(len(data))

    velocity = np.array([e["velocity_desired"] for e in data])
    f_ext = np.array([e["f_ext_desired"] for e in data])
    dt_f_ext = np.array([e["dt_Fext_desired"] for e in data])
    displacement = compute_displacement(data)
    # determine trigger index (first time entry['trigger'] == 1)
    trigger_indices = [i for i, e in enumerate(data) if e.get('trigger', 0) == 1]
    trigger_idx = trigger_indices[0] if len(trigger_indices) > 0 else None

    # ================= GAUSS (use first trigger==1 as prediction) =================
    pred_bp = int(trigger_idx) if trigger_idx is not None else None
    classification, dt = classify_prediction(pred_bp, real_bp, SUCCESS_WINDOW)

    test_results[participant][run]["Gauss"] = {
        "predicted_breakthrough": int(pred_bp) if pred_bp is not None else None,
        "real_breakthrough": int(real_bp) if real_bp is not None else None,
        "dt": int(dt) if dt is not None else None,
        "classification": classification
    }

    if classification == 'tp':
        method_predictions['Gauss']['tp_dts'].append(dt)
    elif classification == 'fp':
        method_predictions['Gauss']['n_fp'] += 1
    elif classification == 'fn':
        method_predictions['Gauss']['n_fn'] += 1
    elif classification == 'tn':
        method_predictions['Gauss']['n_tn'] += 1

    # ================= GAUSS PLOTTING =================
    # Save a dedicated plot for the Gauss method (velocity as primary signal)
    gauss_pred_list = [int(pred_bp)] if pred_bp is not None else []
    try:
        plot_signal_with_displacement(
            t,
            velocity,
            f_ext,
            np.full_like(velocity, np.nan),
            gauss_pred_list,
            real_bp,
            displacement,
            f"{base} – Gauss (trigger)",
            os.path.join(FINAL_OUTPUT_DIR, "Gauss", f"{base}_Gauss.png"),
            trigger_idx,
            classification,
            primary="velocity",
            force_label="f_ext_desired"
        )
    except Exception:
        # Don't fail the whole evaluation if plotting for one run fails
        pass

    # ================= VELOCITY THRESHOLD =================
    pred_v_th = find_predicted_breakthrough(
        velocity, final_thresholds['velocity'], displacement, velocity, f_ext
    )
    pred_bp = pred_v_th[1] if len(pred_v_th) >= 2 else (pred_v_th[0] if len(pred_v_th) > 0 else None)
    if USE_EXTERNAL_VALIDATION and pred_bp and real_bp: # WE NEED to correct that v_des would not be coming up again if no trigger
        if pred_v_th[0] > real_bp:
            pred_bp = None

    classification, dt = classify_prediction(pred_bp, real_bp, SUCCESS_WINDOW)
    
    plot_signal_with_displacement(
        t,
        velocity,
        f_ext,
        np.full_like(velocity, final_thresholds['velocity']),
        pred_v_th,
        real_bp,
        displacement,
        f"{base} – velocity (threshold, mult={best_hyperparams['velocity_threshold']['multiplier']:.1f})",
        os.path.join(FINAL_OUTPUT_DIR, "v_threshold", f"{base}_velocity_threshold.png"),
        trigger_idx,
        classification,
        primary="velocity",
        force_label="f_ext_desired"
    )

    test_results[participant][run]["velocity_threshold"] = {
        "predicted_breakthrough": int(pred_bp) if pred_bp is not None else None,
        "real_breakthrough": int(real_bp) if real_bp is not None else None,
        "dt": int(dt) if dt is not None else None,
        "classification": classification
    }
    
    if classification == 'tp':
        method_predictions['velocity_threshold']['tp_dts'].append(dt)
    elif classification == 'fp':
        method_predictions['velocity_threshold']['n_fp'] += 1
    elif classification == 'fn':
        method_predictions['velocity_threshold']['n_fn'] += 1
    elif classification == 'tn':
        method_predictions['velocity_threshold']['n_tn'] += 1

    # ================= VELOCITY CI (evaluate all CI factors) =================
    window_v = best_hyperparams['velocity_ci']['window']
    if EVALUATE_CI:
        for ci in ci_factors:
            # support either dict {'level','z'} or tuple/list [level,z]
            if isinstance(ci, dict):
                ci_level = ci.get('level')
                ci_z = ci.get('z')
            else:
                ci_level, ci_z = ci

            method_key = f"velocity_ci_w{window_v}_ci{ci_level if ci_level is not None else str(ci_z)}"
            pred_v_ci, ci_v = stateful_rolling_ci_detector(
                velocity, displacement, velocity, f_ext,
                train_stats['velocity'][0], train_stats['velocity'][1],
                window=window_v, ci_factor=ci_z
            )
            pred_bp = pred_v_ci[1] if len(pred_v_ci) >= 2 else None
            if USE_EXTERNAL_VALIDATION and pred_bp and real_bp: # WE NEED to correct that v_des would not be coming up again if no trigger
                if pred_v_ci[0] > real_bp:
                    pred_bp = None
            classification, dt = classify_prediction(pred_bp, real_bp, SUCCESS_WINDOW)

            plot_signal_with_displacement(
                t,
                velocity,
                f_ext,
                ci_v,
                pred_v_ci,
                real_bp,
                displacement,
                f"{base} – velocity (rolling CI, w={window_v}, ci={ci_level})",
                os.path.join(FINAL_OUTPUT_DIR, f"v_ci_ci{ci_level}", f"{base}_velocity_ci_ci{ci_level}.png"),
                trigger_idx,
                classification,
                primary="velocity",
                force_label="f_ext_desired"
            )

            test_results[participant][run][method_key] = {
                "predicted_breakthrough": int(pred_bp) if pred_bp is not None else None,
                "real_breakthrough": int(real_bp) if real_bp is not None else None,
                "dt": int(dt) if dt is not None else None,
                "classification": classification
            }

            if classification == 'tp':
                method_predictions[method_key]['tp_dts'].append(dt)
            elif classification == 'fp':
                method_predictions[method_key]['n_fp'] += 1
            elif classification == 'fn':
                method_predictions[method_key]['n_fn'] += 1
            elif classification == 'tn':
                method_predictions[method_key]['n_tn'] += 1

    # ================= F_EXT THRESHOLD =================
    pred_f_th = find_predicted_breakthrough(
        f_ext, final_thresholds['f_ext'], displacement, velocity, f_ext
    )
    pred_bp = pred_f_th[1] if len(pred_f_th) >= 2 else None
    if USE_EXTERNAL_VALIDATION and pred_bp and real_bp: # WE NEED to correct that v_des would not be coming up again if no trigger
        if pred_f_th[0] > real_bp:
            pred_bp = None
            
    classification, dt = classify_prediction(pred_bp, real_bp, SUCCESS_WINDOW)
    
    plot_signal_with_displacement(
        t,
        velocity,
        f_ext,
        np.full_like(f_ext, final_thresholds['f_ext']),
        pred_f_th,
        real_bp,
        displacement,
        f"{base} – f_ext (threshold, mult={best_hyperparams['f_ext_threshold']['multiplier']:.1f})",
        os.path.join(FINAL_OUTPUT_DIR, "f_ext_threshold", f"{base}_f_ext_threshold.png"),
        trigger_idx,
        classification,
        primary="f_ext",
        force_label="f_ext_desired"
    )

    test_results[participant][run]["f_ext_threshold"] = {
        "predicted_breakthrough": int(pred_bp) if pred_bp is not None else None,
        "real_breakthrough": int(real_bp) if real_bp is not None else None,
        "dt": int(dt) if dt is not None else None,
        "classification": classification
    }
    
    if classification == 'tp':
        method_predictions['f_ext_threshold']['tp_dts'].append(dt)
    elif classification == 'fp':
        method_predictions['f_ext_threshold']['n_fp'] += 1
    elif classification == 'fn':
        method_predictions['f_ext_threshold']['n_fn'] += 1
    elif classification == 'tn':
        method_predictions['f_ext_threshold']['n_tn'] += 1

    # ================= F_EXT CI (evaluate all CI factors) =================
    window_f = best_hyperparams['f_ext_ci']['window']
    if EVALUATE_CI:
        for ci in ci_factors:
            if isinstance(ci, dict):
                ci_level = ci.get('level')
                ci_z = ci.get('z')
            else:
                ci_level, ci_z = ci

            method_key = f"f_ext_ci_w{window_f}_ci{ci_level if ci_level is not None else str(ci_z)}"
            pred_f_ci, ci_f = stateful_rolling_ci_detector(
                f_ext, displacement, velocity, f_ext,
                train_stats['f_ext'][0], train_stats['f_ext'][1],
                window=window_f, ci_factor=ci_z
            )
            pred_bp = pred_f_ci[1] if len(pred_f_ci) >= 2 else (pred_f_ci[0] if len(pred_f_ci) > 0 else None)
            if USE_EXTERNAL_VALIDATION and pred_bp and real_bp: # WE NEED to correct that v_des would not be coming up again if no trigger
                if pred_f_ci[0] > real_bp:
                    pred_bp = None
            classification, dt = classify_prediction(pred_bp, real_bp, SUCCESS_WINDOW)

            plot_signal_with_displacement(
                t,
                velocity,
                f_ext,
                ci_f,
                pred_f_ci,
                real_bp,
                displacement,
                f"{base} – f_ext (rolling CI, w={window_f}, ci={ci_level})",
                os.path.join(FINAL_OUTPUT_DIR, f"f_ext_ci_ci{ci_level}", f"{base}_f_ext_ci_ci{ci_level}.png"),
                trigger_idx,
                classification,
                primary="f_ext",
                force_label="f_ext_desired"
            )

            test_results[participant][run][method_key] = {
                "predicted_breakthrough": int(pred_bp) if pred_bp is not None else None,
                "real_breakthrough": int(real_bp) if real_bp is not None else None,
                "dt": int(dt) if dt is not None else None,
                "classification": classification
            }

            if classification == 'tp':
                method_predictions[method_key]['tp_dts'].append(dt)
            elif classification == 'fp':
                method_predictions[method_key]['n_fp'] += 1
            elif classification == 'fn':
                method_predictions[method_key]['n_fn'] += 1
            elif classification == 'tn':
                method_predictions[method_key]['n_tn'] += 1

    # ================= DT_FEXT THRESHOLD =================
    pred_dt_th = find_predicted_breakthrough(
        dt_f_ext, final_thresholds['dt_f_ext'], displacement, velocity, f_ext
    )
    pred_bp = pred_dt_th[1] if len(pred_dt_th) >= 2 else (pred_dt_th[0] if len(pred_dt_th) > 0 else None)
    if USE_EXTERNAL_VALIDATION and pred_bp and real_bp: # WE NEED to correct that v_des would not be coming up again if no trigger
            if pred_dt_th[0] > real_bp:
                pred_bp = None
    classification, dt = classify_prediction(pred_bp, real_bp, SUCCESS_WINDOW)
    
    plot_signal_with_displacement(
        t,
        velocity,
        f_ext,
        np.full_like(dt_f_ext, final_thresholds['dt_f_ext']),
        pred_dt_th,
        real_bp,
        displacement,
        f"{base} – dt_fext (threshold, mult={best_hyperparams['dt_f_ext_threshold']['multiplier']:.1f})",
        os.path.join(FINAL_OUTPUT_DIR, "dt_f_ext_threshold", f"{base}_dt_fext_threshold.png"),
        trigger_idx,
        classification,
        primary="dt_f_ext",
        force_label="f_ext_desired"
    )

    test_results[participant][run]["dt_fext_threshold"] = {
        "predicted_breakthrough": int(pred_bp) if pred_bp is not None else None,
        "real_breakthrough": int(real_bp) if real_bp is not None else None,
        "dt": int(dt) if dt is not None else None,
        "classification": classification
    }
    
    if classification == 'tp':
        method_predictions['dt_fext_threshold']['tp_dts'].append(dt)
    elif classification == 'fp':
        method_predictions['dt_fext_threshold']['n_fp'] += 1
    elif classification == 'fn':
        method_predictions['dt_fext_threshold']['n_fn'] += 1
    elif classification == 'tn':
        method_predictions['dt_fext_threshold']['n_tn'] += 1

    # ================= DT_FEXT CI (evaluate all CI factors) =================
    window_dt = best_hyperparams['dt_f_ext_ci']['window']
    if EVALUATE_CI:
        for ci in ci_factors:
            if isinstance(ci, dict):
                ci_level = ci.get('level')
                ci_z = ci.get('z')
            else:
                ci_level, ci_z = ci

            method_key = f"dt_fext_ci_w{window_dt}_ci{ci_level if ci_level is not None else str(ci_z)}"
            pred_dt_ci, ci_dt = stateful_rolling_ci_detector(
                dt_f_ext, displacement, velocity, f_ext,
                train_stats['dt_f_ext'][0], train_stats['dt_f_ext'][1],
                window=window_dt, ci_factor=ci_z
            )
            pred_bp = pred_dt_ci[1] if len(pred_dt_ci) >= 2 else (pred_dt_ci[0] if len(pred_dt_ci) > 0 else None)
            if USE_EXTERNAL_VALIDATION and pred_bp and real_bp: # WE NEED to correct that v_des would not be coming up again if no trigger
                if pred_dt_ci[0] > real_bp:
                    pred_bp = None
            classification, dt = classify_prediction(pred_bp, real_bp, SUCCESS_WINDOW)

            plot_signal_with_displacement(
                t,
                velocity,
                f_ext,
                ci_dt,
                pred_dt_ci,
                real_bp,
                displacement,
                f"{base} – dt_fext (rolling CI, w={window_dt}, ci={ci_level})",
                os.path.join(FINAL_OUTPUT_DIR, f"dt_f_ext_ci_ci{ci_level}", f"{base}_dt_fext_ci_ci{ci_level}.png"),
                trigger_idx,
                classification,
                primary="dt_f_ext",
                force_label="f_ext_desired"
            )

            test_results[participant][run][method_key] = {
                "predicted_breakthrough": int(pred_bp) if pred_bp is not None else None,
                "real_breakthrough": int(real_bp) if real_bp is not None else None,
                "dt": int(dt) if dt is not None else None,
                "classification": classification
            }

            if classification == 'tp':
                method_predictions[method_key]['tp_dts'].append(dt)
            elif classification == 'fp':
                method_predictions[method_key]['n_fp'] += 1
            elif classification == 'fn':
                method_predictions[method_key]['n_fn'] += 1
            elif classification == 'tn':
                method_predictions[method_key]['n_tn'] += 1

# =====================================================
# Compute Summary Statistics
# =====================================================
print(f"\n{'='*60}")
print("Test Set Performance Summary")
print(f"{'='*60}")

summary = {}
for method, preds in method_predictions.items():
    n_tp = len(preds['tp_dts'])
    n_fp = preds['n_fp']
    n_fn = preds['n_fn']
    n_tn = preds['n_tn']
    n_total = len(test_data)
    
    precision = n_tp / (n_tp + n_fp) if (n_tp + n_fp) > 0 else 0.0
    recall = n_tp / (n_tp + n_fn) if (n_tp + n_fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (n_tp + n_tn) / n_total if n_total > 0 else 0.0
    
    # Rates: fraction of total test runs
    tp_rate = n_tp / n_total if n_total > 0 else 0.0
    fp_rate = n_fp / n_total if n_total > 0 else 0.0
    fn_rate = n_fn / n_total if n_total > 0 else 0.0
    tn_rate = n_tn / n_total if n_total > 0 else 0.0

    summary[method] = {
        'n_tp': n_tp,
        'n_fp': n_fp,
        'n_fn': n_fn,
        'n_tn': n_tn,
        'n_total': n_total,
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'accuracy': accuracy,
        'tp_rate': tp_rate,
        'fp_rate': fp_rate,
        'fn_rate': fn_rate,
        'tn_rate': tn_rate
    }
    
    if preds['tp_dts']:
        tp_dts = preds['tp_dts']
        abs_dts = [abs(dt) for dt in tp_dts]
        summary[method].update({
            'mean_dt': float(np.mean(tp_dts)),
            'std_dt': float(np.std(tp_dts)),
            'median_dt': float(np.median(tp_dts)),
            'mean_abs_dt': float(np.mean(abs_dts)),
            'std_abs_dt': float(np.std(abs_dts)),
            'median_abs_dt': float(np.median(abs_dts)),
            'min_dt': float(np.min(tp_dts)),
            'max_dt': float(np.max(tp_dts))
        })
    else:
        summary[method].update({
            'mean_dt': None,
            'std_dt': None,
            'median_dt': None,
            'mean_abs_dt': None,
            'std_abs_dt': None,
            'median_abs_dt': None,
            'min_dt': None,
            'max_dt': None
        })
    
    print(f"\n{method.upper()}:")
    print(f"  TP: {n_tp}, FP: {n_fp}, FN: {n_fn}, TN: {n_tn}")
    print(f"  Precision: {precision:.3f}")
    print(f"  Recall: {recall:.3f}")
    print(f"  F1 Score: {f1_score:.3f}")
    print(f"  Accuracy: {accuracy:.3f}")
    if preds['tp_dts']:
        print(f"  Mean dt: {summary[method]['mean_dt']:.2f} ± {summary[method]['std_dt']:.2f}")
        print(f"  Mean |dt|: {summary[method]['mean_abs_dt']:.2f} ± {summary[method]['std_abs_dt']:.2f}")
        print(f"  Median |dt|: {summary[method]['median_abs_dt']:.2f}")
        print(f"  Range: [{summary[method]['min_dt']:.0f}, {summary[method]['max_dt']:.0f}]")

# =====================================================
# Save Results
# =====================================================
with open(os.path.join(FINAL_OUTPUT_DIR, "test_results_detailed.json"), "w") as f:
    json.dump(test_results, f, indent=2)

with open(os.path.join(FINAL_OUTPUT_DIR, "test_results_summary.json"), "w") as f:
    json.dump(summary, f, indent=2)

# Save configuration
final_config = {
    'base_thresholds': {
        'velocity': base_velocity_th,
        'f_ext': base_f_ext_th,
        'dt_f_ext': base_dt_f_ext_th
    },
    'final_thresholds': final_thresholds,
    'best_hyperparameters': best_hyperparams,
    'train_stats': {
        'velocity': {'mean': train_velocity_mean, 'std': train_velocity_std},
        'f_ext': {'mean': train_f_ext_mean, 'std': train_f_ext_std},
        'dt_f_ext': {'mean': train_dt_f_ext_mean, 'std': train_dt_f_ext_std}
    },
    'ci_factors': ci_factors,
    'use_external_validation': USE_EXTERNAL_VALIDATION,
    'external_validation_dir': EXTERNAL_VALIDATION_DIR,
    'displacement_threshold': DISPLACEMENT_THRESHOLD,
    'success_window': SUCCESS_WINDOW,
    'n_train': len(train_data),
    'n_test': len(test_data)
}

with open(os.path.join(FINAL_OUTPUT_DIR, "final_config.json"), "w") as f:
    json.dump(final_config, f, indent=2)

print(f"\n{'='*60}")
print("Final Validation Complete!")
print(f"{'='*60}")

# Nicely formatted summary table
print("\nSummary table (rows: method)\n")
cols = [
    "method", "f1", "accuracy", "precision", "recall",
    "tp_rate", "fp_rate", "fn_rate", "tn_rate",
    "median_dt", "mean_dt", "std_dt"
]
col_widths = {
    'method': 40,
    'f1': 8,
    'accuracy': 12,
    'precision': 10,
    'recall': 10,
    'tp_rate': 8,
    'fp_rate': 8,
    'fn_rate': 8,
    'tn_rate': 8,
    'median_dt': 10,
    'mean_dt': 10,
    'std_dt': 8
}

# Header
header = (
    f"{cols[0]:<{col_widths['method']}}"
    f"{cols[1]:>{col_widths['f1']}}"
    f"{cols[2]:>{col_widths['accuracy']}}"
    f"{cols[3]:>{col_widths['precision']}}"
    f"{cols[4]:>{col_widths['recall']}}"
    f"{cols[5]:>{col_widths['tp_rate']}}"
    f"{cols[6]:>{col_widths['fp_rate']}}"
    f"{cols[7]:>{col_widths['fn_rate']}}"
    f"{cols[8]:>{col_widths['tn_rate']}}"
    f"{cols[9]:>{col_widths['median_dt']}}"
    f"{cols[10]:>{col_widths['mean_dt']}}"
    f"{cols[11]:>{col_widths['std_dt']}}"
)
sep = '-' * (sum(col_widths.values()))
print(header)
print(sep)

for method in sorted(summary.keys()):
    s = summary[method]
    def fmt(x, fmt_num="{:.3f}"):
        return fmt_num.format(x) if x is not None else "-"

    row = (
        f"{method:<{col_widths['method']}}"
        f"{fmt(s.get('f1_score', None), '{:.3f}') :>{col_widths['f1']}}"
        f"{fmt(s.get('accuracy', None), '{:.3f}') :>{col_widths['accuracy']}}"
        f"{fmt(s.get('precision', None), '{:.3f}') :>{col_widths['precision']}}"
        f"{fmt(s.get('recall', None), '{:.3f}') :>{col_widths['recall']}}"
        f"{fmt(s.get('tp_rate', None), '{:.3f}') :>{col_widths['tp_rate']}}"
        f"{fmt(s.get('fp_rate', None), '{:.3f}') :>{col_widths['fp_rate']}}"
        f"{fmt(s.get('fn_rate', None), '{:.3f}') :>{col_widths['fn_rate']}}"
        f"{fmt(s.get('tn_rate', None), '{:.3f}') :>{col_widths['tn_rate']}}"
        f"{fmt(s.get('median_dt', None), '{:.2f}') :>{col_widths['median_dt']}}"
        f"{fmt(s.get('mean_dt', None), '{:.2f}') :>{col_widths['mean_dt']}}"
        f"{fmt(s.get('std_dt', None), '{:.2f}') :>{col_widths['std_dt']}}"
    )
    # Print Gauss row in bold for emphasis
    if method == 'Gauss':
        try:
            # ANSI bold
            print(f"\033[1m{row}\033[0m")
        except Exception:
            print(row)
    else:
        print(row)
    
# Write summary table to CSV
csv_path = CSV_PATH
with open(csv_path, 'w', newline='') as csvfile:
    writer = csv.writer(csvfile)
    writer.writerow(cols)
    for method in sorted(summary.keys()):
        s = summary[method]
        row_vals = [
            method,
            s.get('f1_score'),
            s.get('accuracy'),
            s.get('precision'),
            s.get('recall'),
            s.get('tp_rate'),
            s.get('fp_rate'),
            s.get('fn_rate'),
            s.get('tn_rate'),
            s.get('median_dt'),
            s.get('mean_dt'),
            s.get('std_dt')
        ]
        writer.writerow(row_vals)

print(f"\nSaved summary table CSV to: {csv_path}")
print(f"Results saved to: {FINAL_OUTPUT_DIR}/")
print(f"  - test_results_detailed.json: Per-run results with classifications")
print(f"  - test_results_summary.json: Summary statistics with TP/FP/FN")
print(f"  - final_config.json: Configuration and hyperparameters")
print(f"  - Plots saved in subdirectories (with classification labels)")