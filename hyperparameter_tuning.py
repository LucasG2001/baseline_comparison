import json
import glob
import os
import numpy as np
from sklearn.model_selection import train_test_split, KFold
from collections import defaultdict
import itertools
import re

# ---------- CONFIG ----------
DATA_DIR = "review_data/training_data_review_raw_v2/"
OUTPUT_DIR = "review_data/cross_validation_results_user_study_train_user_study_test"
DISPLACEMENT_THRESHOLD = -0.001  # -1 mm
TRAIN_RATIO = 0.5
RANDOM_STATE = 42
K_FOLDS = 5
SUCCESS_WINDOW = 500  # 1 second = 1000 time steps (assuming 1kHz sampling)
TUNE_ON_USER_STUDY_DATA = True  # If True, use older data for tuning

# Hyperparameter grids
THRESHOLD_MULTIPLIERS = [0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4]  # -20%, -10%, nominal, +10%, +20%
CI_WINDOWS = [400, 600, 800, 1000]  # in time steps
# CI factors (z-scores) for common confidence levels: 95, 98, 99, 99.9%
CI_FACTORS = [
    #(95, 1.96),
    #(98, 2.326),
    (99, 2.576),
    (99.9, 3.291)
]
# ----------------------------

os.makedirs(OUTPUT_DIR, exist_ok=True)

def parse_participant_run(filepath):
    parts = filepath.split(os.sep)
    participant = parts[-2] if len(parts) > 1 else "unknown"
    run = os.path.splitext(parts[-1])[0]
    return participant, run

# =====================================================
# Load and organize data
# =====================================================
print("Loading data...")
json_files = sorted(glob.glob(os.path.join(DATA_DIR, "*.json")))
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
# Train/Test Split (hold out test set)
# =====================================================
ids = [item['id'] for item in all_data]
train_val_ids, test_ids = train_test_split(
    ids, 
    train_size=TRAIN_RATIO, 
    random_state=RANDOM_STATE,
    shuffle=True
)

train_val_data = [item for item in all_data if item['id'] in train_val_ids]
test_data = [item for item in all_data if item['id'] in test_ids]

print(f"\nTrain+Val set: {len(train_val_data)} runs (for CV)")
print(f"Test set: {len(test_data)} runs (held out)")

# Save test set info for later
test_info = {
    "test_ids": sorted(test_ids),
    "test_count": len(test_ids)
}
with open(os.path.join(OUTPUT_DIR, "test_set_info.json"), "w") as f:
    json.dump(test_info, f, indent=2)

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

def extract_features(data_list):
    """Extract velocity, f_ext, dt_f_ext from data list"""
    all_velocity = []
    all_f_ext = []
    all_dt_f_ext = []
    
    for item in data_list:
        data = item['data']
        all_velocity.extend([e["velocity_desired"] for e in data])
        all_f_ext.extend([e["f_ext_desired"] for e in data])
        all_dt_f_ext.extend([e["dt_Fext_desired"] for e in data])
    
    return all_velocity, all_f_ext, all_dt_f_ext

def compute_base_thresholds(train_data):
    """Compute base thresholds from breakthrough points - only use valid breakthroughs"""
    bp_velocity = []
    bp_f_ext = []
    bp_dt_f_ext = []
    
    for item in train_data:
        data = item['data']
        bp_idx = item['bp_idx']
        
        # Skip if no breakthrough or invalid
        if bp_idx is None or bp_idx >= len(data):
            continue
        
        e = data[bp_idx]
        bp_velocity.append(e["velocity_desired"])
        bp_f_ext.append(e["f_ext_desired"])
        bp_dt_f_ext.append(e["dt_Fext_desired"])
    
    if not bp_velocity:
        raise ValueError("No valid breakthroughs found in training data!")
    
    return min(bp_velocity), min(bp_f_ext), min(bp_dt_f_ext)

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

    return idxs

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

# =====================================================
# Evaluation metrics with proper TP/FP/FN handling
# =====================================================
def classify_prediction(pred_bp, real_bp, success_window=1000):
    """
    Classify a prediction as TP, FP, FN, or TN
    
    Rules:
    - If pred_bp is None and real_bp is None: True Negative (correctly no detection)
    - If pred_bp is None and real_bp is not None: False Negative (missed)
    - If pred_bp is not None and real_bp is None: False Positive (early trigger)
    - If pred_bp < real_bp (dt < 0): False Positive (too early)
    - If pred_bp >= real_bp and dt <= success_window: True Positive (successful)
    - If pred_bp >= real_bp and dt > success_window: False Negative (too late)
    """
    if real_bp is None:
        if pred_bp is None:
            return 'tn'  # True Negative: No breakthrough and correctly no detection
        else:
            return 'fp'  # False Positive: Predicted breakthrough but none exists (early trigger)
    
    if pred_bp is None:
        return 'fn'  # False Negative: Missed the breakthrough
    
    dt = pred_bp - real_bp
    
    if dt < 0:
        return 'fp'  # False Positive: Too early (before actual breakthrough)
    elif dt <= success_window:
        return 'tp'  # True Positive: Successful detection within window
    else:
        return 'fn'  # False Negative: Too late (outside success window)

def evaluate_predictions(dataset, method_func, **method_params):
    """Evaluate a detection method on a dataset with proper TP/FP/FN/TN classification"""
    
    tp_list = []  # True positives (dt values)
    fp_count = 0  # False positives
    fn_count = 0  # False negatives
    tn_count = 0  # True negatives
    
    for item in dataset:
        data = item['data']
        real_bp = item['bp_idx']
        
        # Check if real_bp is valid
        if real_bp is not None and real_bp >= len(data):
            real_bp = None
        
        velocity = np.array([e["velocity_desired"] for e in data])
        f_ext = np.array([e["f_ext_desired"] for e in data])
        dt_f_ext = np.array([e["dt_Fext_desired"] for e in data])
        displacement = compute_displacement(data)
        
        # Get predictions
        pred_idxs = method_func(
            velocity=velocity,
            f_ext=f_ext,
            dt_f_ext=dt_f_ext,
            displacement=displacement,
            **method_params
        )
        
        # Take second prediction if available (first is often false positive)
        pred_bp = pred_idxs[1] if len(pred_idxs) >= 2 else (pred_idxs[0] if len(pred_idxs) > 0 else None)
        if TUNE_ON_USER_STUDY_DATA and  pred_bp and real_bp:
            if pred_idxs[0] > real_bp: # this would be a false negative without our trigger
                pred_bp = None
        
        # Classify prediction
        classification = classify_prediction(pred_bp, real_bp, SUCCESS_WINDOW)
        
        if classification == 'tn':
            tn_count += 1
        elif classification == 'tp':
            dt = pred_bp - real_bp
            tp_list.append(dt)
        elif classification == 'fp':
            fp_count += 1
        elif classification == 'fn':
            fn_count += 1
    
    # Calculate metrics
    n_tp = len(tp_list)
    
    precision = n_tp / (n_tp + fp_count) if (n_tp + fp_count) > 0 else 0.0
    recall = n_tp / (n_tp + fn_count) if (n_tp + fn_count) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    accuracy = (n_tp + tn_count) / len(dataset) if len(dataset) > 0 else 0.0
    
    metrics = {
        'n_tp': n_tp,
        'n_fp': fp_count,
        'n_fn': fn_count,
        'n_tn': tn_count,
        'n_total': len(dataset),
        'precision': precision,
        'recall': recall,
        'f1_score': f1_score,
        'accuracy': accuracy
    }
    
    # Add dt statistics only if we have true positives
    if tp_list:
        abs_dts = [abs(dt) for dt in tp_list]
        metrics.update({
            'mean_dt': float(np.mean(tp_list)),
            'std_dt': float(np.std(tp_list)),
            'mean_abs_dt': float(np.mean(abs_dts)),
            'std_abs_dt': float(np.std(abs_dts)),
            'median_abs_dt': float(np.median(abs_dts)),
            'max_dt': float(np.max(tp_list)),
            'min_dt': float(np.min(tp_list))
        })
    else:
        metrics.update({
            'mean_dt': None,
            'std_dt': None,
            'mean_abs_dt': None,
            'std_abs_dt': None,
            'median_abs_dt': None,
            'max_dt': None,
            'min_dt': None
        })
    
    return metrics

# =====================================================
# Method wrappers for evaluation
# =====================================================
def threshold_method(signal_name, threshold_mult, velocity, f_ext, dt_f_ext, displacement, base_thresholds):
    """Wrapper for threshold-based detection"""
    base_vel_th, base_f_ext_th, base_dt_th = base_thresholds
    
    if signal_name == 'velocity':
        threshold = base_vel_th * threshold_mult
        values = velocity
    elif signal_name == 'f_ext':
        threshold = base_f_ext_th * threshold_mult
        values = f_ext
    else:  # dt_f_ext
        threshold = base_dt_th * threshold_mult
        values = dt_f_ext
    
    return find_predicted_breakthrough(
        values, threshold, displacement, velocity, f_ext
    )

def ci_method(signal_name, window, velocity, f_ext, dt_f_ext, displacement, train_stats, ci_factor=1.96):
    """Wrapper for CI-based detection"""
    if signal_name == 'velocity':
        values = velocity
        mean, std = train_stats['velocity']
    elif signal_name == 'f_ext':
        values = f_ext
        mean, std = train_stats['f_ext']
    else:  # dt_f_ext
        values = dt_f_ext
        mean, std = train_stats['dt_f_ext']
    
    return stateful_rolling_ci_detector(
        values, displacement, velocity, f_ext,
        mean, std, window=window, ci_factor=ci_factor
    )

# =====================================================
# K-Fold Cross-Validation
# =====================================================
print(f"\n{'='*60}")
print(f"Starting {K_FOLDS}-Fold Cross-Validation")
print(f"{'='*60}")

# Prepare k-fold
kf = KFold(n_splits=K_FOLDS, shuffle=True, random_state=RANDOM_STATE)
train_val_indices = list(range(len(train_val_data)))

# Storage for results
cv_results = defaultdict(lambda: defaultdict(list))

for fold_idx, (train_idx, val_idx) in enumerate(kf.split(train_val_indices)):
    print(f"\n--- Fold {fold_idx + 1}/{K_FOLDS} ---")
    
    # Split data
    fold_train = [train_val_data[i] for i in train_idx]
    fold_val = [train_val_data[i] for i in val_idx]
    
    print(f"Train: {len(fold_train)} runs, Val: {len(fold_val)} runs")
    
    # Compute base thresholds from this fold's training data (only valid breakthroughs)
    try:
        base_vel_th, base_f_ext_th, base_dt_th = compute_base_thresholds(fold_train)
        base_thresholds = (base_vel_th, base_f_ext_th, base_dt_th)
    except ValueError as e:
        print(f"  Warning: {e} - Skipping this fold")
        continue
    
    # Compute statistics for CI methods
    train_velocity, train_f_ext, train_dt_f_ext = extract_features(fold_train)
    train_stats = {
        'velocity': (np.mean(train_velocity), np.std(train_velocity)),
        'f_ext': (np.mean(train_f_ext), np.std(train_f_ext)),
        'dt_f_ext': (np.mean(train_dt_f_ext), np.std(train_dt_f_ext))
    }
    
    # =================== Threshold Methods ===================
    for signal in ['velocity', 'f_ext', 'dt_f_ext']:
        for mult in THRESHOLD_MULTIPLIERS:
            method_name = f"{signal}_threshold_{mult:.1f}"
            
            metrics = evaluate_predictions(
                fold_val,
                lambda **kwargs: threshold_method(signal, mult, base_thresholds=base_thresholds, **kwargs)
            )
            
            cv_results[method_name]['metrics'].append(metrics)
    
    # =================== CI Methods (vary CI level and window) ===================
    for signal in ['velocity', 'f_ext', 'dt_f_ext']:
        for window in CI_WINDOWS:
            for ci_level, ci_factor in CI_FACTORS:
                method_name = f"{signal}_ci_w{window}_ci{ci_level}"

                # bind ci_factor to avoid late-binding in lambda
                metrics = evaluate_predictions(
                    fold_val,
                    (lambda cif=ci_factor, **kwargs: ci_method(signal, window, train_stats=train_stats, ci_factor=cif, **kwargs))
                )

                cv_results[method_name]['metrics'].append(metrics)

# =====================================================
# Aggregate CV Results
# =====================================================
print(f"\n{'='*60}")
print("Aggregating Cross-Validation Results")
print(f"{'='*60}")

aggregated_results = {}

for method_name, data in cv_results.items():
    metrics_list = data['metrics']
    
    if not metrics_list:
        continue
    
    # Aggregate metrics across folds
    n_tp_list = [m['n_tp'] for m in metrics_list]
    n_fp_list = [m['n_fp'] for m in metrics_list]
    n_fn_list = [m['n_fn'] for m in metrics_list]
    n_tn_list = [m['n_tn'] for m in metrics_list]
    precision_list = [m['precision'] for m in metrics_list]
    recall_list = [m['recall'] for m in metrics_list]
    f1_list = [m['f1_score'] for m in metrics_list]
    accuracy_list = [m['accuracy'] for m in metrics_list]
    
    mean_dts = [m['mean_dt'] for m in metrics_list if m['mean_dt'] is not None]
    mean_abs_dts = [m['mean_abs_dt'] for m in metrics_list if m['mean_abs_dt'] is not None]
    median_abs_dts = [m['median_abs_dt'] for m in metrics_list if m['median_abs_dt'] is not None]
    
    aggregated_results[method_name] = {
        'cv_mean_n_tp': np.mean(n_tp_list),
        'cv_mean_n_fp': np.mean(n_fp_list),
        'cv_mean_n_fn': np.mean(n_fn_list),
        'cv_mean_n_tn': np.mean(n_tn_list),
        'cv_mean_precision': np.mean(precision_list),
        'cv_std_precision': np.std(precision_list),
        'cv_mean_recall': np.mean(recall_list),
        'cv_std_recall': np.std(recall_list),
        'cv_mean_f1': np.mean(f1_list),
        'cv_std_f1': np.std(f1_list),
        'cv_mean_accuracy': np.mean(accuracy_list),
        'cv_std_accuracy': np.std(accuracy_list),
        'cv_mean_dt': np.mean(mean_dts) if mean_dts else None,
        'cv_std_dt': np.std(mean_dts) if mean_dts else None,
        'cv_mean_abs_dt': np.mean(mean_abs_dts) if mean_abs_dts else None,
        'cv_std_abs_dt': np.std(mean_abs_dts) if mean_abs_dts else None,
        'cv_median_abs_dt': np.mean(median_abs_dts) if median_abs_dts else None,
        'fold_results': metrics_list
    }

# =====================================================
# Find Best Hyperparameters
# =====================================================
print(f"\n{'='*60}")
print("Best Hyperparameters per Signal and Method")
print(f"{'='*60}")

best_hyperparams = {}

# Best threshold methods (maximize F1 score, then minimize mean absolute dt)
for signal in ['velocity', 'f_ext', 'dt_f_ext']:
    threshold_methods = {k: v for k, v in aggregated_results.items() 
                        if k.startswith(f"{signal}_threshold")}
    
    # Sort by F1 score first, then by mean_abs_dt
    best_method = max(threshold_methods.items(), 
                     key=lambda x: (x[1]['cv_mean_f1'], 
                                   -x[1]['cv_mean_abs_dt'] if x[1]['cv_mean_abs_dt'] is not None else float('-inf')))
    
    mult = float(best_method[0].split('_')[-1])
    best_hyperparams[f"{signal}_threshold"] = {
        'multiplier': mult,
        'f1_score': best_method[1]['cv_mean_f1'],
        'precision': best_method[1]['cv_mean_precision'],
        'recall': best_method[1]['cv_mean_recall'],
        'mean_abs_dt': best_method[1]['cv_mean_abs_dt'],
        'full_results': best_method[1]
    }
    
    print(f"\n{signal.upper()} - Threshold Method:")
    print(f"  Best multiplier: {mult:.1f}x")
    print(f"  F1 Score: {best_method[1]['cv_mean_f1']:.3f} ± {best_method[1]['cv_std_f1']:.3f}")
    print(f"  Precision: {best_method[1]['cv_mean_precision']:.3f}")
    print(f"  Recall: {best_method[1]['cv_mean_recall']:.3f}")
    if best_method[1]['cv_mean_abs_dt'] is not None:
        print(f"  Mean |dt|: {best_method[1]['cv_mean_abs_dt']:.2f} ± {best_method[1]['cv_std_abs_dt']:.2f}")

# Best CI methods
for signal in ['velocity', 'f_ext', 'dt_f_ext']:
    ci_methods = {k: v for k, v in aggregated_results.items() 
                 if k.startswith(f"{signal}_ci")}
    
    best_method = max(ci_methods.items(),
                     key=lambda x: (x[1]['cv_mean_f1'],
                                   -x[1]['cv_mean_abs_dt'] if x[1]['cv_mean_abs_dt'] is not None else float('-inf')))
    
    # Parse window and CI level from method name (formats: ..._w{window} or ..._w{window}_ci{level})
    mname = best_method[0]
    m_window = re.search(r'_w(\d+)', mname)
    if m_window:
        window = int(m_window.group(1))
    else:
        raise ValueError(f"Could not parse window from CI method name: {mname}")

    # Optionally parse CI level (e.g. ci95 or ci99.9)
    m_ci = re.search(r'_ci([0-9]+\.?[0-9]*)', mname)
    ci_level = float(m_ci.group(1)) if m_ci else None

    best_hyperparams[f"{signal}_ci"] = {
        'window': window,
        'ci_level': ci_level,
        'f1_score': best_method[1]['cv_mean_f1'],
        'precision': best_method[1]['cv_mean_precision'],
        'recall': best_method[1]['cv_mean_recall'],
        'mean_abs_dt': best_method[1]['cv_mean_abs_dt'],
        'full_results': best_method[1]
    }
    
    print(f"\n{signal.upper()} - CI Method:")
    print(f"  Best window: {window}")
    print(f"  F1 Score: {best_method[1]['cv_mean_f1']:.3f} ± {best_method[1]['cv_std_f1']:.3f}")
    print(f"  Precision: {best_method[1]['cv_mean_precision']:.3f}")
    print(f"  Recall: {best_method[1]['cv_mean_recall']:.3f}")
    if best_method[1]['cv_mean_abs_dt'] is not None:
        print(f"  Mean |dt|: {best_method[1]['cv_mean_abs_dt']:.2f} ± {best_method[1]['cv_std_abs_dt']:.2f}")

# =====================================================
# Save Results
# =====================================================
# Save all CV results
with open(os.path.join(OUTPUT_DIR, "cv_all_results.json"), "w") as f:
    json.dump(aggregated_results, f, indent=2)

# Save best hyperparameters
with open(os.path.join(OUTPUT_DIR, "best_hyperparameters.json"), "w") as f:
    json.dump(best_hyperparams, f, indent=2)

# Save configuration
config = {
    'k_folds': K_FOLDS,
    'threshold_multipliers': THRESHOLD_MULTIPLIERS,
    'ci_windows': CI_WINDOWS,
    'ci_factors': [{'level': level, 'z': z} for (level, z) in CI_FACTORS],
    'displacement_threshold': DISPLACEMENT_THRESHOLD,
    'success_window': SUCCESS_WINDOW,
    'random_state': RANDOM_STATE,
    'train_val_size': len(train_val_data),
    'test_size': len(test_data)
}
with open(os.path.join(OUTPUT_DIR, "cv_config.json"), "w") as f:
    json.dump(config, f, indent=2)

print(f"\n{'='*60}")
print("Cross-Validation Complete!")
print(f"{'='*60}")
print(f"Results saved to: {OUTPUT_DIR}/")
print(f"  - cv_all_results.json: All CV results")
print(f"  - best_hyperparameters.json: Best hyperparameters per method")
print(f"  - cv_config.json: Configuration used")
print(f"  - test_set_info.json: Held-out test set information")
print(f"\nNext: Run final_validation.py to evaluate on held-out test set")