import json
import glob
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import chi2

# ----------------------------
# Parameters
# ----------------------------
DT = 0.001  # 1 kHz
SIGMA_V = 0.006 # measurement noise
R = SIGMA_V**2
Q_force = 1e-6  
Q = 1e-7            # process noise (tune slightly if needed)
ALPHA = 0.0         # constant drift term (can be learned offline)
FORCE_GAIN = 1.0    # weak influence, not physical
PLOT = False
WINDOW = 30         # 30 ms window
PFA = 0.999
CHI2_THRESH = chi2.ppf(PFA, WINDOW)

# ----------------------------
# Classification function
# ----------------------------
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
            return 'tn', None  # No breakthrough in data, no prediction needed
        else:
            return 'fp', None  # Predicted breakthrough but none exists (early trigger)
    if pred_bp is None:
        return 'fn', None  # Missed the breakthrough
    dt = pred_bp - real_bp
    if dt < 0 and abs(dt) >= 0.066:  # 2 frames of uncertainty
        return 'fp', dt  # Too early (before actual breakthrough)
    elif dt <= success_window:
        return 'tp', dt  # Successful detection within window
    else:
        return 'fn', dt  # Too late (outside success window)

# ----------------------------
# Kalman + detection per file
# ----------------------------
def process_run(json_path):
    with open(json_path, "r") as f:
        data = json.load(f)

    # compute displacement from initial end-effector pose (if available)
    def compute_displacement(data):
        try:
            p0 = data[0]["ee_pose"]["position"]
        except Exception:
            # no pose information available -> return sentinel allowing detection
            return np.full(len(data), -np.inf)

        p0_norm = np.linalg.norm([p0["x"], p0["y"], p0["z"]])

        disp = []
        for e in data:
            p = e["ee_pose"]["position"]
            p_norm = np.linalg.norm([p["x"], p["y"], p["z"]])
            disp.append(p_norm - p0_norm)

        return np.array(disp)

    disp = compute_displacement(data)

    v_meas = np.array([d["velocity_desired"] for d in data])
    f_meas = np.array([d["f_ext_desired"] for d in data])

    N = len(v_meas)

    # Kalman initialization
    init_window = min(50, N)
    x_hat = np.mean(v_meas[0:init_window])
    P = 100 * R             # deliberately uncertain

    residual_window = []
    detections = []

    r2_series = np.zeros(N)
    x_pred_series = np.zeros(N)
    x_hat_series = np.zeros(N)
    anomaly_flags = np.zeros(N, dtype=bool)

    x_hat_series[0] = x_hat
    x_pred_series[0] = x_hat

    # NEW: Track when detection was made and wait for velocity to return above 0
    detection_active = False

    for k in range(1, N):
        # --------------------
        # Predict
        # --------------------
        # Force affects uncertainty, not velocity
        Q_eff = Q + Q_force * abs(f_meas[k-1]) * DT
        x_pred = x_hat
        P_pred = P + Q_eff

        x_pred_series[k] = x_pred

        
        # --------------------
        # Innovation
        # --------------------
        nu = v_meas[k] - x_pred
        S = P_pred + R
        r = nu / np.sqrt(S)
        r2 = r**2
        r2_series[k] = r2

        # --------------------
        # Update
        # --------------------
        K = P_pred / S
        x_hat = x_pred + K * nu
        P = (1 - K) * P_pred
        x_hat_series[k] = x_hat

        # --------------------
        # Check if velocity has returned above 0
        # --------------------
        if detection_active and v_meas[k] > 0:
            detection_active = False

        # --------------------
        # Windowed detection
        # --------------------
        residual_window.append(r2)
        if len(residual_window) > WINDOW:
            residual_window.pop(0)

        if len(residual_window) == WINDOW and not detection_active:
            stat = np.sum(residual_window)
            if stat > CHI2_THRESH:
                # require f < 0 and v < 0 for an anomaly
                if (f_meas[k] < 0) and (v_meas[k] < 0):
                    # gate detection by displacement: do not trigger if displacement > -0.002
                    if k < len(disp):
                        dval = disp[k]
                    else:
                        dval = None

                    if dval is None or not (dval > -0.002):
                        anomaly_flags[k] = True
                        detections.append(k)
                        detection_active = True  # NEW: Set flag to prevent additional detections

    # compute valid predictions: anomaly detected twice in a row
    valid_pred_mask = np.zeros(N, dtype=bool)
    for k in range(1, N):
        if anomaly_flags[k] and True: # anomaly_flags[k-1]:
            valid_pred_mask[k] = True

    # ground truth (if present)
    gt_idx = data[0].get("real_breakthrough_idx", None)

    # also return valid prediction mask and valid detections
    valid_detections = [int(k) for k in detections if valid_pred_mask[k]]

    return v_meas, r2_series, detections, gt_idx, x_pred_series, x_hat_series, valid_pred_mask, valid_detections


def _plot_run(json_path, v, r2, detections, gt, x_pred=None, x_hat=None, valid_mask=None, show=True):
    t = np.arange(len(v)) * DT

    plt.figure(figsize=(12, 8))

    # Velocity
    plt.subplot(3, 1, 1)
    plt.plot(t, v, label="Velocity")
    if x_pred is not None:
        plt.plot(t, x_pred, label="Kalman prediction", linestyle="--", color="orange")
    if x_hat is not None:
        plt.plot(t, x_hat, label="Kalman estimate", linestyle=":", color="C3")
    plt.ylabel("m/s")
    plt.title(os.path.basename(json_path))
    if gt is not None:
        plt.axvline(gt * DT, color="g", linestyle="--", label="GT breakthrough")
    # Distinguish valid vs invalid detections
    labeled_invalid = False
    labeled_valid = False
    for d in detections:
        is_valid = valid_mask is not None and d < len(valid_mask) and valid_mask[d]
        if is_valid:
            if not labeled_valid:
                plt.axvline(d * DT, color="r", linestyle="--", linewidth=2, label="Valid detection")
                labeled_valid = True
            else:
                plt.axvline(d * DT, color="r", linestyle="--", linewidth=2)
        else:
            if not labeled_invalid:
                plt.axvline(d * DT, color="orange", linestyle=":", alpha=0.5, label="Invalid detection")
                labeled_invalid = True
            else:
                plt.axvline(d * DT, color="orange", linestyle=":", alpha=0.5)
    plt.legend()

    # Residual energy
    plt.subplot(3, 1, 2)
    plt.plot(t, r2, label="Normalized residual²")
    plt.axhline(CHI2_THRESH / WINDOW, color="k", linestyle=":")
    plt.ylabel("r²")
    plt.legend()

    # Cumulative window energy
    plt.subplot(3, 1, 3)
    window_energy = np.convolve(r2, np.ones(WINDOW), mode="same")
    plt.plot(t, window_energy, label="Windowed χ² statistic")
    plt.axhline(CHI2_THRESH, color="r", linestyle="--", label="Threshold")
    plt.xlabel("Time [s]")
    plt.legend()

    plt.tight_layout()
    if show:
        plt.show()


def main():
    parser = argparse.ArgumentParser(description="Run Kalman detector on JSON runs in a folder")
    parser.add_argument("--input-folder", "-i", default="training_data_raw", help="Folder containing JSON files (default: training_data_raw)")
    parser.add_argument("--pattern", "-p", default="*.json", help="Glob pattern for JSON files (default: *.json)")
    parser.add_argument("--plot", default=PLOT, action="store_true", help="Show plots interactively")
    parser.add_argument("--output", "-o", default="detection_results.txt", help="Output file for results")
    args = parser.parse_args()

    search_pattern = os.path.join(args.input_folder, args.pattern)
    json_files = sorted(glob.glob(search_pattern))

    if not json_files:
        print(f"No JSON files found matching {search_pattern}")
        return

    print(f"Found {len(json_files)} files to process")
    
    # Store results for classification
    results = []
    
    for json_path in json_files:
        print(f"Processing: {os.path.basename(json_path)}")
        try:
            v, r2, detections, gt, x_pred, x_hat, valid_mask, valid_dets = process_run(json_path)
            
            # Determine final prediction: second valid detection if len >= 2, else None
            if len(valid_dets) >= 2:
                pred_bp = valid_dets[1]
            else:
                pred_bp = None
            
            # Classify the prediction
            classification, dt = classify_prediction(pred_bp, gt)
            
            results.append({
                'file': os.path.basename(json_path),
                'pred_bp': pred_bp,
                'real_bp': gt,
                'classification': classification,
                'dt': dt,
                'all_detections': detections,
                'valid_detections': valid_dets
            })
            
            if args.plot:
                _plot_run(json_path, v, r2, detections, gt, x_pred=x_pred, x_hat=x_hat, 
                         valid_mask=valid_mask, show=True)
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()
    
    # Compute statistics
    tp_count = sum(1 for r in results if r['classification'] == 'tp')
    fp_count = sum(1 for r in results if r['classification'] == 'fp')
    fn_count = sum(1 for r in results if r['classification'] == 'fn')
    tn_count = sum(1 for r in results if r['classification'] == 'tn')
    skip_count = sum(1 for r in results if r['classification'] == 'skip')
    
    # Detection times for successful detections
    detection_times = [r['dt'] for r in results if r['classification'] == 'tp' and r['dt'] is not None]
    
    # Save results to file
    with open(args.output, 'w') as f:
        f.write("=" * 80 + "\n")
        f.write("DETECTION RESULTS\n")
        f.write("=" * 80 + "\n\n")
        
        for r in results:
            f.write(f"File: {r['file']}\n")
            f.write(f"  Prediction: {r['pred_bp']}\n")
            f.write(f"  Ground Truth: {r['real_bp']}\n")
            f.write(f"  Classification: {r['classification'].upper()}\n")
            if r['dt'] is not None:
                f.write(f"  Detection Time: {r['dt']} samples ({r['dt']*DT*1000:.2f} ms)\n")
            f.write(f"  All detections: {r['all_detections']}\n")
            f.write(f"  Valid detections: {r['valid_detections']}\n")
            f.write("\n")
    
    # Print summary table
    print("\n" + "=" * 80)
    print("CLASSIFICATION SUMMARY")
    print("=" * 80)
    print(f"{'Metric':<30} {'Count':<10} {'Percentage':<10}")
    print("-" * 80)
    total = tp_count + fp_count + fn_count + tn_count
    if total > 0:
        print(f"{'True Positives (TP)':<30} {tp_count:<10} {tp_count/total*100:>8.2f}%")
        print(f"{'False Positives (FP)':<30} {fp_count:<10} {fp_count/total*100:>8.2f}%")
        print(f"{'False Negatives (FN)':<30} {fn_count:<10} {fn_count/total*100:>8.2f}%")
        print(f"{'True Negatives (TN)':<30} {tn_count:<10} {tn_count/total*100:>8.2f}%")
        print(f"{'Skipped (no GT)':<30} {skip_count:<10} {'N/A':<10}")
        print("-" * 80)
        print(f"{'Total':<30} {total:<10} {'100.00%':<10}")
    
    if detection_times:
        print("\n" + "=" * 80)
        print("DETECTION TIME STATISTICS (for True Positives)")
        print("=" * 80)
        print(f"{'Metric':<30} {'Samples':<15} {'Time (ms)':<15}")
        print("-" * 80)
        print(f"{'Mean':<30} {np.mean(detection_times):<15.2f} {np.mean(detection_times)*DT*1000:<15.2f}")
        print(f"{'Median':<30} {np.median(detection_times):<15.2f} {np.median(detection_times)*DT*1000:<15.2f}")
        print(f"{'Std. Deviation':<30} {np.std(detection_times):<15.2f} {np.std(detection_times)*DT*1000:<15.2f}")
        print(f"{'Min':<30} {np.min(detection_times):<15.2f} {np.min(detection_times)*DT*1000:<15.2f}")
        print(f"{'Max':<30} {np.max(detection_times):<15.2f} {np.max(detection_times)*DT*1000:<15.2f}")
    else:
        print("\nNo successful detections (True Positives) found.")
    
    print("\n" + "=" * 80)
    print(f"Results saved to: {args.output}")
    print("=" * 80)


if __name__ == "__main__":
    main()