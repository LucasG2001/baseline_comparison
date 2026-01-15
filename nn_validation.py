import os
import numpy as np
import torch
import matplotlib.pyplot as plt

# ------------------------------------------------------------
# Import from your training script
# ------------------------------------------------------------
from learning_based_model import (   # <-- CHANGE filename if needed
    DrillTimeSeriesDataset,
    TCNPredictor,
    LSTMPredictor,
    CNNGRUPredictor,
    WINDOW_SIZE,
    PREDICTION_HORIZON,
    BASE_DIR,
    DEVICE
)

# ------------------------------------------------------------
# Configuration
# ------------------------------------------------------------
MODEL_CLASSES = [TCNPredictor, LSTMPredictor, CNNGRUPredictor]
MODEL_DIR = f"{BASE_DIR}/nn_models"
OUTPUT_DIR = f"{BASE_DIR}/nn_validation"

VELOCITY_IDX = 1
POSITION_IDX = 0
FORCE_IDX = 2

SIGMA_THRESHOLD = 3.0
POSITION_THRESHOLD = -0.002
FORCE_THRESHOLD = 0.0

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ------------------------------------------------------------
# Utility
# ------------------------------------------------------------
def load_timeseries(npy_path: str):
    return np.load(npy_path, allow_pickle=True).tolist()


# ------------------------------------------------------------
# Step-by-step breakthrough detection
# ------------------------------------------------------------
def validate_run_stepwise(
    model,
    timeseries,
    dataset,
    device=DEVICE
):
    """
    Step-by-step prediction.
    Uses only prediction[:, 0] at each step.
    """

    model.eval()
    mean = dataset.mean
    std = dataset.std

    normalized = (timeseries - mean) / std

    pred_means = []
    pred_stds = []
    breakthroughs = []

    consecutive_violations = 0
    armed = True  # becomes False after breakthrough until v crosses 0

    with torch.no_grad():
        for t in range(len(timeseries) - WINDOW_SIZE - 1):
            x = normalized[t:t + WINDOW_SIZE]
            x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(device)

            pred_mean_norm, pred_logvar_norm = model(x)
            pred_std_norm = torch.exp(0.5 * pred_logvar_norm)

            # Use ONLY first prediction step
            mu = pred_mean_norm[0, 0].item()
            sigma = pred_std_norm[0, 0].item()

            # Denormalize velocity
            mu = mu * std[VELOCITY_IDX] + mean[VELOCITY_IDX]
            sigma = sigma * std[VELOCITY_IDX]

            real_v = timeseries[t + WINDOW_SIZE, VELOCITY_IDX]
            real_pos = timeseries[t + WINDOW_SIZE, POSITION_IDX]
            real_force = timeseries[t + WINDOW_SIZE, FORCE_IDX]

            pred_means.append(mu)
            pred_stds.append(sigma)

            violation = (
                real_v < (mu - SIGMA_THRESHOLD * sigma) and
                real_pos < POSITION_THRESHOLD and
                real_force < FORCE_THRESHOLD
            )

            if violation:
                print("Violation at t =", t + WINDOW_SIZE,)

            if armed and violation:
                consecutive_violations += 1
            else:
                consecutive_violations = 0

            # Detect breakthrough
            if armed and consecutive_violations >= 2:
                breakthroughs.append(t + WINDOW_SIZE)
                armed = False  # disarm until velocity crosses zero

            # Re-arm condition
            if not armed and real_v > 0:
                armed = True
                consecutive_violations = 0

    return (
        np.array(pred_means),
        np.array(pred_stds),
        np.array(breakthroughs)
    )


# ------------------------------------------------------------
# Plotting
# ------------------------------------------------------------
def plot_run(
    timeseries,
    pred_mean,
    pred_std,
    breakthroughs,
    model_name,
    run_idx
):
    t = np.arange(len(pred_mean))
    gt_v = timeseries[WINDOW_SIZE:WINDOW_SIZE + len(pred_mean), VELOCITY_IDX]

    plt.figure(figsize=(15, 6))

    plt.plot(gt_v, label="Ground Truth Velocity", color="black", linewidth=1.5)
    plt.plot(pred_mean, "--", label="Predicted Mean", linewidth=2)
    plt.fill_between(
        t,
        pred_mean - 2 * pred_std,
        pred_mean + 2 * pred_std,
        alpha=0.3,
        label="±2σ"
    )

    for b in breakthroughs:
        plt.axvline(b - WINDOW_SIZE, color="red", linestyle="--", alpha=0.8)

    plt.title(f"{model_name} – Run {run_idx}")
    plt.xlabel("Time Step")
    plt.ylabel("Velocity")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_dir = f"{OUTPUT_DIR}/{model_name}"
    os.makedirs(out_dir, exist_ok=True)
    plt.savefig(f"{out_dir}/run_{run_idx}_validation.png")
    plt.close()


# ------------------------------------------------------------
# Main
# ------------------------------------------------------------
if __name__ == "__main__":
    test_timeseries = load_timeseries("nn_testset.npy")

    # Dummy dataset only for normalization stats
    train_timeseries = load_timeseries("nn_trainset.npy")
    norm_dataset = DrillTimeSeriesDataset(train_timeseries)

    for ModelClass in MODEL_CLASSES:
        name = ModelClass.__name__
        print(f"\n=== Validating {name} ===")

        model = ModelClass().to(DEVICE)
        model_path = f"{MODEL_DIR}/best_model_{name}.pth"
        model.load_state_dict(torch.load(model_path, map_location=DEVICE))

        for i, run in enumerate(test_timeseries):
            pred_mean, pred_std, breakthroughs = validate_run_stepwise(
                model, run, norm_dataset
            )

            plot_run(
                run,
                pred_mean,
                pred_std,
                breakthroughs,
                name,
                i
            )

            print(
                f"{name} | Run {i} | Breakthroughs detected: {len(breakthroughs)}"
            )

    print("\nValidation complete.")
