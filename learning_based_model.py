import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import numpy as np
from typing import List, Tuple, Optional
import matplotlib.pyplot as plt
from pathlib import Path 
import os

# ============================================================================
# Dataset
# ============================================================================
WINDOW_SIZE = 100
STRIDE = 30
TRAIN = True
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
BASE_DIR = "review_data"
print("using device ", DEVICE)
TRAIN_VAL_SPLIT = 0.8
RANDOM_STATE = 42
EVAL = True
PREDICTION_HORIZON = 20

class DrillTimeSeriesDataset(Dataset):
    """
    Dataset for bone drilling time series with multi-step prediction.
    
    Now predicts a SEQUENCE of future velocities instead of a single value.
    """
    
    def __init__(
        self, 
        timeseries_list: List[np.ndarray],
        window_size: int = WINDOW_SIZE,
        prediction_horizon: int = PREDICTION_HORIZON,
        stride: int = 1,
        mean: Optional[np.ndarray] = None,
        std: Optional[np.ndarray] = None
    ):
        self.window_size = window_size
        self.prediction_horizon = prediction_horizon
        self.stride = stride
        
        # Only compute stats if not provided (i.e., for training set)
        if mean is None or std is None:
            all_data = np.concatenate(timeseries_list, axis=0)
            self.mean = all_data.mean(axis=0)
            self.std = all_data.std(axis=0) + 1e-8
        else:
            self.mean = mean
            self.std = std
        
        # Create sliding windows with correct normalization
        self.samples = []
        for ts in timeseries_list:
            normalized = (ts - self.mean) / self.std
            for i in range(0, len(ts) - window_size - prediction_horizon, stride):
                x = normalized[i:i + window_size]
                
                # CHANGED: Predict sequence of velocities, not just final value
                y_sequence = normalized[i + window_size : i + window_size + prediction_horizon, 1]
                
                self.samples.append((x, y_sequence))
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        x, y = self.samples[idx]
        return torch.FloatTensor(x), torch.FloatTensor(y)


# ============================================================================
# Model Architectures
# ============================================================================

class TemporalBlock(nn.Module):
    """Single temporal block for TCN."""
    
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, dropout=0.2):
        super().__init__()
        self.kernel_size = kernel_size
        self.dilation = dilation

        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               stride=stride, padding=0, dilation=dilation)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.relu1 = nn.ReLU()
        self.dropout1 = nn.Dropout(dropout)
        
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               stride=1, padding=0, dilation=dilation)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu2 = nn.ReLU()
        self.dropout2 = nn.Dropout(dropout)
        
        self.downsample = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else None
        
    def forward(self, x):
        pad = (self.kernel_size - 1) * self.dilation
        out = F.pad(x, (pad, 0))
        out = self.conv1(out)
        out = self.bn1(out)
        out = self.relu1(out)
        out = self.dropout1(out)
        
        out = F.pad(out, (pad, 0))
        out = self.conv2(out)
        out = self.bn2(out)
        
        res = x if self.downsample is None else self.downsample(x)
        out = self.relu2(out + res)
        out = self.dropout2(out)
        return out


class TCNPredictor(nn.Module):
    """
    Temporal Convolutional Network for probabilistic multi-step velocity prediction.
    Outputs mean and log_variance for each future timestep.
    """
    
    def __init__(self, input_features=3, hidden_channels=16, num_blocks=3, 
                 kernel_size=5, dropout=0.3, prediction_horizon=PREDICTION_HORIZON):
        super().__init__()
        
        self.prediction_horizon = prediction_horizon
        
        layers = []
        in_ch = input_features
        for i in range(num_blocks):
            dilation = 2 ** i
            out_ch = hidden_channels
            layers.append(TemporalBlock(in_ch, out_ch, kernel_size, stride=1, 
                                       dilation=dilation, dropout=dropout))
            in_ch = out_ch
        
        self.tcn = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        
        # CHANGED: Predict sequence of means and log_variances
        self.fc_mean = nn.Linear(hidden_channels, prediction_horizon)
        self.fc_logvar = nn.Linear(hidden_channels, prediction_horizon)
        
    def forward(self, x):
        # x: (batch, time, features) -> (batch, features, time)
        x = x.transpose(1, 2)
        x = self.tcn(x)
        x = self.pool(x).squeeze(-1)
        
        mean = self.fc_mean(x)      # (batch, prediction_horizon)
        logvar = self.fc_logvar(x)  # (batch, prediction_horizon)
        return mean, logvar


class LSTMPredictor(nn.Module):
    """
    LSTM-based probabilistic multi-step velocity predictor.
    """
    
    def __init__(self, input_features=3, hidden_size=16, num_layers=2, 
                 dropout=0.3, prediction_horizon=PREDICTION_HORIZON):
        super().__init__()
        
        self.prediction_horizon = prediction_horizon
        
        self.lstm = nn.LSTM(input_features, hidden_size, num_layers, 
                           batch_first=True, dropout=dropout if num_layers > 1 else 0)
        
        # CHANGED: Predict sequence
        self.fc_mean = nn.Linear(hidden_size, prediction_horizon)
        self.fc_logvar = nn.Linear(hidden_size, prediction_horizon)
        
    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1]
        
        mean = self.fc_mean(h)      # (batch, prediction_horizon)
        logvar = self.fc_logvar(h)  # (batch, prediction_horizon)
        return mean, logvar


class CNNGRUPredictor(nn.Module):
    """
    Hybrid 1D CNN + GRU predictor for multi-step prediction.
    """
    
    def __init__(self, input_features=3, cnn_channels=16, gru_hidden=24, 
                 dropout=0.3, prediction_horizon=PREDICTION_HORIZON):
        super().__init__()
        
        self.prediction_horizon = prediction_horizon
        
        self.conv1 = nn.Conv1d(input_features, cnn_channels, kernel_size=5, padding=0)
        self.bn1 = nn.BatchNorm1d(cnn_channels)
        self.conv2 = nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=0)
        self.bn2 = nn.BatchNorm1d(cnn_channels)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(dropout)
        
        self.gru = nn.GRU(cnn_channels, gru_hidden, num_layers=2, 
                         batch_first=True, dropout=dropout if gru_hidden>0 else 0)
        
        # CHANGED: Predict sequence
        self.fc_mean = nn.Linear(gru_hidden, prediction_horizon)
        self.fc_logvar = nn.Linear(gru_hidden, prediction_horizon)
        
    def forward(self, x):
        x = x.transpose(1, 2)
        
        k1 = self.conv1.kernel_size[0] if isinstance(self.conv1.kernel_size, (tuple, list)) else self.conv1.kernel_size
        pad1 = k1 - 1
        x = F.pad(x, (pad1, 0))
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.dropout(x)
        
        k2 = self.conv2.kernel_size[0] if isinstance(self.conv2.kernel_size, (tuple, list)) else self.conv2.kernel_size
        pad2 = k2 - 1
        x = F.pad(x, (pad2, 0))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.dropout(x)
        x = self.pool(x)
        
        x = x.transpose(1, 2)
        
        _, h_n = self.gru(x)
        h = h_n[-1]
        
        mean = self.fc_mean(h)      # (batch, prediction_horizon)
        logvar = self.fc_logvar(h)  # (batch, prediction_horizon)
        return mean, logvar


# ============================================================================
# Loss Functions
# ============================================================================

def gaussian_nll_loss(mean, logvar, target):
    """
    Negative log-likelihood for Gaussian distribution.
    Now works with multi-step predictions.
    
    Args:
        mean: (batch, prediction_horizon)
        logvar: (batch, prediction_horizon)
        target: (batch, prediction_horizon)
    """
    logvar = torch.clamp(logvar, min=-10, max=10)
    loss = 0.5 * (logvar + ((target - mean) ** 2) / torch.exp(logvar))
    return loss.mean()


def weighted_mse_loss(pred, target, prediction_horizon=PREDICTION_HORIZON):
    """
    MSE with exponential weighting - earlier predictions weighted more.
    
    This encourages the model to get near-term predictions right,
    while allowing more uncertainty for far-future predictions.
    """
    weights = torch.exp(-0.05 * torch.arange(prediction_horizon, device=pred.device))
    weights = weights / weights.sum()  # Normalize
    
    se = (pred - target) ** 2
    weighted_se = se * weights.unsqueeze(0)
    return weighted_se.mean()


def multistep_loss_combined(mean, logvar, target, nll_weight=0.7, mse_weight=0.3):
    """
    Combined loss: NLL for uncertainty + weighted MSE for accuracy.
    
    This balances:
    - Learning good uncertainty estimates (NLL)
    - Accurate mean predictions (MSE)
    """
    nll = gaussian_nll_loss(mean, logvar, target)
    mse = weighted_mse_loss(mean, target)
    return nll_weight * nll + mse_weight * mse


# ============================================================================
# Training
# ============================================================================

def train_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    num_epochs: int = 100,
    lr: float = 1e-3,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    best_model_path: str = 'best_model.pth',
    loss_fn_name: str = 'combined'  # 'nll', 'mse', or 'combined'
):
    """Train the breakthrough detection model with multi-step prediction."""
    
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', 
                                                           factor=0.5, patience=10)
    
    # Select loss function
    if loss_fn_name == 'nll':
        loss_fn = gaussian_nll_loss
    elif loss_fn_name == 'mse':
        loss_fn = lambda mean, logvar, target: weighted_mse_loss(mean, target)
    else:  # combined
        loss_fn = multistep_loss_combined
    
    early_stop_patience = 20
    epochs_no_improve = 0
    
    train_losses = []
    val_losses = []
    best_val_loss = float('inf')
    
    for epoch in range(num_epochs):
        # Training
        model.train()
        train_loss = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            
            optimizer.zero_grad()
            mean, logvar = model(x)
            loss = loss_fn(mean, logvar, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            train_loss += loss.item()
        
        train_loss /= len(train_loader)
        train_losses.append(train_loss)
        
        # Validation
        model.eval()
        val_loss = 0
        with torch.no_grad():
            for x, y in val_loader:
                x, y = x.to(device), y.to(device)
                mean, logvar = model(x)
                loss = loss_fn(mean, logvar, y)
                val_loss += loss.item()
        
        val_loss /= len(val_loader)
        val_losses.append(val_loss)
        scheduler.step(val_loss)
        
        # Save best model and handle early stopping
        if val_loss < best_val_loss - 1e-6:
            best_val_loss = val_loss
            torch.save(model.state_dict(), best_model_path)
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epochs_no_improve >= early_stop_patience:
            print(f"Early stopping after {epoch+1} epochs (no improvement for {early_stop_patience} epochs)")
            break
        
        if (epoch + 1) % 10 == 0:
            ratio = train_loss / (val_loss + 1e-8)
            print(f'Epoch {epoch+1}/{num_epochs} | Train: {train_loss:.4f} | Val: {val_loss:.4f} | Ratio: {ratio:.3f}')
            if ratio < 0.7:
                print("⚠️  Strong overfitting detected!")
    
    return train_losses, val_losses


# ============================================================================
# Anomaly Detection (Breakthrough Detection)
# ============================================================================

def detect_breakthroughs(
    model: nn.Module,
    timeseries: np.ndarray,
    dataset: DrillTimeSeriesDataset,
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
    threshold_std: float = 3.0
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Detect breakthroughs using multi-step predictions.
    
    Returns:
        anomaly_scores: Array of max z-scores across prediction horizon
        anomaly_timesteps: Which timestep in the horizon had max anomaly
    """
    model.eval()
    normalized = (timeseries - dataset.mean) / dataset.std
    
    window_size = dataset.window_size
    prediction_horizon = dataset.prediction_horizon
    
    anomaly_scores = []
    anomaly_timesteps = []
    
    with torch.no_grad():
        for i in range(len(timeseries) - window_size - prediction_horizon):
            x = normalized[i:i + window_size]
            x = torch.FloatTensor(x).unsqueeze(0).to(device)
            
            mean, logvar = model(x)  # (1, prediction_horizon)
            std = torch.exp(0.5 * logvar)
            
            # Actual velocities for all prediction steps
            y_actual = normalized[i + window_size : i + window_size + prediction_horizon, 1]
            y_actual = torch.FloatTensor(y_actual).to(device)
            
            # Z-scores for each prediction step
            z_scores = torch.abs((y_actual - mean.squeeze(0)) / (std.squeeze(0) + 1e-8))
            
            # Use maximum z-score across horizon (most anomalous step)
            max_z_score = z_scores.max().item()
            max_timestep = z_scores.argmax().item()
            
            anomaly_scores.append(max_z_score)
            anomaly_timesteps.append(max_timestep)
    
    return np.array(anomaly_scores), np.array(anomaly_timesteps)


def load_timeseries_from_file(npy_path: str):
    """Load preprocessed drilling time-series from .npy file."""
    timeseries_list = np.load(npy_path, allow_pickle=True).tolist()
    return timeseries_list


# ============================================================================
# Main
# ============================================================================

if __name__ == '__main__':
    all_timeseries = load_timeseries_from_file("nn_trainset.npy")
    assert len(all_timeseries) > 0, "No valid time-series loaded"
    print(f"Loaded {len(all_timeseries)} runs")

    # Dataset statistics
    window_size = WINDOW_SIZE
    prediction_horizon = PREDICTION_HORIZON
    stride = STRIDE

    num_runs = len(all_timeseries)
    total_timesteps = sum(len(ts) for ts in all_timeseries)
    min_len = min(len(ts) for ts in all_timeseries)
    max_len = max(len(ts) for ts in all_timeseries)

    per_run = []
    total_windows = 0
    for ts in all_timeseries:
        T = len(ts)
        N = T - window_size - prediction_horizon
        count = (N + stride - 1) // stride if N > 0 else 0
        per_run.append(count)
        total_windows += count

    print(f"Runs: {num_runs}")
    print(f"Total timesteps: {total_timesteps}")
    print(f"Min run length: {min_len}, Max run length: {max_len}")
    print(f"Total sliding-window samples (window={window_size}, pred={prediction_horizon}, stride={stride}): {total_windows}")
    print(f"Average samples per run: {total_windows/num_runs:.2f}")

    # Train/val split
    rng = np.random.RandomState(RANDOM_STATE)
    indices = np.arange(len(all_timeseries))
    rng.shuffle(indices)
    split_idx = int(TRAIN_VAL_SPLIT * len(indices))
    train_idx = indices[:split_idx]
    val_idx = indices[split_idx:]

    train_ts = [all_timeseries[i] for i in train_idx]
    val_ts = [all_timeseries[i] for i in val_idx]

    print(f"Train runs: {len(train_ts)}, Val runs: {len(val_ts)}")

    # Create datasets
    train_dataset = DrillTimeSeriesDataset(
        train_ts, 
        window_size=WINDOW_SIZE, 
        prediction_horizon=PREDICTION_HORIZON, 
        stride=STRIDE
    )
    
    val_dataset = DrillTimeSeriesDataset(
        val_ts, 
        window_size=WINDOW_SIZE, 
        prediction_horizon=PREDICTION_HORIZON, 
        stride=STRIDE,
        mean=train_dataset.mean,
        std=train_dataset.std
    )
    
    train_loader = DataLoader(train_dataset, batch_size=1500, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=1500, shuffle=False, num_workers=4)
    
    os.makedirs(f"{BASE_DIR}/nn_plots", exist_ok=True)
    os.makedirs(f"{BASE_DIR}/nn_models", exist_ok=True)

    model_classes = [TCNPredictor, LSTMPredictor, CNNGRUPredictor]
    
    for ModelClass in model_classes:
        name = ModelClass.__name__
        model = ModelClass()
        print(f"\n==== Training {name} ====")
        print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

        best_path = f"{BASE_DIR}/nn_models/best_model_{name}.pth"

        if TRAIN:
            train_losses, val_losses = train_model(
                model, train_loader, val_loader,
                num_epochs=100, lr=1e-3, best_model_path=best_path,
                loss_fn_name='combined'  # Use combined NLL + MSE loss
            )

            # Plot training curves
            plt.figure(figsize=(10, 4))
            plt.plot(train_losses, label='Train')
            plt.plot(val_losses, label='Val')
            plt.xlabel('Epoch')
            plt.ylabel('Loss')
            plt.legend()
            plt.title(f'Training Progress ({name})')
            plt.savefig(f"{BASE_DIR}/nn_plots/{name}_training_curves.png")
            plt.close()

            # Load best checkpoint
            try:
                model.load_state_dict(torch.load(best_path, map_location=DEVICE))
                model = model.to(DEVICE)
                print(f"Loaded {best_path} for evaluation")
            except Exception as e:
                print(f"Could not load {best_path}: {e}")
        else:
            model.to(DEVICE)
            try:
                model.load_state_dict(torch.load(best_path, map_location=DEVICE))
            except Exception:
                print(f"No saved model found for {name}")

        # Breakthrough detection
        test_ts = val_ts[0]
        anomaly_scores, anomaly_timesteps = detect_breakthroughs(model, test_ts, train_dataset)

        plt.figure(figsize=(14, 8))
        
        plt.subplot(3, 1, 1)
        plt.plot(test_ts[:, 1])
        plt.ylabel('Velocity')
        plt.title(f'Test Time Series ({name})')
        
        plt.subplot(3, 1, 2)
        plt.plot(anomaly_scores)
        plt.axhline(y=3.0, color='r', linestyle='--', label='Threshold (3σ)')
        plt.ylabel('Max Anomaly Score (σ)')
        plt.legend()
        
        plt.subplot(3, 1, 3)
        plt.scatter(range(len(anomaly_timesteps)), anomaly_timesteps, alpha=0.5, s=1)
        plt.ylabel('Anomaly Timestep in Horizon')
        plt.xlabel('Time Step')
        plt.ylim(-1, PREDICTION_HORIZON)
        
        plt.tight_layout()
        plt.savefig(f"{BASE_DIR}/nn_plots/{name}_breakthrough_detection.png")
        plt.close()

        # Multi-step prediction visualization
        model.eval()
        plot_ts = val_ts[min(2, len(val_ts)-1)]
        
        x_norm = (plot_ts - train_dataset.mean) / train_dataset.std
        
        # Take one sample for detailed visualization
        sample_idx = len(x_norm) // 2
        x_sample = x_norm[sample_idx:sample_idx + WINDOW_SIZE]
        x_sample_tensor = torch.tensor(x_sample, dtype=torch.float32).unsqueeze(0).to(DEVICE)
        
        with torch.no_grad():
            pred_mean_norm, pred_logvar_norm = model(x_sample_tensor)
            pred_std_norm = torch.exp(0.5 * pred_logvar_norm)
        
        pred_mean_norm = pred_mean_norm.cpu().numpy().flatten()
        pred_std_norm = pred_std_norm.cpu().numpy().flatten()
        
        # Denormalize
        v_mean = train_dataset.mean[1]
        v_std = train_dataset.std[1]
        pred_mean = pred_mean_norm * v_std + v_mean
        pred_std = pred_std_norm * v_std
        
        # Ground truth
        gt_sequence = plot_ts[sample_idx + WINDOW_SIZE : sample_idx + WINDOW_SIZE + PREDICTION_HORIZON, 1]
        
        plt.figure(figsize=(12, 6))
        t_horizon = np.arange(PREDICTION_HORIZON)
        
        plt.plot(t_horizon, gt_sequence, 'o-', label='Ground Truth', color='black', linewidth=2)
        plt.plot(t_horizon, pred_mean, 's--', label='Predicted Mean', linewidth=2)
        plt.fill_between(t_horizon, 
                        pred_mean - 2*pred_std, 
                        pred_mean + 2*pred_std, 
                        alpha=0.3, label='±2σ Confidence')
        
        plt.xlabel('Steps into Future')
        plt.ylabel('Velocity')
        plt.title(f'Multi-Step Velocity Prediction ({name})')
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig(f"{BASE_DIR}/nn_plots/{name}_multistep_prediction.png")
        plt.close()

        # Full sequence prediction (like original script)
        # Use first prediction from each window, sliding stride=1
        model.eval()
        plot_ts_full = val_ts[min(2, len(val_ts)-1)]
        
        x_norm_full = (plot_ts_full - train_dataset.mean) / train_dataset.std
        inputs_full = []
        for i in range(0, len(x_norm_full) - WINDOW_SIZE - PREDICTION_HORIZON + 1, 1):  # stride=1 for dense prediction
            window = x_norm_full[i:i + WINDOW_SIZE]
            inputs_full.append(window)
        
        if len(inputs_full) > 0:
            inputs_full = torch.tensor(np.stack(inputs_full), dtype=torch.float32).to(DEVICE)
            
            with torch.no_grad():
                pred_mean_norm_full, pred_logvar_norm_full = model(inputs_full)
                pred_std_norm_full = torch.exp(0.5 * pred_logvar_norm_full)
            
            # Take only the FIRST prediction from each window (prediction[:, 0])
            pred_mean_norm_full = pred_mean_norm_full[:, 0].cpu().numpy()  # Shape: (num_windows,)
            pred_std_norm_full = pred_std_norm_full[:, 0].cpu().numpy()
            
            # Denormalize
            pred_mean_full = pred_mean_norm_full * v_std + v_mean
            pred_std_full = pred_std_norm_full * v_std
            
            # Ground truth: first timestep after each window
            gt_velocity_full = plot_ts_full[WINDOW_SIZE:WINDOW_SIZE + len(pred_mean_full), 1]
            t_pred_full = np.arange(len(pred_mean_full))
            
            plt.figure(figsize=(14, 6))
            plt.plot(t_pred_full, gt_velocity_full, label="Ground Truth Velocity", color="black", linewidth=1.5)
            plt.plot(t_pred_full, pred_mean_full, label="Predicted Mean (1-step ahead)", linestyle="--", linewidth=2)
            ci_scale = 2.0
            plt.fill_between(t_pred_full, 
                           pred_mean_full - ci_scale * pred_std_full, 
                           pred_mean_full + ci_scale * pred_std_full, 
                           alpha=0.3, label=f"±{ci_scale}σ Confidence")
            plt.xlabel("Time Step")
            plt.ylabel("Velocity")
            plt.title(f"Full Sequence 1-Step-Ahead Prediction ({name})")
            plt.legend()
            plt.grid(True)
            plt.tight_layout()
            plt.savefig(f"{BASE_DIR}/nn_plots/{name}_full_sequence_prediction.png")
            plt.close()

        print(f"Saved plots for {name}")