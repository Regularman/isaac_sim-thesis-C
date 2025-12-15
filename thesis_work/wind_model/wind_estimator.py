import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from thesis_work.wind_model.wind import Wind
from tqdm import tqdm
import matplotlib.pyplot as plt
import statistics
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import torch.multiprocessing as mp
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
import time
from torch.nn.utils.rnn import pad_packed_sequence
import os
import math
import gc

'''
Optimized Hyperparameter settings for better GPU utilization
'''
WINDOW_SIZE = 180
INPUT_SIZE = 18 ## To change here to 19 ## Removed the drone states
HIDDEN_DIM = 32
LR = 0.0001
BATCH_SIZE = 512  # Increased for better GPU utilization
NUM_WORKERS = 32  # For DataLoader parallelization
PREFETCH_FACTOR = 8  # For DataLoader optimization
HANDOFF_ITERATIONS = 30

# Device configuration
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

class LSTM_wind_estimator(nn.Module):
    def __init__(self, hidden_dim=HIDDEN_DIM, input_size=INPUT_SIZE, num_layers=7, dropout=0.1):
        super(LSTM_wind_estimator, self).__init__()
        self.hidden_dim = hidden_dim
        self.input_size = input_size
        self.num_layers = num_layers
        
        # Enhanced LSTM with multiple layers and dropout
        self.lstm = nn.LSTM(
            input_size=input_size, 
            hidden_size=hidden_dim, 
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(in_features=hidden_dim, out_features=hidden_dim)
        self.linear2 = nn.Linear(in_features=hidden_dim, out_features=3)
        self.relu = nn.ReLU()

    def forward(self, window):
        # window shape: (batch_size, sequence_length, input_size)
        lstm_out, _ = self.lstm(window)
        # Apply dropout before final layer
        lstm_out = self.dropout(lstm_out)
        # Only take the last timestep output
        lin_out = self.linear(lstm_out[:, -1, :])
        lin_out = self.relu(lin_out)
        lin_out = self.dropout(lin_out)
        
        lin_out = self.linear(lin_out)
        lin_out = self.relu(lin_out)
        lin_out = self.dropout(lin_out)
        
        lin_out = self.linear(lin_out)
        lin_out = self.relu(lin_out)
        lin_out = self.dropout(lin_out)
        
        velocity_space = self.linear2(lin_out)
        return velocity_space

def create_sliding_windows_vectorized(data, window_size):
    """
    Vectorized sliding window creation using unfold operation
    Much faster than the original loop-based approach
    """
    # data shape: (sequence_length, features)
    sequence_length, num_features = data.shape
    
    if sequence_length < window_size:
        raise ValueError(f"Sequence length {sequence_length} is less than window size {window_size}")
    
    # Use unfold to create sliding windows efficiently
    # This creates a view of the data without copying
    windows = data.unfold(0, window_size, 1)  # (num_windows, features, window_size)
    windows = windows.permute(0, 2, 1)  # (num_windows, window_size, features)
    
    return windows

def generate_training_batch(observations, infos, step_count, device):

    inputs = []
    targets = []
    
    num_envs, _, _ = observations.shape
    max_starts = step_count - WINDOW_SIZE - 2
    env_ids = torch.arange(num_envs, device=device)
    
    valid_mask = max_starts > 0
    env_ids = env_ids[valid_mask]
    max_starts = max_starts[valid_mask]
    
    t_idx = torch.cat([
    torch.arange(ms, device=device) for ms in max_starts
    ])
    env_idx = torch.repeat_interleave(env_ids, max_starts)
    
    time_window = t_idx[:, None] + torch.arange(WINDOW_SIZE, device=device)
    
    obs_win = observations[env_idx[:, None], time_window]
    
    # 4. Split observation components
    input_1 = obs_win[:, :, :6]
    input_2 = obs_win[:, :, 10:19]

    w, xq, yq, zq = obs_win[:, :, 6:10].unbind(-1)

    # 5. Quaternion → RPY (vectorised)
    roll = torch.atan2(
        2 * (w * xq + yq * zq),
        1 - 2 * (xq * xq + yq * yq)
    ) * 180 / math.pi
    roll = 0.2 * torch.atan(0.1 * roll)

    pitch = torch.asin(
        torch.clamp(2 * (w * yq - zq * xq), -1.0, 1.0)
    ) * 180 / math.pi
    pitch = 0.2 * torch.atan(0.1 * pitch)

    yaw = torch.atan2(
        2 * (w * zq + xq * yq),
        1 - 2 * (yq * yq + zq * zq)
    ) * 180 / math.pi

    rpy = torch.stack([roll, pitch, yaw], dim=-1)  # (N, W, 3)

    # 6. Final input tensor
    inputs = torch.cat([input_1, input_2, rpy], dim=-1)
    # (N, W, obs_dim)

    # 7. Targets
    target_t = t_idx + WINDOW_SIZE + 1
    targets = infos[env_idx, target_t]
    
    print(inputs.shape)
    print(targets.shape)
    return inputs, targets

def prepare_batch_data(episodes):
    """
    Prepare batched training data from multiple episodes
    """
    all_windows = []
    all_targets = []
    
    for training_data, wind_along in episodes:
        if len(training_data) <= WINDOW_SIZE:
            continue  # Skip episodes that are too short
            
        # Create sliding windows using vectorized approach
        windows = create_sliding_windows_vectorized(training_data, WINDOW_SIZE)
        targets = wind_along[WINDOW_SIZE:]
        
        # Ensure targets match windows
        min_len = min(len(windows), len(targets))
        windows = windows[:min_len]
        targets = targets[:min_len]
        
        all_windows.append(windows)
        all_targets.append(targets)
    
    if not all_windows:
        return None, None
    
    # Concatenate all windows and targets
    batch_windows = torch.cat(all_windows, dim=0)
    batch_targets = torch.cat(all_targets, dim=0)
    
    return batch_windows, batch_targets

def train_optimized(observations, infos, step_count, model, device, num_epoch=150):
    """
    Optimized training function with vectorization and parallelization
    """
    loss_function = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)  # Adam often works better than SGD
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, 'min', patience=10, factor=0.5)
    
    history = []
    best_loss = float('inf')

    # Enable mixed precision training for faster computation on modern GPUs
    # scaler = torch.amp.GradScaler('cuda') if device.type == 'cuda' else None
    scaler = torch.amp.GradScaler(device=device)
    
    print("Starting wind_estimator training...")
    start_time = time.time()
    
    # Generate batch of episodes - use fewer episodes but larger batches for efficiency
    batch_windows, batch_targets = generate_training_batch(observations=observations, infos=infos, step_count=step_count, device=device)
    
    if batch_windows is None:
        return
    # Create DataLoader for efficient batching
    # dataset = TensorDataset(batch_windows.cpu(), batch_targets.cpu())
    # dataset = TensorDataset(batch_windows, batch_targets)
    
    # loader = DataLoader(
    #     dataset, 
    #     batch_size=BATCH_SIZE, 
    #     shuffle=True, 
    #     num_workers=0,  # Set to 0 for CUDA tensors
    #     pin_memory=False  # Disable pin_memory for GPU tensors
    # )
    
    patience = 15
    for epoch in tqdm(range(num_epoch), desc="Training Progress"):
        model.train()
        epoch_start = time.time()
        epoch_loss = 0
        num_batches = 0
        
        N = batch_windows.size(0)
        indices = torch.randperm(N, device=device)

        for i in range(0, N, BATCH_SIZE):
            idx = indices[i:i+BATCH_SIZE]
            batch_x = batch_windows[idx]
            batch_y = batch_targets[idx]
            
            optimizer.zero_grad()
            
            if scaler is not None:
                # Mixed precision training
                with torch.amp.autocast('cuda'):
                    output = model(batch_x)
                    loss = loss_function(output.squeeze(), batch_y)
                
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                # Standard training
                output = model(batch_x)
                loss = loss_function(output.squeeze(), batch_y)
                loss.backward()
                optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
        
        avg_epoch_loss = (epoch_loss / max(num_batches, 1))
        history.append(avg_epoch_loss)
        
        # Learning rate scheduling
        scheduler.step(avg_epoch_loss)
        
        # Save best model
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            torch.save(model.state_dict(), './wind_estimator_best.mdl')
        
        epoch_time = time.time() - epoch_start
        # if epoch % 10 == 0:
        #     print(f"Epoch {epoch}: Loss = {avg_epoch_loss:.6f}, Time = {epoch_time:.2f}s")
    
    total_time = time.time() - start_time
    print(f"Training completed in {total_time:.2f} seconds")
    
    # Plot training history
    plt.figure(figsize=(10, 6))
    plt.plot(range(len(history)), history)
    plt.title("Training Loss Over Epochs (Optimized)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.yscale('log')
    plt.grid(True)
    i= 0
    while True:
        if os.path.exists(os.path.join("/home/rovteam/Desktop/Melvin/isaacsim-workingv2/IsaacLab/", "videos", "play", f"lstm_training_{i}.png")):
            i += 1
        else:
            plt.savefig(os.path.join("/home/rovteam/Desktop/Melvin/isaacsim-workingv2/IsaacLab/", "videos", "play", f"lstm_training_{i}.png"))
            break
    plt.close()
    
    del batch_windows
    del batch_targets
    del optimizer
    del scheduler
    del scaler

    gc.collect()
    return model

def eval_wind_optimized():
    """
    Optimized evaluation with batch processing
    """
    model = LSTM_wind_estimator(hidden_dim=HIDDEN_DIM, input_size=INPUT_SIZE).to(device)
    model.load_state_dict(torch.load('wind_estimator_best_most_recent.mdl', map_location=device))
    model.eval()

    print("Generating test data...")
    distance, wind, bearing, v_x, v_y, omega, pitch, action_left, action_right = eval(render=False, p_ground_truth = 1)
    
    # Prepare test data on CPU first, then move to GPU
    training_data = torch.stack([
        torch.tensor(distance, dtype=torch.float32),
        torch.tensor(bearing, dtype=torch.float32),
        torch.tensor(omega, dtype=torch.float32),
        torch.tensor(pitch, dtype=torch.float32),
        torch.tensor(np.array(v_x), dtype=torch.float32),
        torch.tensor(np.array(v_y), dtype=torch.float32),
        torch.tensor(action_left, dtype=torch.float32),
        torch.tensor(action_right, dtype=torch.float32)
    ], dim=-1).to(device)
    
    wind_along = wind[:, 0]
    wind_along_target = wind_along[WINDOW_SIZE:]

    # Create sliding windows vectorized
    testing_windows = create_sliding_windows_vectorized(training_data, WINDOW_SIZE)
    
    # Ensure target length matches windows
    min_len = min(len(testing_windows), len(wind_along_target))
    testing_windows = testing_windows[:min_len]
    wind_along_target = wind_along_target[:min_len]

    print("Running batch inference...")
    with torch.no_grad():
        # Batch inference instead of sequential
        batch_size = 1  # Process multiple windows at once
        wind_along_preds = []

        '''Low pass filtering'''
        PASS_FILTER_SIZE = 3
        sliding_window = []

        for i in range(0, len(testing_windows), batch_size):
            batch = testing_windows[i:i+batch_size]
            prediction = model(batch).cpu().numpy().flatten()
            if (len(sliding_window) > PASS_FILTER_SIZE and PASS_FILTER_SIZE != 0):
                prediction  = (sum(sliding_window[-PASS_FILTER_SIZE:]) + prediction)/(PASS_FILTER_SIZE + 1)
            sliding_window.append(prediction)
            wind_along_preds.extend(prediction)
    
    # Convert to numpy for plotting
    wind_along_preds = np.array(wind_along_preds)
    wind_along_target = np.array(wind_along_target)
    
    # Calculate error
    error_along = wind_along_preds - wind_along_target
    
    # Plotting
    plt.figure(figsize=(15, 10))
    
    plt.subplot(2, 1, 1)
    plt.plot(range(len(wind_along_preds)), wind_along_preds, color="black", alpha=0.7, label="Estimated wind", linewidth=1)
    plt.plot(range(len(wind_along_target)), wind_along_target, color="red", alpha=0.7, label="True wind", linewidth=1)
    plt.ylabel("Wind velocity magnitude (m/s)")
    plt.xlabel("Time (s)")
    plt.title("Wind Estimator Performance (Optimized)")
    plt.legend()
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 1, 2)
    plt.plot(range(len(error_along)), error_along, color="black", alpha=0.7, linewidth=1)
    plt.ylabel("Error (m/s)")
    plt.xlabel("Time (s)")
    plt.title(f"Wind Estimator Error - Mean: {np.mean(error_along):.4f}, Std: {np.std(error_along):.4f}")
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()
    
    print(f"Mean Absolute Error: {np.mean(np.abs(error_along)):.4f}")
    print(f"Root Mean Square Error: {np.sqrt(np.mean(error_along**2)):.4f}")

if __name__ == "__main__":
    print("=== Optimized Wind Estimator ===")
