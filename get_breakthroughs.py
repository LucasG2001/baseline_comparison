import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
import re
import os
from change_point_detection import detect_change_points
from pathlib import Path
import csv
import pandas as pd

with open("curated_data_manual/length_differences_summary.json", "r") as f:
        LENGTH_DIFF_DATA = json.load(f)

MODE = "manual"

LATENCY_FILE = "time_delays.json"

def load_json_log(json_path):
    """Load JSON log file with one JSON object per line."""
    data = []
    with open(json_path, 'r') as f:
        for line in f:
            line = line.strip()
            if line:
                data.append(json.loads(line))
    return data

def load_participant_data(csv_path):
    """Load participant data from CSV."""
    return pd.read_csv(csv_path)

def calculate_position_norm(pos):
    """Calculate Euclidean norm of position."""
    return np.sqrt(pos['x']**2 + pos['y']**2 + pos['z']**2)

def find_all_logs(base_path):
    """
    Find all log files in the directory structure.
    
    Expected structure: curated_data/DD_MM_YYYY/participant_i/run_x/log.json
    
    Returns:
    --------
    List of tuples: (log_path, date_folder, participant_id, run_number)
    """
    base_path = Path(base_path)
    log_files = []
    
    # Find all date folders (DD_MM_YYYY pattern)
    date_pattern = re.compile(r'\d{2}_\d{2}_\d{4}')
    
    if not base_path.exists():
        print(f"Warning: Base path {base_path} does not exist")
        return log_files
    
    for date_folder in base_path.iterdir():
        if not date_folder.is_dir():
            continue
        
        # Check if folder name matches date pattern
        if not date_pattern.match(date_folder.name):
            continue
        
        # Look for participant folders
        for participant_folder in date_folder.iterdir():
            if not participant_folder.is_dir():
                continue
            
            # Extract participant ID
            participant_match = re.search(r'participant_(\d+)', participant_folder.name)
            if not participant_match:
                continue
            participant_id = int(participant_match.group(1))
            
            # Look for run folders
            for run_folder in participant_folder.iterdir():
                if not run_folder.is_dir():
                    continue
                
                # Extract run number
                run_match = re.search(r'run_(\d+)', run_folder.name)
                if not run_match:
                    continue
                run_number = int(run_match.group(1))
                
                # Look for all .json files in run folder
                for json_file in run_folder.glob('*.json'):
                    log_files.append((json_file, date_folder.name, participant_id, run_number))
    
    return sorted(log_files, key=lambda x: (x[2], x[3]))  # Sort by participant, then run

def find_breakthrough_events(log_path, penetration_depth_mm, participant_id, run_number, mode = MODE):
    """
    Find breakthrough events: real breakthrough, trigger point, and max plunge depth.
    
    Parameters:
    -----------
    log_path : path to json
        path of JSON log entries
    penetration_depth_mm : float
        Expected penetration depth in mm (from CSV)
    participant_id : int
        Participant ID
    run_number : int
        Run number (1, 2, or 3)
    mode : string
        position for positional changepoint detection or velocity to get cp's based on vel
    
    Returns:
    --------
    dict with breakthrough analysis results
    """
    log_data = load_json_log(log_path)
    
    # Convert penetration depth from mm to m
    penetration_depth_m = penetration_depth_mm / 1000.0
    
    # Extract data from log
    timestamps = np.arange(len(log_data))  # Assuming constant dt
    positions = []
    triggers = []
    # Extract desired velocities and compute magnitude
    velocities_desired = []

    for entry in log_data:
        ee_pos = entry['ee_pose']['position']
        positions.append(calculate_position_norm(ee_pos))
        triggers.append(entry.get('trigger', 0))
        vel = entry.get('velocity_desired', 0)
        velocities_desired.append(abs(vel))
    
    velocities_desired_norm = np.array(velocities_desired)
    # get changepoints from velocity
    velocity_changepoints = detect_change_points(velocities_desired_norm, min_segment_length=25, n_bkps=4)
    #
    # get manually segmented breakthroughs
    if mode == "manual":
        manual_json_bkpt_index = 0
        folder = os.path.dirname(log_path)
        print(folder)
        relative_diff = LENGTH_DIFF_DATA["participant_" + str(participant_id)]["Run" + str(run_number)]["relative_diff"]
        for rgb_file in Path(folder).glob('*.png'):
            parts = rgb_file.name.split("_")
            svo_index = int(parts[2])
            print(f'svo index is {svo_index}')
            svo_time_sec = (svo_index/30)
            manual_json_bkpt_index = int((svo_time_sec*(1000))/(1+relative_diff))
            print(f"manual json breakpoint index equivalent {int(manual_json_bkpt_index)}")
        
    # ----------------------------------
    positions = np.array(positions)
    triggers = np.array(triggers)
    
    # Get initial position (first measurement)
    initial_pos = positions[0]
    
    # Calculate relative plunge depth (absolute value of displacement from initial)
    plunge_depths = np.abs(positions - initial_pos)
    
    # Find trigger point (first time trigger becomes 1)
    trigger_indices = np.where(triggers == 1)[0]
    if len(trigger_indices) == 0:
        trigger_idx = None
        print(f"Warning: No trigger found for Participant {participant_id}, Run {run_number}")
    else:
        trigger_idx = trigger_indices[0]
    
    # Find max plunge depth
    max_plunge_idx = np.argmax(plunge_depths)
    max_plunge_depth = plunge_depths[max_plunge_idx]
    
    # Find real breakthrough point
    # Real breakthrough = position where plunge depth equals (max_plunge - penetration_depth)
    target_depth = max_plunge_depth - penetration_depth_m
    
    # Find the index where plunge depth first reaches or exceeds the target depth
    breakthrough_candidates = np.where(plunge_depths >= target_depth)[0]
    if len(breakthrough_candidates) == 0:
        real_breakthrough_idx = 0
        print(f"Warning: Could not find real breakthrough for Participant {participant_id}, Run {run_number}")
    else:
        real_breakthrough_idx = int(breakthrough_candidates[0])
    
    if mode == "velocity":
        real_breakthrough_idx = velocity_changepoints[-1]
        
    elif mode == "manual":
        real_breakthrough_idx = manual_json_bkpt_index
    
    # Calculate delays (in timesteps, assuming constant dt)
    if trigger_idx is not None:
        delay_trigger_to_real = trigger_idx - real_breakthrough_idx
        delay_trigger_to_max = max_plunge_idx - trigger_idx
    else:
        delay_trigger_to_real = None
        delay_trigger_to_max = None # assume no trigger
    # account for early triggers
    if delay_trigger_to_real < 0:
        print(f"detected early trigger at participant {participant_id} and run {run_number}")
        real_breakthrough_idx = None
        delay_trigger_to_real = None
        delay_trigger_to_max = None # assume no trigger
    
    results = {
        'timestamps': timestamps,
        'positions': positions,
        'plunge_depths': plunge_depths,
        'initial_pos': initial_pos,
        'real_breakthrough_idx': real_breakthrough_idx,
        'trigger_idx': trigger_idx,
        'max_plunge_idx': max_plunge_idx,
        'real_breakthrough_depth': plunge_depths[real_breakthrough_idx],
        'max_plunge_depth': max_plunge_depth,
        'penetration_depth_m': penetration_depth_m,
        'delay_trigger_to_real': delay_trigger_to_real,
        'delay_trigger_to_max': delay_trigger_to_max,
        'velocities_desired_norm': velocities_desired_norm,
    }
    
    return results

def plot_breakthrough_analysis(results, participant_info, save_path=None, show_plot=True):
    """
    Updated plot:
    - Top: Desired velocity magnitude over time
    - Bottom: Plunge depth over time (mm)
    - Marks real breakthrough, trigger, and max plunge with vertical lines and timestamp annotations
    """
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    timestamps = results['timestamps']

    # Extract desired velocities (assuming they exist in the original log_data passed externally or stored)
    # NOTE: We need access to velocities_desired. Since it's not in results yet, we'll assume log_data is available
    # If you call this function, make sure to pass log_data or modify find_breakthrough_events to include velocities.

    # === TEMPORARY WORKAROUND: You must modify find_breakthrough_events to also return velocities ===
    # For now, I'll assume you will add 'velocities_desired_norm' to results.
    # See note below on how to fix this properly.

    # Placeholder - this will fail unless you update find_breakthrough_events
    velocities_norm = results.get('velocities_desired_norm', None)
    if velocities_norm is None:
        raise ValueError("velocities_desired_norm not found in results. Please update find_breakthrough_events.")

    plunge_depths_mm = results['plunge_depths'] * 1000  # to mm

    # Top plot: Velocity magnitude
    ax1.plot(timestamps, velocities_norm, 'b-', linewidth=1.5, label='Desired velocity magnitude')
    ax1.set_ylabel('Velocity magnitude [m/s]', fontsize=12)
    ax1.set_title(f'Participant {participant_info["id"]} ({participant_info["name"]}), '
                  f'Run {participant_info["run_number"]} - Desired Velocity', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Bottom plot: Plunge depth
    ax2.plot(timestamps, plunge_depths_mm, 'b-', linewidth=1.5, label='Plunge depth')
    ax2.plot([], [], ' ', label=f'Penetration depth: {participant_info["penetration_depth_mm"]:.2f} mm')
    ax2.set_xlabel('Time step', fontsize=12)
    ax2.set_ylabel('Plunge depth [mm]', fontsize=12)
    ax2.set_title('Plunge Depth Over Time', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3)

    # Mark the three key events on BOTH axes
    events = [
        ('real_breakthrough_idx', 'Real breakthrough', 'green'),
        ('trigger_idx', 'Trigger', 'red'),
        ('max_plunge_idx', 'Max plunge', 'magenta')
    ]

    for idx_key, label, color in events:
        idx = results.get(idx_key)
        if idx is not None and idx < len(timestamps):
            ts = timestamps[idx]
            # Vertical line on both subplots
            ax1.axvline(x=ts, color=color, linestyle='--', alpha=0.7)
            ax2.axvline(x=ts, color=color, linestyle='--', alpha=0.7)

            # Annotate timestamp on top plot
            vel_at_event = velocities_norm[idx]
            ax1.annotate(f'{label}\n@t={ts}',
                         xy=(ts, vel_at_event),
                         xytext=(10, 10), textcoords='offset points',
                         color=color, fontsize=10, fontweight='bold',
                         bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.2),
                         arrowprops=dict(arrowstyle='->', color=color, alpha=0.6))

            # Annotate on bottom plot
            depth_at_event = plunge_depths_mm[idx]
            ax2.annotate(f'{label}\n@t={ts}',
                         xy=(ts, depth_at_event),
                         xytext=(10, -15 if color == 'green' else 10), textcoords='offset points',
                         color=color, fontsize=10, fontweight='bold',
                         bbox=dict(boxstyle="round,pad=0.3", facecolor=color, alpha=0.2),
                         arrowprops=dict(arrowstyle='->', color=color, alpha=0.6))

    # Legends
    ax1.legend(loc='upper right', fontsize=10)
    ax2.legend(loc='best', fontsize=10)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    if show_plot:
        plt.show()
    else:
        plt.close(fig)

def save_analysis_results(all_results, output_path):
    """
    Save analysis results to text file.
    
    Parameters:
    -----------
    all_results : list
        List of result dictionaries
    output_path : str or Path
        Path to save the results
    """
    with open(output_path, 'w') as f:
        f.write("="*80 + "\n")
        f.write("BREAKTHROUGH DETECTION ANALYSIS RESULTS\n")
        f.write("="*80 + "\n\n")
        
        for result in all_results:
            f.write(f"Participant ID: {result['participant_id']}\n")
            f.write(f"Run Number: {result['run_number']}\n")
            f.write(f"Date Folder: {result['date_folder']}\n")
            f.write(f"Penetration Depth (from CSV): {result['penetration_depth_mm']:.2f} mm\n")
            f.write(f"\n")
            f.write(f"Real Breakthrough Timestep: {result['real_breakthrough_idx']}\n")
            
            if result['trigger_idx'] is not None:
                f.write(f"Trigger Timestep: {result['trigger_idx']}\n")
                f.write(f"Delay (Real Breakthrough → Trigger): {result['delay_trigger_to_real']} timesteps\n")
            else:
                f.write(f"Trigger: NOT FOUND\n")
                f.write(f"Delay (Real Breakthrough → Trigger): N/A\n")
            
            f.write(f"Max Plunge Timestep: {result['max_plunge_idx']}\n")
            f.write(f"Max Plunge Depth: {result['max_plunge_depth']*1000:.2f} mm\n")
            
            if result['delay_trigger_to_max'] is not None:
                f.write(f"Delay (Trigger → Max Plunge): {result['delay_trigger_to_max']} timesteps\n")
            else:
                f.write(f"Delay (Trigger → Max Plunge): N/A\n")
            
            f.write("\n" + "-"*80 + "\n\n")
    
    print(f"\nAnalysis results saved to {output_path}")

def process_all_logs(base_path, csv_path, output_dir=None, plot_all=True):
    """
    Process all logs found in the directory structure.
    
    Parameters:
    -----------
    base_path : str
        Base path to curated_data folder
    csv_path : str
        Path to CSV file with participant data
    output_dir : str, optional
        Directory to save output files. If None, uses current directory
    plot_all : bool, optional
        If True, generate plots for all participants/runs. Default is True.
    """
    # Load participant data
    participant_df = load_participant_data(csv_path)
    
    # Find all logs
    log_files = find_all_logs(base_path)
    
    if len(log_files) == 0:
        print("No log files found!")
        return
    
    print(f"\nFound {len(log_files)} log files")
    print("="*80)
    
    # Set output directory
    if output_dir is None:
        output_dir = Path(".")
    else:
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create plots subdirectory
    plots_dir = output_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    
    # Process all logs
    all_results = []
    
    sp_columns = {1: 'SP1 [mm]', 2: 'SP2 [mm]', 3: 'SP3 [mm]'}
    
    for log_path, date_folder, participant_id, run_number in log_files:
        print(f"\nProcessing: Participant {participant_id}, Run {run_number} ({date_folder})")
        
        # Get participant data
        participant_row = participant_df[participant_df['ID'] == participant_id]
        if len(participant_row) == 0:
            print(f"  Warning: Participant {participant_id} not found in CSV, skipping")
            continue
        
        # Get penetration depth
        if run_number not in sp_columns:
            print(f"  Warning: Invalid run number {run_number}, skipping")
            continue
        
        penetration_depth_mm = participant_row[sp_columns[run_number]].values[0]
        participant_name = participant_row['Name'].values[0]
        
        # Load and analyze log
        try:
            results = find_breakthrough_events(log_path, penetration_depth_mm, 
                                             participant_id, run_number)
            
            # Store results with metadata
            result_dict = {
                'participant_id': participant_id,
                'run_number': run_number,
                'date_folder': date_folder,
                'penetration_depth_mm': penetration_depth_mm,
                'real_breakthrough_idx': results['real_breakthrough_idx'],
                'trigger_idx': results['trigger_idx'],
                'max_plunge_idx': results['max_plunge_idx'],
                'max_plunge_depth': results['max_plunge_depth'],
                'delay_trigger_to_real': results['delay_trigger_to_real'],
                'delay_trigger_to_max': results['delay_trigger_to_max']
            }
            all_results.append(result_dict)
            
            print(f"  ✓ Processed successfully")
            
            # Generate plot if plot_all is True
            if plot_all:
                participant_info = {
                    'id': participant_id,
                    'name': participant_name,
                    'run_number': run_number,
                    'penetration_depth_mm': penetration_depth_mm
                }
                plot_path = plots_dir / f"breakthrough_P{participant_id}_R{run_number}.png"
                
                # Save plot without showing it
                plot_breakthrough_analysis(results, participant_info, plot_path, show_plot=False)
                print(f"  📊 Plot saved: {plot_path}")
        
        except Exception as e:
            print(f"  ✗ Error processing log: {e}")
            continue
    
    # Save all results to text file
    output_file = output_dir / "breakthrough_analysis_results.txt"
    save_analysis_results(all_results, output_file)
    
    print("\n" + "="*80)
    print(f"Analysis complete! Processed {len(all_results)} logs successfully.")
    print("="*80)
    
    return all_results

def to_json_safe(obj):
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, dict):
        return {k: to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [to_json_safe(v) for v in obj]
    return obj


# Example usage:
if __name__ == "__main__":
    # Specify your paths
    base_path = "curated_data_manual"  # Base path containing date folders
    csv_path = "sp_values.csv"  # Path to CSV file
    output_dir = "analysis_results"  # Output directory for results
    
    # Process all logs and generate all plots
    results = process_all_logs(
        base_path=base_path,
        csv_path=csv_path,
        output_dir=output_dir,
        plot_all=True  # Generate plots for all participants and runs
    )

    json_safe_results = to_json_safe(results)
    with open(LATENCY_FILE, "w") as f:
        json.dump(json_safe_results, f, indent=2)
    print(f"saved all time delays to {LATENCY_FILE}")