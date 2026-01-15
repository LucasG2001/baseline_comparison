"""
Change point detection on displacement from JSON-lines robot log data.

Algorithm:
- Binary Segmentation (Scott & Knott, 1974)
- Implementation via ruptures
- Defaults aligned with Killick & Eckley (2014)

Input format:
- One JSON object per line
- Each object contains a scalar field: "displacement"
"""

import json
from typing import List, Optional
import numpy as np
import ruptures as rpt
from plot_changepoints import plot_displacement_with_changepoints

# ------------------------------------------------------------
# Data loading
# ------------------------------------------------------------

def load_position_desired_norm_from_jsonl(path: str) -> np.ndarray:
    """
    Load absolute position (Euclidean norm) of position_desired
    from a JSON-lines file.
    """
    position_norm = []

    with open(path, "r") as f:
        initial_position = {"x": 0, "y": 0, "z": 0}
        for line_num, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            if line_num == 1:
                initial_position = json.loads(line)["ee_pose"]["position"]
                print(initial_position)
            try:
                record = json.loads(line)
                pos = record["ee_pose"]["position"]
                vel = record["velocity_desired"]
                norm = np.sqrt(
                    (initial_position["x"]- pos["x"])**2 
                    +  (initial_position["y"]- pos["y"])**2 
                    +  (initial_position["z"]- pos["z"])**2 
                )
                # position_norm.append(norm*(-1))
                position_norm.append(vel)

            except (json.JSONDecodeError, KeyError) as e:
                raise ValueError(
                    f"Error parsing line {line_num}: {e}"
                )

    if len(position_norm) == 0:
        raise ValueError("No position_desired data found.")

    return np.asarray(position_norm, dtype=float)


# ------------------------------------------------------------
# Change point detection
# ------------------------------------------------------------

def detect_change_points(
    signal: np.ndarray,
    min_segment_length: int = 5,
    n_bkps: Optional[int] = None,
    penalty: Optional[float] = None,
) -> List[int]:
    """
    Detect change points using Binary Segmentation.

    Parameters
    ----------
    signal : np.ndarray
        1D displacement signal
    min_segment_length : int
        Minimum samples per segment
    n_bkps : int, optional
        Fixed number of change points
    penalty : float, optional
        Penalty for automatic selection

    Returns
    -------
    List[int]
        Indices of detected change points
    """
    if n_bkps is None and penalty is None:
        raise ValueError("Specify either n_bkps or penalty.")

    signal = signal.reshape(-1, 1)

    algo = rpt.Binseg(
        model="l2",                 
        min_size=min_segment_length,
        jump=1,
    ).fit(signal)

    if n_bkps is not None:
        bkps = algo.predict(n_bkps=n_bkps)
    else:
        bkps = algo.predict(pen=penalty)

    # Remove final endpoint
    return bkps[:-1]


# ------------------------------------------------------------
# Example usage
# ------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Binary Segmentation change point detection on displacement"
    )
    parser.add_argument("input", nargs="?", help="Path to JSON-lines file", 
                        default="curated_data_manual/16_10_2025/participant_2/run_1/participant_2_robot_log_2025_10_16_180427_run1.json")
    parser.add_argument("--n_bkps", type=int, help="Number of change points", default=4)
    parser.add_argument("--penalty", type=float, help="Penalty value", default= 10)
    parser.add_argument("--min_segment_length", type=int, default=100)
    parser.add_argument("--plot", type=bool, default=True)

    args = parser.parse_args()

    displacement = load_position_desired_norm_from_jsonl(args.input)

    change_points = detect_change_points(
        displacement,
        min_segment_length=args.min_segment_length,
        n_bkps=args.n_bkps,
        penalty=args.penalty,
    )

    print("Detected change points (indices):")
    for cp in change_points:
        print(cp)
    
    if args.plot:
        plot_displacement_with_changepoints(displacement, change_points)


