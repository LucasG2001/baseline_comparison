import json
import math
import matplotlib.pyplot as plt
import statistics as stats
import shutil
import os

"""
This script computes the time delay histogram of the Gaussian Algorithm 
"""
# -----------------------------
# USER CONFIGURATION
# -----------------------------
WRITE_TRAINING_DATA = False # wether to write training data files (if False, only caluclate histogram)
BASE_DIR = "curated_data_manual"
OUTPUT_DIR = "training_data_raw" # store training logs
os.makedirs(OUTPUT_DIR, exist_ok=True)
JSON_SAMPLING_FREQ = 1000
json_path = "time_delays.json"

# List of (participant_id, run_number) tuples to EXCLUDE
# We need to exclude those indices because of early trigger, i.e. the data has no breakthoughs
# momentarily also exclude not triggers
exclude = {
    # early trigger
     #(27, 2),   # example: exclude participant 27, run 2
     #(21, 2),
     #(19, 3),
    # # no trigger
     # (25, 2),
     (24, 1), # something went wrong in these two runs..
     (24, 2),
}

# -----------------------------
# LOAD DATA
# -----------------------------

with open(json_path, "r") as f:
    data = json.load(f)

# -----------------------------
# FILTER DATA
# -----------------------------

filtered = [
    entry for entry in data
    if (entry["participant_id"], entry["run_number"]) not in exclude
]

if WRITE_TRAINING_DATA:
    logfiles = []
    print(type(filtered[0]))

    for data_dict in filtered:
        run_dir = os.path.join(
            BASE_DIR,
            data_dict["date_folder"],
            f"participant_{data_dict['participant_id']}",
            f"run_{data_dict['run_number']}",
        )

        # find any json file in the run directory
        json_files = [f for f in os.listdir(run_dir) if f.endswith(".json")]
        svo_files = [f for f in os.listdir(run_dir) if f.endswith(".svo2")]
        if not json_files:
            print(f"No JSON found in {run_dir}")
            continue

        src_path = os.path.join(run_dir, json_files[0])
        # get the drilling angle
        svo_info = svo_files[0].split("_")
        drilling_angle = svo_info[2]
        bone_type = svo_info[1]
        reformatted_entries = []

        # -----------------------------
        # READ JSON LINES
        # -----------------------------
        with open(src_path, "r") as f:
            for line_num, line in enumerate(f, start=1):
                line = line.strip()
                if not line:
                    continue

                try:
                    entry = json.loads(line)
                except json.JSONDecodeError as e:
                    print(f"Skipping malformed line {line_num} in {src_path}")
                    continue

                # append metadata (trigger idx and breakthrough idx should be none if no or early trigger resp.)
                entry["real_breakthrough_idx"] = data_dict["real_breakthrough_idx"]
                entry["soft_tissue_penetration_mm"] = data_dict["penetration_depth_mm"]
                entry["drilling_angle"] = drilling_angle
                entry["bone_type"] = bone_type


                reformatted_entries.append(entry)

        # -----------------------------
        # WRITE PRETTY JSON ARRAY
        # -----------------------------
        out_name = (
            f"participant_{data_dict['participant_id']}_"
            f"run_{data_dict['run_number']}.json"
        )
        out_path = os.path.join(OUTPUT_DIR, out_name)

        with open(out_path, "w") as f:
            json.dump(reformatted_entries, f, indent=2)

        print(f"Wrote {len(reformatted_entries)} entries → {out_path}")

    if not filtered:
        raise ValueError("No data left after filtering!")

# -----------------------------
# EXTRACT VALUES
# -----------------------------

delay_trigger_to_real = []
delay_trigger_to_max = []

# only append succesful data to compute the time delay statistics (the failure modes will be considered separately)
for entry in filtered:
    time_delay = entry["delay_trigger_to_real"]
    controller_delay = entry["delay_trigger_to_max"]
    has_breakthrough = entry["real_breakthrough_idx"]
    if time_delay and controller_delay and has_breakthrough: # normal breakthrough detected (both are not none)
        if time_delay < 500 and controller_delay < 500: # sanity check
            controller_delay = 15 if controller_delay > 100 else controller_delay
            delay_trigger_to_real.append(time_delay/ JSON_SAMPLING_FREQ)
            delay_trigger_to_max.append(controller_delay/ JSON_SAMPLING_FREQ)
    else: # at least one of both are none
        print("detected unsuccessful attempt")
        continue



# -----------------------------
# STATISTICS
# -----------------------------

def mean_std(values):
    mean = sum(values) / len(values)
    var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
    std = math.sqrt(var)
    median = stats.median(values)
    return median, mean, std

median_real, mean_real, std_real = mean_std(delay_trigger_to_real)
median_max, mean_max, std_max = mean_std(delay_trigger_to_max)

print("delay_trigger_to_real:")
print(f"  mean = {mean_real:.2f} seconds")
print(f"  std  = {std_real:.2f} seconds")
print(f"  median  = {median_real:.2f} seconds")

print("\ndelay_trigger_to_max:")
print(f"  mean = {mean_max:.2f} seconds")
print(f"  std  = {std_max:.2f} seconds")
print(f"  median  = {median_max:.2f} seconds")
# -----------------------------
# HISTOGRAMS
# -----------------------------

plt.figure()
plt.hist(delay_trigger_to_real, bins=20)
plt.xlabel("delay_trigger_to_real (seconds)")
plt.ylabel("count")
plt.title("Histogram: delay_trigger_to_real")

plt.figure()
plt.hist(delay_trigger_to_max, bins=20)
plt.xlabel("delay_trigger_to_max (seconds)")
plt.ylabel("count")
plt.title("Histogram: delay_trigger_to_max")

plt.show()
