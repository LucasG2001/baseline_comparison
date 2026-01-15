import os
import re
import json
from datetime import datetime
import pyzed.sl as sl
import csv
from collections import defaultdict


"""
This script compares the length in seconds between the json logs and the svo logs
"""

CURATED_DIR = "curated_data_manual" # source
OUTPUT_FILE = "log_comparison_report.txt" # log
JSON_PATH = os.path.join(CURATED_DIR, "length_differences_real.json") # time differences
LOGMODE = "real"

# -----------------------------
# Helpers
# -----------------------------



def parse_json_filename(name):
    """
    Extract participant, datetime, and run from:
    participant_N_robot_log_year_month_day_HHMMSS_runX.json
    """
    match = re.search(
        r"participant_(\d+)_robot_log_(\d{4})_(\d{2})_(\d{2})_(\d{6})_run(\d+)\.json",
        name
    )
    if not match:
        print("no match for ", name)
        return None
    
    participant, yyyy, mm, dd, hhmmss, run = match.groups()
    hh = hhmmss[:2]
    mi = hhmmss[2:4]
    sec = hhmmss[4:6]
    dt = datetime.strptime(f"{yyyy}{mm}{dd}{hh}{mi}{sec}", "%Y%m%d%H%M%S")
    return int(participant), int(run), dt


def parse_svo_filename(name):
    """
    Extract run and datetime from:
    RunX_Bone_angle_YYYYMMDD_HHMMSS.svo2
    """
    match = re.search(
        r"Run(\d+)_.*_(\d{8})_(\d{6})\.svo2",
        name
    )
    if not match:
        return None
    
    run, ymd, hms = match.groups()
    dt = datetime.strptime(f"{ymd}{hms}", "%Y%m%d%H%M%S")
    return int(run), dt


def json_length_seconds(json_path, freq=1000):
    """Calculate length of JSON log file"""
    n_entries = 0
    with open(json_path, "r") as f:
        for line in f:
            if line.strip():
                n_entries += 1
    
    length_sec = n_entries / freq
    return length_sec, n_entries


def svo_length_seconds(svo_path, mode="nominal"):
    """
    Calculate length of SVO2 file
    mode : string -> if "nominal" use 30 fps, elif "real" real framerate
    """
    init = sl.InitParameters()
    init.set_from_svo_file(svo_path)
    init.svo_real_time_mode = False
    
    zed = sl.Camera()
    runtime = sl.RuntimeParameters()
    err = zed.open(init)
    timestamps_unix = []

    if mode == "nominal":
        if err != sl.ERROR_CODE.SUCCESS:
            raise RuntimeError(f"Cannot open SVO file: {svo_path} ({err})")
        
        fps = zed.get_camera_information().camera_configuration.fps
        n_frames = zed.get_svo_number_of_frames()

        zed.close()

        length_sec = n_frames / fps
        return length_sec, fps, n_frames
    
    elif mode == "real":
        while True:
            if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
                ts_ns = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
                ts_unix_sec = ts_ns * 1e-9
                timestamps_unix.append(ts_unix_sec)
            else:
                break
        zed.close()

        start_ts = timestamps_unix[0]
        end_ts = timestamps_unix[-1]
        duration_ts = end_ts - start_ts

        n_frames = len(timestamps_unix)
        fps = (n_frames - 1) / duration_ts
        length_sec = n_frames / fps
   
        return duration_ts, fps, n_frames
    
    else:
        print("mode must be in [real, nominal]")
        return TypeError


def format_time_difference(diff_seconds):
    """Format time difference nicely"""
    abs_diff = abs(diff_seconds)
    sign = "+" if diff_seconds > 0 else "-"
    if abs_diff < 60:
        return f"{sign}{abs_diff:.2f}s"
    else:
        mins = int(abs_diff // 60)
        secs = abs_diff % 60
        return f"{sign}{mins}m {secs:.2f}s"


def print_and_write(file_handle, text):
    """Print to console and write to file"""
    print(text)
    file_handle.write(text + "\n")


# -----------------------------
# Main
# -----------------------------

def main():
    summary_data = defaultdict(dict)
    # Open output file
    with open(OUTPUT_FILE, "w") as out_file:
        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        header = f"Log Comparison Report - Generated: {timestamp}"
        print_and_write(out_file, "=" * len(header))
        print_and_write(out_file, header)
        print_and_write(out_file, "=" * len(header))
        print_and_write(out_file, "")
        
        # Iterate through date folders
        date_folders = sorted([d for d in os.listdir(CURATED_DIR) 
                              if os.path.isdir(os.path.join(CURATED_DIR, d))])
        
        if not date_folders:
            print_and_write(out_file, "No date folders found in curated_data/")
            return
        
        all_data = []
        
        for date_folder in date_folders:
            date_path = os.path.join(CURATED_DIR, date_folder)
            print_and_write(out_file, f"\n{'='*80}")
            print_and_write(out_file, f"DATE FOLDER: {date_folder}")
            print_and_write(out_file, f"{'='*80}")
            
            # Find participant folders
            participant_folders = sorted([p for p in os.listdir(date_path) 
                                        if p.startswith("participant_") and 
                                        os.path.isdir(os.path.join(date_path, p))])
            
            for participant_folder in participant_folders:
                participant_path = os.path.join(date_path, participant_folder)
                print_and_write(out_file, f"\n  {'-'*76}")
                print_and_write(out_file, f"  PARTICIPANT: {participant_folder}")
                print_and_write(out_file, f"  {'-'*76}")
                
                # Find run folders
                run_folders = sorted([r for r in os.listdir(participant_path) 
                                    if os.path.isdir(os.path.join(participant_path, r))])
                
                for run_folder in run_folders:
                    run_path = os.path.join(participant_path, run_folder)
                    print_and_write(out_file, f"\n    RUN FOLDER: {run_folder}")
                    print_and_write(out_file, f"    {'-'*72}")
                    
                    # Find JSON and SVO2 files in this run folder
                    json_files = [f for f in os.listdir(run_path) if f.endswith(".json")]
                    svo_files = [f for f in os.listdir(run_path) if f.endswith(".svo2")]

                    print(run_path)
                    print(json_files)
                    
                    if not json_files and not svo_files:
                        print_and_write(out_file, "    No log files found in this run folder.")
                        continue
                    
                    # Process JSON files - store as list to handle multiple files per run
                    json_data = {}
                    for json_file in json_files:
                        parsed = parse_json_filename(json_file)
                        if parsed:
                            participant_id, run_num, dt = parsed
                            json_path = os.path.join(run_path, json_file)
                            try:
                                length, n_entries = json_length_seconds(json_path)
                                if run_num not in json_data:
                                    json_data[run_num] = []
                                json_data[run_num].append({
                                    "file": json_file,
                                    "datetime": dt,
                                    "length": length,
                                    "entries": n_entries
                                })
                            except Exception as e:
                                print_and_write(out_file, f"    Error processing {json_file}: {e}")
                        else:
                            print_and_write(out_file, f"    Could not parse JSON filename: {json_file}")
                    
                    # Process SVO2 files - store as list to handle multiple files per run
                    svo_data = {}
                    for svo_file in svo_files:
                        parsed = parse_svo_filename(svo_file)
                        if parsed:
                            run_num, dt = parsed
                            svo_path = os.path.join(run_path, svo_file)
                            try:
                                length, fps, n_frames = svo_length_seconds(svo_path, mode=LOGMODE)
                                if run_num not in svo_data:
                                    svo_data[run_num] = []
                                svo_data[run_num].append({
                                    "file": svo_file,
                                    "datetime": dt,
                                    "length": length,
                                    "fps": fps,
                                    "frames": n_frames
                                })
                            except Exception as e:
                                print_and_write(out_file, f"    Error processing {svo_file}: {e}")
                        else:
                            print_and_write(out_file, f"    Could not parse SVO2 filename: {svo_file}")
                    
                    # Create comparison table
                    all_runs = sorted(set(list(json_data.keys()) + list(svo_data.keys())))
                    
                    if all_runs:
                        # Table header
                        print_and_write(out_file, "")
                        print_and_write(out_file, f"    {'Run':<5} {'Type':<6} {'Datetime':<20} {'Length':<12} {'Entries':<20}{'Details':<30}")
                        print_and_write(out_file, f"    {'-'*85}")
                        
                        for run_num in all_runs:
                            # Get all SVO2 files for this run
                            svo_list = svo_data.get(run_num, [])
                            json_list = json_data.get(run_num, [])
                            
                            # Print all SVO2 files for this run
                            for idx, sd in enumerate(svo_list):
                                dt_str = sd["datetime"].strftime("%Y-%m-%d %H:%M:%S")
                                length_str = f"{sd['length']:.2f}s"
                                entries = f"{sd['frames']} frames"
                                details = f"{sd['fps']:.1f}fps"
                                
                                # Only show run number on first SVO2 entry
                                run_col = str(run_num) if idx == 0 else ""
                                print_and_write(out_file, 
                                    f"    {run_col:<5} {'SVO2':<6} {dt_str:<20} {length_str:<12}{entries:<20}{details:<30}")
                            
                            # Print all JSON files for this run
                            for jd in json_list:
                                print("jd is ", jd)
                                dt_str = jd["datetime"].strftime("%Y-%m-%d %H:%M:%S")
                                length_str = f"{jd['length']:.2f}s"
                                entries = f"{jd['entries']/33.33:.1f} @ 1kHz/30fps"
                                
                                # Calculate time difference with first SVO2 file
                                if svo_list:
                                    # Use the first SVO2 as reference for time difference
                                    sd = svo_list[0]
                                    time_diff = (jd["datetime"] - sd["datetime"]).total_seconds()
                                    if time_diff > 6.0: # if creation times are further apart the json probably does not belong
                                        os.remove(os.path.join(run_path, jd['file']))
                                        continue
                                    details = f"Δt = {time_diff:+.2f}s"
                                else:
                                    details = ""
                                
                                print_and_write(out_file, 
                                    f"    {'':<5} {'JSON':<6} {dt_str:<20} {length_str:<12}{entries:<20}{details:<30}")
                            
                            # Store data for summary - pair each JSON with first SVO2
                            if json_list and svo_list:
                                # Use first JSON and first SVO2 as reference
                                jd = json_list[0]
                                sd = svo_list[0]

                                length_diff = sd["length"] - jd["length"]
                                relative_diff = length_diff / jd["length"] if jd["length"] > 0 else None

                                summary_data[participant_folder][f"Run{run_num}"] = {
                                    "length_diff_sec": round(length_diff, 3),
                                    "relative_diff": round(relative_diff, 4) if relative_diff is not None else None
                                }

                                all_data.append({
                                    "date": date_folder,
                                    "participant": participant_folder,
                                    "run_folder": run_folder,
                                    "run_num": run_num,
                                    "time_diff": (jd["datetime"] - sd["datetime"]).total_seconds(),
                                    "length_diff": length_diff,
                                    "json_length": jd["length"],
                                    "svo_length": sd["length"]
                                })
                            print_and_write(out_file, "")
        
        # Summary statistics
        if all_data:
            print_and_write(out_file, f"\n{'='*80}")
            print_and_write(out_file, "SUMMARY STATISTICS")
            print_and_write(out_file, f"{'='*80}")
            print_and_write(out_file, f"Total runs analyzed: {len(all_data)}")
            
            avg_time_diff = sum(abs(d["time_diff"]) for d in all_data) / len(all_data)
            avg_length_diff = sum(abs(d["length_diff"]) for d in all_data) / len(all_data)
            
            print_and_write(out_file, f"Average time difference (absolute): {format_time_difference(avg_time_diff)}")
            print_and_write(out_file, f"Average length difference (absolute): {format_time_difference(avg_length_diff)}")
            
            max_time_diff = max(all_data, key=lambda x: abs(x["time_diff"]))
            max_length_diff = max(all_data, key=lambda x: abs(x["length_diff"]))
            
            print_and_write(out_file, f"\nLargest time difference: {format_time_difference(max_time_diff['time_diff'])}")
            print_and_write(out_file, f"  ({max_time_diff['date']}/{max_time_diff['participant']}/{max_time_diff['run_folder']})")
            print_and_write(out_file, f"\nLargest length difference: {format_time_difference(max_length_diff['length_diff'])}")
            print_and_write(out_file, f"  ({max_length_diff['date']}/{max_length_diff['participant']}/{max_length_diff['run_folder']})")
        
            json_summary_path = JSON_PATH

            with open(json_summary_path, "w") as jf:
                json.dump(summary_data, jf, indent=4)
                print_and_write(out_file, f"JSON summary written: {json_summary_path}")


            print_and_write(out_file, f"\n{'='*80}")
            print_and_write(out_file, f"Report saved to: {OUTPUT_FILE}")
            print_and_write(out_file, f"{'='*80}")


if __name__ == "__main__":
    main()