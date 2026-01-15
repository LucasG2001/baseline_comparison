import os
import shutil
import re
from datetime import datetime

ROOT = "review_data"


def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def minute_ts(dt):
    return dt.replace(second=0, microsecond=0)


def svo_minute(path):
    """
    Run3_ULNA_90_20251016_181442.svo2
    -> datetime(2025, 10, 16, 18, 14)
    """
    base = os.path.basename(path)
    parts = base.split("_")

    # last two parts before .svo2
    date_part = parts[-2]          # YYYYMMDD
    time_part = parts[-1][:6]      # HHMMSS → HHMM

    year = int(date_part[0:4])
    month = int(date_part[4:6])
    day = int(date_part[6:8])

    hour = int(time_part[0:2])
    minute = int(time_part[2:4])
    # print(f'svo time is {datetime(year, month, day, hour, minute)}')
    return datetime(year, month, day, hour, minute)

def extract_run_number(svo_name):
    """
    Run1_foo.svo2
    Run2blah.svo2
    """
    m = re.match(r"Run(\d)_+", svo_name)
    print("got run number ", m.group(1))
    return int(m.group(1)) if m else None


def parse_log_minute(log_name):
    """
    1_robot_state_log_2024_03_15_143522_extra.json
    -> 2024-03-15 14:35
    """
    m = re.search(r"robot_state_log_(\d{4})_(\d{2})_(\d{2})_(\d{4})_(\d{2})", log_name)
    if not m:
        print("found none")
        return None

    y, mo, d, hm, s = m.groups()
    timestamp = datetime(
        int(y), int(mo), int(d),
        int(hm[:2]), int(hm[2:4]))
    # print(timestamp)
    return timestamp


for date_folder in os.listdir(ROOT):
    date_path = os.path.join(ROOT, date_folder)
    if not os.path.isdir(date_path):
        continue

    logs_dir = os.path.join(date_path, "logs")
    # print("looking for ", logs_dir)
    if not os.path.isdir(logs_dir):
         continue

    # Load all logs once
    logs = {}
    for log_name in os.listdir(logs_dir):
        if not log_name.endswith(".json"):
            continue
        # print("checking file ", log_name)
        minute = parse_log_minute(log_name)
        if minute:
            logs[os.path.join(logs_dir, log_name)] = minute

    # We copy logs (do not move) so allow copying the same log to multiple runs

    for participant in os.listdir(date_path):
        if participant == "logs":
             continue

        participant_path = os.path.join(date_path, participant)
        if not os.path.isdir(participant_path):
             continue

        for fname in os.listdir(participant_path):
            if not fname.endswith(".svo2"):
                continue

            run_no = extract_run_number(fname)
            if run_no is None:
                continue

            svo_path = os.path.join(participant_path, fname)
            svo_time = svo_minute(svo_path)

            run_dir = os.path.join(participant_path, f"run_{run_no}")
            ensure_dir(run_dir)

            # Move SVO
            shutil.move(
                svo_path,
                os.path.join(run_dir, fname)
            )
            # Match logs PER SVO: copy all logs that have the same minute
            for log_path, log_time in logs.items():
                if log_time == svo_time:
                    base = os.path.basename(log_path)
                    parts = base.split("_")
                    # last two parts before .svo2
                    seconds = parts[-3]          # YYYYMMDD
                    # include seconds from the log timestamp in the copied filename
                    date_str = log_time.strftime("%Y_%m_%d_%H%M")
                    date_str = date_str + str(seconds)
                    new_name = f"{participant}_robot_log_{date_str}_run{run_no}.json"
                    print("new_name is ", new_name)
                    shutil.copy2(log_path, os.path.join(run_dir, new_name))
