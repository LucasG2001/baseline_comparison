import os
import shutil
import re

LOGS_DIR = "review_data/json_logs"
ROBOT_DIR = "review_data/svo_files"
OUTPUT_DIR = "review_data/sorted_by_date"

def extract_date_from_log_folder(folder_name):
    """
    Extract YYYY_MM_DD from User_Study_YYYY_MM_DD
    """
    print("given folder name is", folder_name)
    match = re.match(r"User_Study_(\d{4})_(\d{2})_(\d{2})", folder_name)
    if not match:
        print("found no match")
        return None
    return match.groups()  # (YYYY, MM, DD)

def main():
    # Loop through log folders
    for log_folder in os.listdir(LOGS_DIR):
        # logs are in Logs/User_Study_YYYY_MM_DD/1
        logs_subdir = os.path.join(LOGS_DIR, log_folder, "1") # original data
        print(f"looking for folder {logs_subdir}")
        if not os.path.isdir(logs_subdir):
            logs_subdir = os.path.join(LOGS_DIR, log_folder) # paper review data
            print(f"looking for folder {logs_subdir}")
            if not os.path.isdir(logs_subdir):
                print(f"found no log data in {log_folder} at {logs_subdir}")
                continue


        date_parts = extract_date_from_log_folder(log_folder)
        if not date_parts:
            date_parts = ("0000", "00", "00")  # default date for review data

        yyyy, mm, dd = date_parts
        date_compact = f"{yyyy}{mm}{dd}"       # YYYYMMDD
        date_output = f"{dd}_{mm}_{yyyy}"      # DD_MM_YYYY

        output_date_dir = os.path.join(OUTPUT_DIR, date_output)
        logs_output_dir = os.path.join(output_date_dir, "logs")

        os.makedirs(logs_output_dir, exist_ok=True)

        # ---- Copy JSON logs into /logs ----
        for file in os.listdir(logs_subdir):
            if file.endswith(".json"):
                src = os.path.join(logs_subdir, file)
                dst = os.path.join(logs_output_dir, file)
                shutil.copy2(src, dst)

        # ---- Copy SVO2 files per participant ----
        for participant_dir in os.listdir(ROBOT_DIR):
            participant_path = os.path.join(ROBOT_DIR, participant_dir)

            if not os.path.isdir(participant_path):
                continue

            # Expect format: i_data_robotic
            match = re.match(r"(\d+)_data_robotic", participant_dir)
            if not match:
                continue

            participant_id = match.group(1)
            svo_dir = os.path.join(participant_path, participant_id)

            if not os.path.isdir(svo_dir):
                continue

            for file in os.listdir(svo_dir):
                if file.endswith(".svo2") and date_compact in file:
                    participant_out_dir = os.path.join(
                        output_date_dir, f"participant_{participant_id}"
                    )
                    os.makedirs(participant_out_dir, exist_ok=True)

                    src = os.path.join(svo_dir, file)
                    dst = os.path.join(participant_out_dir, file)
                    shutil.copy2(src, dst)

        print(f"Processed date {date_output}")

if __name__ == "__main__":
    print("launching main")
    main()
