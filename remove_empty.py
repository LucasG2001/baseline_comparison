import os
import shutil
import re

CURATED_DIR = "curated_data"

def is_participant_folder(name):
    return re.match(r"participant_\d+", name) is not None

def cleanup():
    if not os.path.isdir(CURATED_DIR):
        print(f"{CURATED_DIR} does not exist")
        return

    # Walk bottom-up so we can remove empty subfolders safely
    for root, dirs, files in os.walk(CURATED_DIR, topdown=False):

        # Remove empty directories
        if not dirs and not files:
            print(f"Deleting empty folder: {root}")
            os.rmdir(root)
            continue

        # Only evaluate date folders (direct children of curated_data)
        parent = os.path.dirname(root)
        if parent != CURATED_DIR:
            continue

        has_logs = False
        has_participant = False

        for d in dirs:
            if d == "logs":
                has_logs = True
            elif is_participant_folder(d):
                has_participant = True

        # Delete date folder if it doesn't have both
        if not (has_logs and has_participant):
            print(f"Deleting incomplete date folder: {root}")
            shutil.rmtree(root)

if __name__ == "__main__":
    cleanup()
