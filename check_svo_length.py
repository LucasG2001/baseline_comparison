import json
import re
from pathlib import Path
from datetime import datetime, timezone
from pyzed import sl
from tabulate import tabulate
from zoneinfo import ZoneInfo   # Python ≥3.9

ROOT_DIR = Path("review_data/sorted")

JSON_REGEX = re.compile(r"(\d{4})_(\d{2})_(\d{2})_(\d{2})(\d{2})(\d{2})")
LOCAL_TZ = ZoneInfo("Europe/Berlin")


def parse_json_start_time(json_path):
    match = JSON_REGEX.search(json_path.name)
    if not match:
        raise ValueError("No timestamp in filename")

    year, month, day, hour, minute, second = map(int, match.groups())

    dt_local = datetime(
        year, month, day,
        hour, minute, second,
        tzinfo=LOCAL_TZ
    )
    return dt_local.timestamp()


def get_svo_timestamps(svo_path):
    """
    Returns:
        svo_start_unix_sec (float)
        svo_end_unix_sec (float)
        duration_sec (float, timestamp-based)
        n_frames (int)
        effective_fps (float)
    """
    init = sl.InitParameters()
    init.set_from_svo_file(str(svo_path))
    init.depth_mode = sl.DEPTH_MODE.NONE
    init.svo_real_time_mode = False

    cam = sl.Camera()
    if cam.open(init) != sl.ERROR_CODE.SUCCESS:
        return None

    runtime = sl.RuntimeParameters()
    timestamps_unix = []

    while True:
        if cam.grab(runtime) == sl.ERROR_CODE.SUCCESS:
            ts_ns = cam.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_nanoseconds()
            ts_unix_sec = ts_ns * 1e-9
            timestamps_unix.append(ts_unix_sec)
        else:
            break

    cam.close()

    if len(timestamps_unix) < 2:
        return None

    start_ts = timestamps_unix[0]
    end_ts = timestamps_unix[-1]
    duration_ts = end_ts - start_ts

    n_frames = len(timestamps_unix)
    effective_fps = (n_frames - 1) / duration_ts

    # Compute frame-based duration
    duration_frames = n_frames / effective_fps

    print(f"SVO: {svo_path.name}  |  Frames: {n_frames}  |  Duration (ts): {duration_ts:.3f}s  |  Duration (frame-based): {duration_frames:.3f}s  |  Effective FPS: {effective_fps:.3f}")

    return start_ts, end_ts, duration_frames, n_frames, effective_fps


def get_json_duration(json_path):
    n_entries = 0
    with open(json_path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            json.loads(line)  # validates JSON
            n_entries += 1
    duration_sec = n_entries / 1000.0
    return duration_sec, n_entries


def main():
    rows = []
    output_file = ROOT_DIR / "svo_json_comparison.txt"

    with open(output_file, "w") as f:  # redirect all prints here
        for run_dir in ROOT_DIR.rglob("run_*"):
            print(f"Checking run directory: {run_dir}", file=f)
            svo_files = list(run_dir.glob("*.svo2"))
            json_files = list(run_dir.glob("*robot_log*.json"))

            if not svo_files or not json_files:
                json_files=list(run_dir.glob("*robot_state_log*.json"))
                if not json_files:
                    continue

            json_path = json_files[0]
            json_start = parse_json_start_time(json_path)
            json_duration, json_len = get_json_duration(json_path)
            json_end = json_start + json_duration

            for svo_path in svo_files:
                svo_info = get_svo_timestamps(svo_path)
                if svo_info is None:
                    continue

                svo_start, svo_end_frame_based, duration_frames, n_frames, effective_fps = svo_info

                rows.append([
                    run_dir.name,
                    svo_path.name,
                    f"{svo_end_frame_based:.3f}",   # SVO duration based on frames * effective FPS
                    f"{json_duration:.3f}",
                    f"{json_start - svo_start:+.3f}",
                    f"{json_end - (svo_start + svo_end_frame_based):+.3f}",  # adjust end difference
                    json_len,
                    n_frames,
                    f"{effective_fps:.2f}"
                ])

                print(f'json start is {json_start}', file=f)
                print(f'json end is {json_end}', file=f)
                print(f'svo2 start is {svo_start}', file=f)
                print(f'svo2 frame-based duration is {svo_end_frame_based:.3f}s', file=f)

        headers = [
            "Run",
            "SVO File",
            "SVO Duration (frame-based) [s]",
            "JSON Duration [s]",
            "JSON start − SVO start [s]",
            "JSON end − SVO end [s]",
            "JSON samples",
            "SVO frames",
            "SVO effective FPS"
        ]

        table_str = tabulate(rows, headers=headers, tablefmt="github")
        print("\n" + table_str, file=f)

    print(f"All output written to {output_file}")


if __name__ == "__main__":
    main()
