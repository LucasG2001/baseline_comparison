import os
import re
import csv
import cv2
import pyzed.sl as sl
import time

# Root directory - adjust if needed
root = 'curated_data_manual'
print(cv2.getBuildInformation())
if not os.path.exists(root):
    print(f"Error: Root directory '{root}' does not exist.")
    exit()

csv_path = os.path.join(root, 'breakthroughs.csv')

# Create CSV header if not exists
if not os.path.exists(csv_path):
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['participant', 'run', 'breakthrough_time', 'effective_framerate', 'total_duration'])

for date_folder in sorted(os.listdir(root)):
    date_path = os.path.join(root, date_folder)
    if not os.path.isdir(date_path) or not re.match(r'\d{2}_\d{2}_\d{4}', date_folder):
        continue

    for participant_folder in sorted(os.listdir(date_path)):
        participant_path = os.path.join(date_path, participant_folder)
        if not os.path.isdir(participant_path) or not participant_folder.startswith('participant_'):
            continue
        try:
            participant_no = int(participant_folder.split('_')[1])
        except:
            continue
        
        if participant_no == 27:
            for run_folder in sorted(os.listdir(participant_path)):
                run_path = os.path.join(participant_path, run_folder)
                if not os.path.isdir(run_path) or not run_folder.startswith('run_'):
                    continue
                try:
                    run_no = int(run_folder.split('_')[1])
                except:
                    continue

                svo_files = [f for f in os.listdir(run_path) if f.endswith('.svo2')]
                if not svo_files:
                    print(f"No .svo2 file in {run_path}")
                    continue
                svo_file = os.path.join(run_path, svo_files[0])
                print(f"\nProcessing: {svo_file}")

                # Open with ZED SDK
                init_params = sl.InitParameters()
                init_params.set_from_svo_file(svo_file)
                init_params.svo_real_time_mode = False
                init_params.camera_fps = 30
                zed = sl.Camera()
                status = zed.open(init_params)
                if status != sl.ERROR_CODE.SUCCESS:
                    print(f"Failed to open {svo_file}: {status}")
                    continue

                total_frames = zed.get_svo_number_of_frames()
                if total_frames <= 0:
                    zed.close()
                    continue

                # Accurate timestamps for effective framerate
                zed.set_svo_position(0)
                zed.grab()
                first_ts = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_seconds()

                zed.set_svo_position(total_frames - 1)
                zed.grab()
                last_ts = zed.get_timestamp(sl.TIME_REFERENCE.IMAGE).get_seconds()

                total_duration = last_ts - first_ts
                effective_framerate = (total_frames - 1) / total_duration if total_duration > 0 else 0
                frame_period = 1 / effective_framerate if effective_framerate > 0 else 0

                print(f"Total frames: {total_frames} | Duration: {total_duration:.2f}s | FPS: {effective_framerate:.2f}")

                # Viewer
                runtime = sl.RuntimeParameters()
                image = sl.Mat()
                current_frame = 0
                saved = False

                window_name = f'ZED Viewer - P{participant_no} R{run_no}'
                #cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

                current_frame = min(total_frames-1, 150) # dont start at the begining
                saved = False

                while not saved:
                    # Always grab and display the current frame
                    zed.set_svo_position(current_frame)
                    if zed.grab(runtime) == sl.ERROR_CODE.SUCCESS:
                        zed.retrieve_image(image, sl.VIEW.LEFT)
                        frame = image.get_data()  # RGBA
                        frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGBA2BGR)

                        time_sec = current_frame * frame_period
                        text = f"P{participant_no} R{run_no} | Frame {current_frame + 1}/{total_frames} | Time: {time_sec:.3f}s"
                        cv2.putText(frame_bgr, text, (20, 60), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 0), 3)
                        cv2.imshow(f'P{participant_no} R{run_no}', frame_bgr)
        
                    key = cv2.waitKey(0) & 0xFF  # → fast refresh
        
                    # Move frame based on key press
                    if key == 27:  # ESC
                        print("Skipped this run.")
                        break
                    elif key in [ord('d')]:  # Move right one frame
                        current_frame = min(current_frame + 1, total_frames - 1)
                    elif key in [ord('a')]:  # Move left
                        current_frame = max(current_frame - 1, 0)
                    elif key == ord(' '):  # Save breakthrough
                        save_path = os.path.join(run_path, f"breakthrough_frame_{current_frame}_p{participant_no}_r{run_no}.png")
                        cv2.imwrite(save_path, frame_bgr)
                        print(f"Saved breakthrough: {save_path}")

                        breakthrough_time = current_frame * frame_period

                        with open(csv_path, 'a', newline='') as f:
                            writer = csv.writer(f)
                            writer.writerow([participant_no, run_no,
                                            round(breakthrough_time, 6),
                                            round(effective_framerate, 6),
                                            round(total_duration, 6)])
                        saved = True
                        zed.close()
                        cv2.destroyAllWindows()
                    # else:
                        # If no key pressed, optionally auto-advance to next frame for smoother feel
                        # current_frame = min(current_frame + 1, total_frames - 1)
                zed.close()
                cv2.destroyAllWindows()
print("All processing complete! CSV location:", csv_path)