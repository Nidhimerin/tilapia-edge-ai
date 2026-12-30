
import cv2
import os

# Input and output folders
input_folder = r"C:\Users\krish\fish_project\footage\feeding"
output_folder = r"C:\Users\krish\fish_project\roboflow_upload"

os.makedirs(output_folder, exist_ok=True)

# Convert MM:SS to seconds
def to_seconds(timestamp):
    minutes, seconds = map(int, timestamp.split(":"))
    return minutes * 60 + seconds

# Feeding event timings for each video
feeding_events = {
    "feeding_20261208_150000.mp4": {
        "start": "08:22",
        "end": "09:22"
    },

    "feeding_20261209_150000.mp4": {
        "start": "08:57",
        "end": "09:56"
    }
}

# Sampling intervals
normal_interval = 30
feeding_interval = 2

for video_name, event in feeding_events.items():

    video_path = os.path.join(input_folder, video_name)

    if not os.path.exists(video_path):
        print("Video not found:", video_name)
        continue

    start_time = to_seconds(event["start"])
    end_time = to_seconds(event["end"])

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():
        print("Cannot open:", video_name)
        continue

    fps = cap.get(cv2.CAP_PROP_FPS)

    if fps <= 0:
        print("Invalid FPS:", video_name)
        cap.release()
        continue

    frame_number = 0
    saved_count = 0
    last_saved_time = -1

    print("\nProcessing:", video_name)

    while True:

        ret, frame = cap.read()

        if not ret:
            break

        current_time = frame_number / fps

        # Select interval based on feeding time
        if start_time <= current_time <= end_time:
            interval = feeding_interval
        else:
            interval = normal_interval

        # Save frame when interval has elapsed
        if current_time - last_saved_time >= interval:

            filename = os.path.join(
                output_folder,
                f"{os.path.splitext(video_name)[0]}_"
                f"{int(current_time):05d}.jpg"
            )

            success = cv2.imwrite(filename, frame)

            if success:
                saved_count += 1
                last_saved_time = current_time

        frame_number += 1

    cap.release()

    print("Frames saved:", saved_count)

print("\nAll feeding videos processed!")
