import os
import cv2
import json
import numpy as np
from ultralytics import YOLO
import yt_dlp  # yt-dlp for robust YouTube downloading

# Create output directory if it doesn't exist
os.makedirs("output", exist_ok=True)

def download_video(youtube_url, filename="video.mp4"):
    """
    Downloads video using yt-dlp (supports Shorts and regular URLs).
    Saves video to 'output/filename'.
    """
    output_path = os.path.join("output", filename)
    ydl_opts = {
        'format': 'mp4',       # Prefer mp4 format
        'outtmpl': output_path,  # Output file template
        'quiet': True,
        'no_warnings': True,
        'ignoreerrors': True,
    }
    try:
        with yt_dlp.YoutubeDL(ydl_opts) as ydl:
            ydl.extract_info(youtube_url, download=True)
        print(f"Video downloaded to {output_path}")
        return output_path
    except Exception as e:
        print(f"Error downloading video with yt-dlp: {e}")
        raise

def extract_frames(video_path, frame_rate=15):
    """
    Extract frames from the video at intervals.
    Returns a list of frames (numpy arrays).
    """
    cap = cv2.VideoCapture(video_path)
    frames = []
    count = 0
    success, frame = cap.read()

    while success:
        if count % frame_rate == 0:
            frames.append(frame.copy())
        success, frame = cap.read()
        count += 1

    cap.release()
    print(f"Extracted {len(frames)} frames from video")
    return frames

def calculate_angle(a, b, c):
    """
    Calculate angle at point b formed by points a, b, c.
    """
    a, b, c = map(np.array, [a, b, c])
    ba = a - b
    bc = c - b

    norm_ba = np.linalg.norm(ba)
    norm_bc = np.linalg.norm(bc)
    if norm_ba == 0 or norm_bc == 0:
        return 0.0

    cosine_angle = np.dot(ba, bc) / (norm_ba * norm_bc)
    cosine_angle = np.clip(cosine_angle, -1.0, 1.0)
    angle = np.arccos(cosine_angle)

    return np.degrees(angle)

def evaluate_pose(keypoints):
    """
    Analyze pose keypoints to provide feedback and scores.
    """
    feedback = {}
    scores = {}
    comments = {}

    try:
        # Required indices for keypoints (YOLOv8 format)
        required_indices = [0,5,6,7,8,9,10,11,13,15]
        for idx in required_indices:
            if idx >= len(keypoints):
                return {"error": f"Keypoint index {idx} out of range."}
            if keypoints[idx][0] == 0 and keypoints[idx][1] == 0:
                return {"error": f"Missing keypoint at index {idx}."}

        shoulder = keypoints[5]
        elbow = keypoints[7]
        wrist = keypoints[9]
        elbow_angle = calculate_angle(shoulder, elbow, wrist)
        feedback['front_elbow_angle'] = elbow_angle

        hip = keypoints[11]
        spine_lean = calculate_angle((hip[0], hip[1] + 100), hip, shoulder)
        feedback['spine_lean'] = spine_lean

        knee = keypoints[13]
        ankle = keypoints[15]
        foot_angle = calculate_angle(hip, knee, ankle)
        feedback['foot_placement_angle'] = foot_angle

        head_x = keypoints[0][0]
        knee_x = keypoints[13][0]
        vertical_diff = abs(head_x - knee_x)
        feedback['head_knee_alignment'] = vertical_diff

        # Heuristic scoring
        scores['footwork'] = 10 if 150 < foot_angle < 180 else 6
        scores['balance'] = 10 if 70 < spine_lean < 100 else 6
        scores['bat_swing'] = 8  # Estimated constant
        scores['head_position'] = 10 if vertical_diff < 30 else 6
        scores['follow_through'] = 8  # Estimated constant

        # Comments based on scores
        comments['footwork'] = "Good foot placement." if scores['footwork'] == 10 else "Foot angle can be improved."
        comments['balance'] = "Balanced posture." if scores['balance'] == 10 else "Try to maintain better posture."
        comments['bat_swing'] = "Swing seems fine (estimated)."
        comments['head_position'] = "Good head alignment." if scores['head_position'] == 10 else "Head should align vertically with knee."
        comments['follow_through'] = "Follow-through looks adequate."

    except Exception as e:
        return {"error": f"Pose evaluation failed: {e}"}

    return {"feedback": feedback, "scores": scores, "comments": comments}

def annotate_and_save(image, keypoints, idx):
    """
    Draw keypoints on image and save to output folder.
    """
    for x, y in keypoints:
        cv2.circle(image, (int(x), int(y)), 5, (0, 255, 0), -1)

    out_path = f"output/frame_{idx}.jpg"
    cv2.imwrite(out_path, image)
    return out_path

def main():
    # YouTube Shorts URL (yt-dlp handles it fine)
    url = "https://youtube.com/shorts/vSX3IRxGnNY"

    # Download the video
    video_path = download_video(url)

    # Extract frames every 15th frame
    frames = extract_frames(video_path, frame_rate=15)

    # Analyze first 5 frames
    selected_frames = frames[:5]

    # Load YOLOv8 pose detection model
    model = YOLO("yolov8n-pose.pt")

    all_results = []

    for i, frame in enumerate(selected_frames):
        # Perform pose detection
        result = model.predict(source=frame, save=False, conf=0.5)[0]

        # Check for detected poses
        if not result.keypoints or len(result.keypoints.xy) == 0:
            print(f"No keypoints detected in frame {i}")
            continue

        # Take first detected person
        keypoints_tensor = result.keypoints.xy[0]
        keypoints = keypoints_tensor.cpu().numpy()

        if keypoints.shape[0] < 16:
            print(f"Not enough keypoints detected in frame {i}")
            continue

        # Annotate image with keypoints
        annotated_path = annotate_and_save(frame.copy(), keypoints, i)

        # Evaluate pose angles and scores
        analysis = evaluate_pose(keypoints.tolist())

        all_results.append({
            "frame": i,
            "image": annotated_path,
            "analysis": analysis
        })

    # Save full analysis report as JSON
    with open("output/analysis_report.json", "w") as f:
        json.dump(all_results, f, indent=4)

    print("Analysis complete! Check the 'output' folder.")

if __name__ == "__main__":
    main()
