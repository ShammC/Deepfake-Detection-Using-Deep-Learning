import os
import cv2
import random
import argparse
import mediapipe as mp
from pathlib import Path



REAL_FOLDER = 'original'
FAKE_FOLDERS = ['Deepfakes', 'Face2Face', 'FaceShifter',
                'FaceSwap', 'NeuralTextures', 'DeepFakeDetection']


def get_face(frame, detector, margin=0.3):

    h, w = frame.shape[:2]
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = detector.process(rgb)

    if not results.detections:
        return None


    largest = max(results.detections,
                  key=lambda d: d.location_data.relative_bounding_box.width *
                                d.location_data.relative_bounding_box.height)
    box = largest.location_data.relative_bounding_box

    # Convert the relative coordinates to pixels
    x = int(box.xmin * w)
    y = int(box.ymin * h)
    bw = int(box.width * w)
    bh = int(box.height * h)

    # Add a margin around the face so we keep some context
    mx, my = int(bw * margin), int(bh * margin)
    x1 = max(0, x - mx)
    y1 = max(0, y - my)
    x2 = min(w, x + bw + mx)
    y2 = min(h, y + bh + my)

    face = frame[y1:y2, x1:x2]
    if face.size == 0:
        return None

    return cv2.resize(face, (224, 224))


def extract_from_video(video_path, detector, num_frames=20):

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return []

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total == 0:
        cap.release()
        return []

    # Choose evenly spaced frames instead of every frame
    step = max(1, total // num_frames)
    frame_ids = list(range(0, total, step))[:num_frames]

    faces = []
    for fid in frame_ids:
        cap.set(cv2.CAP_PROP_POS_FRAMES, fid)
        ret, frame = cap.read()
        if not ret:
            continue
        face = get_face(frame, detector)
        if face is not None:
            faces.append(face)

    cap.release()
    return faces


def find_videos(folder):

    videos = []
    for root, _, files in os.walk(folder):
        for f in files:
            if f.lower().endswith(('.mp4', '.avi', '.mov')):
                videos.append(os.path.join(root, f))
    return videos


def process_dataset(input_dir, output_dir, num_frames=20,
                    train_split=0.7, val_split=0.15, max_per_type=None):
    # Set up the MediaPipe face detector
    detector = mp.solutions.face_detection.FaceDetection(
        model_selection=1, min_detection_confidence=0.5)

    # Collect the real videos
    real_videos = []
    real_path = os.path.join(input_dir, REAL_FOLDER)
    if os.path.exists(real_path):
        vids = find_videos(real_path)
        real_videos = [(v, 'original') for v in vids]
        print(f"  Real '{REAL_FOLDER}': {len(vids)} videos")

    # Collect the fake videos, keeping track of the manipulation type
    fake_videos = []
    for folder in FAKE_FOLDERS:
        path = os.path.join(input_dir, folder)
        if os.path.exists(path):
            vids = find_videos(path)
            if max_per_type:
                vids = vids[:max_per_type]
            fake_videos += [(v, folder) for v in vids]
            print(f"  Fake '{folder}': {len(vids)} videos")

    # Shuffle so types are mixed together
    random.seed(42)
    random.shuffle(real_videos)
    random.shuffle(fake_videos)

    # Balance the classes so there are equal real and fake videos
    n_real, n_fake = len(real_videos), len(fake_videos)
    if n_fake > n_real:
        fake_videos = fake_videos[:n_real]
    elif n_real > n_fake:
        real_videos = real_videos[:n_fake]

    print(f"\n  After balancing: {len(real_videos)} real, {len(fake_videos)} fake")

    if not real_videos and not fake_videos:
        print(f"  No videos found in {input_dir}")
        return

    # Create the output folders
    for split in ['train', 'val', 'test']:
        for label in ['real', 'fake']:
            os.makedirs(os.path.join(output_dir, split, label), exist_ok=True)

    def save_faces(videos, label):
        n = len(videos)
        train_end = int(n * train_split)
        val_end = int(n * (train_split + val_split))
        splits = {
            'train': videos[:train_end],
            'val': videos[train_end:val_end],
            'test': videos[val_end:],
        }

        count = 0
        for split_name, split_videos in splits.items():
            print(f"\n  {label}/{split_name}: {len(split_videos)} videos")
            for i, (video, manip_type) in enumerate(split_videos):
                if i % 20 == 0:
                    print(f"    {i}/{len(split_videos)}")
                faces = extract_from_video(video, detector, num_frames)
                name = Path(video).stem
                for j, face in enumerate(faces):
                    # Filename keeps the manipulation type for later analysis
                    filename = f"{label}_{manip_type}_{name}_{j}.jpg"
                    cv2.imwrite(os.path.join(output_dir, split_name, label, filename), face)
                    count += 1
        return count

    print("\n  Extracting real faces...")
    real_count = save_faces(real_videos, 'real')
    print("\n  Extracting fake faces...")
    fake_count = save_faces(fake_videos, 'fake')

    print(f"\n  Done. Real: {real_count}, Fake: {fake_count}, Total: {real_count + fake_count}")
    for split in ['train', 'val', 'test']:
        r = len(os.listdir(os.path.join(output_dir, split, 'real')))
        f = len(os.listdir(os.path.join(output_dir, split, 'fake')))
        print(f"    {split}: {r} real + {f} fake")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default='Data', help='Path to the dataset folder')
    parser.add_argument('--output', default='faces', help='Output folder for the faces')
    parser.add_argument('--frames', type=int, default=20, help='Frames to take per video')
    parser.add_argument('--max_per_type', type=int, default=None,
                        help='Limit videos per fake type (for quick testing)')
    args = parser.parse_args()

    process_dataset(args.input, args.output,
                    num_frames=args.frames,
                    max_per_type=args.max_per_type)