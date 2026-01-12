from ultralytics import YOLO
import cv2
from collections import defaultdict, deque
import numpy as np

INPUT = "Video2.mp4"
OUTPUT = "output_1080p_tracked_class0.mp4"

# Output resolution
TARGET_W, TARGET_H = 1920, 1080
TARGET_AR = TARGET_W / TARGET_H

# Preview window size
PREVIEW_W, PREVIEW_H = 960, 540

# Only track this class
TARGET_CLASS = 0

# Trail settings
TRAIL_LEN = 200

# Tracking settings (tune if needed)
CONF = 0.20
IOU = 0.50
IMGSZ = 960
TRACKER = "bytetrack.yaml"  # try "botsort.yaml" if IDs keep switching

model = YOLO("model.pt").to("cpu")
cap = cv2.VideoCapture(INPUT)

fps = cap.get(cv2.CAP_PROP_FPS)
if not fps or fps != fps:
    fps = 30.0

def center_crop_to_ar(frame, target_ar=TARGET_AR):
    h, w = frame.shape[:2]
    ar = w / h
    if ar > target_ar:
        new_w = int(h * target_ar)
        x1 = (w - new_w) // 2
        return frame[:, x1:x1 + new_w]
    else:
        new_h = int(w / target_ar)
        y1 = (h - new_h) // 2
        return frame[y1:y1 + new_h, :]

# Init writer
ret, first = cap.read()
if not ret:
    raise RuntimeError("Could not read video")

out = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (TARGET_W, TARGET_H)
)

# Smaller popup
cv2.namedWindow("YOLO Track (class 0)", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLO Track (class 0)", PREVIEW_W, PREVIEW_H)

# Track history per ID
tracks = defaultdict(lambda: deque(maxlen=TRAIL_LEN))

def process(frame):
    frame = center_crop_to_ar(frame)
    frame1080 = cv2.resize(frame, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)

    # Track ONLY class 0 (prevents tracker from seeing class 1 at all)
    results = model.track(
        frame1080,
        persist=True,
        tracker=TRACKER,
        conf=CONF,
        iou=IOU,
        imgsz=IMGSZ,
        device="cpu",
        classes=[TARGET_CLASS],
        verbose=False
    )

    r = results[0]
    annotated = frame1080.copy()

    if r.boxes is None or len(r.boxes) == 0 or r.boxes.id is None:
        # Still draw existing trails even if nothing detected this frame
        for tid, pts in tracks.items():
            if len(pts) >= 2:
                cv2.polylines(annotated, [np.array(pts, dtype=np.int32)], False, (255, 0, 0), 2)
        return annotated

    boxes = r.boxes.xyxy.cpu().numpy().astype(int)
    ids = r.boxes.id.cpu().numpy().astype(int)
    clss = r.boxes.cls.cpu().numpy().astype(int)

    # Safety filter: keep only class 0 (in case classes= isn't honored in some setup)
    keep = (clss == TARGET_CLASS)
    boxes = boxes[keep]
    ids = ids[keep]

    # Update trails + draw boxes
    for (x1, y1, x2, y2), tid in zip(boxes, ids):
        cx = (x1 + x2) // 2
        cy = (y1 + y2) // 2
        tracks[tid].append((cx, cy))

        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(annotated, f"ID {tid} (cls0)", (x1, max(20, y1 - 7)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Draw trails for tracked IDs (class 0 only, because we only ever append class 0)
    for tid, pts in tracks.items():
        if len(pts) < 2:
            continue
        cv2.polylines(
            annotated,
            [np.array(pts, dtype=np.int32)],
            isClosed=False,
            color=(255, 0, 0),
            thickness=2
        )

    return annotated

# First frame
annot = process(first)
out.write(annot)
cv2.imshow("YOLO Track (class 0)", cv2.resize(annot, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    annot = process(frame)
    out.write(annot)

    cv2.imshow("YOLO Track (class 0)", cv2.resize(annot, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA))
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

