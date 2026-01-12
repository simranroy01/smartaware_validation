from ultralytics import YOLO
import cv2
import numpy as np

INPUT = "Video2.mp4"
OUTPUT = "output_1080p_with_bearing.mp4"

# Output video resolution
TARGET_W, TARGET_H = 1920, 1080
TARGET_AR = TARGET_W / TARGET_H  # 16:9

# Preview (popup) size
PREVIEW_W, PREVIEW_H = 960, 540

# Track/detect only this class
TARGET_CLASS = 0

# IMPORTANT: Horizontal FOV of the CAMERA VIEW YOU ARE USING (after crop).
# If you don't know this, your "bearing" numbers are just guesses.
HFOV_DEG = 90.0  # <-- change to your camera's effective horizontal FOV

# YOLO settings
CONF = 0.25
IOU = 0.50
IMGSZ = 960  # on CPU, 640 is faster; 960 may miss less but slower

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

def bearing_from_x(x_px, img_w, hfov_deg):
    """
    Bearing angle in degrees relative to the vessel's forward direction (0°).
    The angle is in the range [0, 360].
    """
    cx = img_w / 2.0
    hfov = np.deg2rad(hfov_deg)
    fx = (img_w / 2.0) / np.tan(hfov / 2.0)  # focal length in pixels (approx)
    ang = np.arctan((x_px - cx) / fx)
    bearing = np.rad2deg(ang)
    # Convert to 0-360 degree scale, where 0 is forward and 180 is directly behind
    bearing = (bearing + 360) % 360
    return bearing

# Read one frame to init writer
ret, first = cap.read()
if not ret:
    raise RuntimeError("Could not read video")

out = cv2.VideoWriter(
    OUTPUT,
    cv2.VideoWriter_fourcc(*"mp4v"),
    fps,
    (TARGET_W, TARGET_H)
)

# Make popup window smaller
cv2.namedWindow("YOLO 1080p", cv2.WINDOW_NORMAL)
cv2.resizeWindow("YOLO 1080p", PREVIEW_W, PREVIEW_H)

# Use rectangular imgsz to reduce padding (fallback-safe)
test = cv2.resize(center_crop_to_ar(first), (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)
imgsz = [384, 640]  # (h, w)
try:
    _ = model.predict(test, imgsz=imgsz, device="cpu", verbose=False)
except Exception:
    imgsz = [640, 384]

def process(frame):
    frame = center_crop_to_ar(frame)
    frame1080 = cv2.resize(frame, (TARGET_W, TARGET_H), interpolation=cv2.INTER_AREA)

    # classes=[TARGET_CLASS] makes YOLO return only class 0 detections
    results = model.predict(
        frame1080,
        imgsz=imgsz,
        conf=CONF,
        iou=IOU,
        classes=[TARGET_CLASS],
        device="cpu",
        verbose=False
    )

    r = results[0]
    annotated = frame1080.copy()

    if r.boxes is not None and len(r.boxes) > 0:
        xyxy = r.boxes.xyxy.cpu().numpy()
        confs = r.boxes.conf.cpu().numpy()
        clss = r.boxes.cls.cpu().numpy().astype(int)

        for (x1, y1, x2, y2), cf, cs in zip(xyxy, confs, clss):
            # Safety: only class 0
            if cs != TARGET_CLASS:
                continue

            x1, y1, x2, y2 = map(int, (x1, y1, x2, y2))
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0

            # Compute the bearing angle (relative to the vessel's forward direction)
            ang = bearing_from_x(cx, TARGET_W, HFOV_DEG)

            # Draw bbox + bearing angle
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)

            label = f"{ang:.1f}°"
            cv2.putText(
                annotated, label,
                (x1, max(25, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 255, 0), 2
            )

    # Hard safety: enforce exact writer size
    if annotated.shape[:2] != (TARGET_H, TARGET_W):
        annotated = cv2.resize(annotated, (TARGET_W, TARGET_H), interpolation=cv2.INTER_LINEAR)

    return annotated

# Process first frame
annotated = process(first)
out.write(annotated)

preview = cv2.resize(annotated, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
cv2.imshow("YOLO 1080p", preview)

while True:
    ret, frame = cap.read()
    if not ret:
        break

    annotated = process(frame)
    out.write(annotated)

    preview = cv2.resize(annotated, (PREVIEW_W, PREVIEW_H), interpolation=cv2.INTER_AREA)
    cv2.imshow("YOLO 1080p", preview)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()
