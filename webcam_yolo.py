"""
============================================================
  YOLOV8 WEBCAM FOOD RECOGNITION — Real-time
  
  Features:
  - 30-60 FPS real-time detection
  - Smooth confidence bars
  - Top-3 predictions
  - Screenshot (S), Freeze (F), Quit (Q)

  Install:
    pip install ultralytics opencv-python numpy

  Run:
    python webcam_yolo.py
============================================================
"""

import cv2
import numpy as np
from pathlib import Path
import sys
import time


# ============================================================
# CONFIG
# ============================================================
MODEL_PATH  = "food_best.pt"
CONF_THRESH = 0.25       # Min confidence
SMOOTH      = 0.55       # Prediction smoothing (0=raw, 0.9=very smooth)

# UI Colors (BGR)
C_GREEN  = (80, 210, 100)
C_ORANGE = (60, 160, 230)
C_BLUE   = (220, 160, 60)
C_WHITE  = (235, 235, 235)
C_GRAY   = (140, 140, 150)
C_DARK   = (18, 18, 25)
C_GOLD   = (40, 200, 240)
C_SILVER = (180, 180, 190)
C_BRONZE = (70, 140, 190)
FONT     = cv2.FONT_HERSHEY_SIMPLEX
FONT2    = cv2.FONT_HERSHEY_DUPLEX


# ============================================================
# MODEL LOAD
# ============================================================
def load_model():
    if not Path(MODEL_PATH).exists():
        print(f"ERROR: '{MODEL_PATH}' nahi mila!")
        print("Pehle run karo: python food_yolo_train.py")
        sys.exit(1)

    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: pip install ultralytics")
        sys.exit(1)

    print("YOLOv8 model load ho raha hai...")
    model = YOLO(MODEL_PATH)
    names = model.names   # {0: 'biryani', 1: 'pizza', ...}
    print(f"Model ready! {len(names)} categories.")
    return model, names


# ============================================================
# DRAWING HELPERS
# ============================================================
def shadow_text(img, text, pos, font, scale, color, thick=1):
    x, y = pos
    cv2.putText(img, text, (x+1, y+1), font, scale, (0,0,0), thick+1, cv2.LINE_AA)
    cv2.putText(img, text, pos,         font, scale, color,   thick,   cv2.LINE_AA)


def progress_bar(img, x, y, w, h, val, color, bg=(45, 45, 58)):
    cv2.rectangle(img, (x, y), (x+w, y+h), bg, -1)
    bw = int(w * max(0.0, min(1.0, val)))
    if bw > 0:
        cv2.rectangle(img, (x, y), (x+bw, y+h), color, -1)
    cv2.rectangle(img, (x, y), (x+w, y+h), (70, 70, 85), 1)


def corner_brackets(img, x, y, w, h, color, sz=24, thick=2):
    for pts in [
        [(x, y+sz),(x,y),(x+sz,y)],
        [(x+w-sz,y),(x+w,y),(x+w,y+sz)],
        [(x,y+h-sz),(x,y+h),(x+sz,y+h)],
        [(x+w-sz,y+h),(x+w,y+h),(x+w,y+h-sz)],
    ]:
        for i in range(len(pts)-1):
            cv2.line(img, pts[i], pts[i+1], color, thick, cv2.LINE_AA)


def scan_line(img, fc, x, y, w, h, color):
    p   = (fc % 50) / 50.0
    ly  = int(y + h * p)
    ov  = img.copy()
    cv2.line(ov, (x, ly), (x+w, ly), color, 1)
    cv2.addWeighted(ov, 0.35, img, 0.65, 0, img)


# ============================================================
# SIDE PANEL
# ============================================================
def draw_panel(img, probs, names, px, pw, fh, fps, fc, frozen):
    # Background
    ov = img.copy()
    cv2.rectangle(ov, (px, 0), (px+pw, fh), (8, 8, 16), -1)
    cv2.addWeighted(ov, 0.88, img, 0.12, 0, img)
    cv2.line(img, (px, 0), (px, fh), C_GREEN, 1)

    # Header
    shadow_text(img, "FOOD AI",      (px+12, 36), FONT2, 0.68, C_GREEN, 1)
    shadow_text(img, "YOLOv8 LIVE",  (px+12, 55), FONT,  0.38, C_GRAY,  1)

    # FPS
    fc_color = C_GREEN if fps > 20 else C_ORANGE
    shadow_text(img, f"{fps:.0f}fps", (px+pw-58, 36), FONT, 0.44, fc_color, 1)

    cv2.line(img, (px+10, 66), (px+pw-10, 66), (40, 40, 58), 1)
    shadow_text(img, "TOP PREDICTIONS", (px+12, 88), FONT, 0.37, C_GRAY, 1)

    medals  = [C_GOLD, C_SILVER, C_BRONZE]
    bar_clr = [C_GREEN, (60,170,230), (120,100,220)]
    labels  = ["#1", "#2", "#3"]

    # Top-3
    if probs is not None and len(probs) >= 3:
        top3 = np.argsort(probs)[-3:][::-1]
        for rank, idx in enumerate(top3):
            by   = 106 + rank * 74
            conf = float(probs[idx])
            name = names[idx].replace("_"," ").title()
            if len(name) > 16: name = name[:14]+".."

            cv2.circle(img, (px+20, by+12), 10, medals[rank], -1)
            shadow_text(img, labels[rank], (px+13, by+17), FONT, 0.32, C_DARK, 1)
            shadow_text(img, name,         (px+36, by+17), FONT, 0.46, C_WHITE, 1)
            shadow_text(img, f"{conf*100:.1f}%", (px+pw-54, by+17), FONT, 0.44, medals[rank], 1)
            progress_bar(img, px+12, by+27, pw-24, 8, conf, bar_clr[rank])
    else:
        shadow_text(img, "Scanning...", (px+12, 140), FONT, 0.44, C_GRAY, 1)

    cv2.line(img, (px+10, 340), (px+pw-10, 340), (40,40,58), 1)

    # Controls
    shadow_text(img, "CONTROLS", (px+12, 360), FONT, 0.36, C_GRAY, 1)
    for i, tip in enumerate(["S - Screenshot", "F - Freeze/Resume", "Q - Quit"]):
        shadow_text(img, tip, (px+12, 378+i*19), FONT, 0.36, (155,155,165), 1)

    # Model info
    shadow_text(img, f"{len(names)} categories", (px+12, fh-36), FONT, 0.36, C_GRAY, 1)

    # Live dot
    dot = C_GREEN if (fc//15)%2==0 else (30,30,40)
    cv2.circle(img, (px+12, fh-16), 5, dot, -1)
    shadow_text(img, "LIVE" if not frozen else "FROZEN",
                (px+22, fh-11), FONT, 0.36,
                C_GREEN if not frozen else C_ORANGE, 1)


# ============================================================
# CAMERA OVERLAY
# ============================================================
def draw_cam_overlay(img, cw, top_name, top_conf, fc):
    m = 18
    col = C_GREEN if top_conf > 0.55 else C_ORANGE if top_conf > 0.35 else C_GRAY
    corner_brackets(img, m, m, cw-2*m, img.shape[0]-2*m, col, sz=28, thick=2)
    scan_line(img, fc, m, m, cw-2*m, img.shape[0]-2*m, col)

    # Bottom label
    bh  = 54
    by  = img.shape[0] - bh - m
    ov  = img.copy()
    cv2.rectangle(ov, (m, by), (cw-m, by+bh), (8,8,16), -1)
    cv2.addWeighted(ov, 0.72, img, 0.28, 0, img)

    disp = top_name.replace("_"," ").upper()
    if len(disp) > 20: disp = disp[:18]+".."
    shadow_text(img, disp,                  (m+12, by+22), FONT2, 0.70, col, 1)
    shadow_text(img, f"Conf: {top_conf*100:.1f}%", (m+12, by+44), FONT,  0.42, C_GRAY, 1)


# ============================================================
# MAIN WEBCAM LOOP
# ============================================================
def run():
    model, names = load_model()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: Webcam nahi mili!")
        sys.exit(1)

    CAM_W  = 640
    CAM_H  = 480
    PNL_W  = 240
    TOT_W  = CAM_W + PNL_W

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  CAM_W)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAM_H)

    cv2.namedWindow("Food YOLOv8", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Food YOLOv8", TOT_W, CAM_H)

    smooth_probs = None
    fc = shot_n = 0
    frozen = False
    frozen_frame = None
    last_t = time.time()
    fps    = 0.0
    predict_every = 2    # predict (smooth FPS)

    print("\nWebcam chal raha hai!")
    print("  Khaana camera ke samne rakho")
    print("  S=Screenshot  F=Freeze  Q=Quit\n")

    while True:
        if not frozen:
            ret, frame = cap.read()
            if not ret:
                print("Frame nahi mila.")
                break
            frame = cv2.flip(frame, 1)
        else:
            frame = frozen_frame.copy()

        cam = cv2.resize(frame, (CAM_W, CAM_H))

        # Predict
        if fc % predict_every == 0 and not frozen:
            results = model(cam, verbose=False, imgsz=IMG_SIZE if 'IMG_SIZE' in dir() else 640)
            probs   = results[0].probs.data.cpu().numpy()

            if smooth_probs is None:
                smooth_probs = probs
            else:
                smooth_probs = SMOOTH * smooth_probs + (1-SMOOTH) * probs

        # Canvas
        canvas = np.zeros((CAM_H, TOT_W, 3), dtype=np.uint8)
        canvas[:, :CAM_W] = cam

        sp = smooth_probs if smooth_probs is not None else None
        top_idx  = int(np.argmax(sp)) if sp is not None else 0
        top_conf = float(sp[top_idx]) if sp is not None else 0.0
        top_name = names[top_idx] if sp is not None else "..."

        # FPS
        now = time.time()
        fps = 0.9*fps + 0.1*(1.0/max(now-last_t, 0.001))
        last_t = now

        draw_cam_overlay(canvas, CAM_W, top_name, top_conf, fc)
        draw_panel(canvas, sp, names, CAM_W, PNL_W, CAM_H, fps, fc, frozen)

        cv2.imshow("Food YOLOv8", canvas)
        fc += 1

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('s'):
            fn = f"yolo_snap_{shot_n:03d}.jpg"
            cv2.imwrite(fn, canvas)
            shot_n += 1
            print(f"Saved: {fn}")
        elif key == ord('f'):
            if not frozen:
                frozen_frame = cam.copy()
                frozen = True
                print("Frozen!")
            else:
                frozen = False
                print("Resumed.")

    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    run()
