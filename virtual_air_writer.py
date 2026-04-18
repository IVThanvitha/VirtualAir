"""
Virtual Air Writing System using Computer Vision
================================================
Author: Virtual Air Project
Technologies: OpenCV, MediaPipe, NumPy, Python

Gesture Mapping:
  ☝️  Index finger only     → Draw mode
  ✌️  Index + Middle        → Color select mode
  🖐️  Index + Middle + Ring → Eraser mode
  ✋  All fingers up         → Clear canvas
  👍  Thumb only             → Save image
"""

import cv2
import mediapipe as mp
import numpy as np
import os
import time
import math
from collections import deque
from datetime import datetime


# ─────────────────────────── CONFIGURATION ────────────────────────────────── #

CANVAS_ALPHA      = 0.85   # Canvas opacity blended onto feed
BRUSH_THICKNESS   = 8      # Default brush thickness
ERASER_THICKNESS  = 60     # Eraser circle size
SMOOTHING_BUFFER  = 6      # Number of points for smoothing
MIN_DIST          = 5      # Min pixel distance to register a new point
SAVE_DIR          = "saved_drawings"

# Color palette  (BGR)
COLORS = [
    {"name": "Sky Blue",   "bgr": (235, 180, 52),  "hex": "#34B4EB"},
    {"name": "Neon Green", "bgr": (50,  230, 80),   "hex": "#32E650"},
    {"name": "Hot Pink",   "bgr": (100, 50,  245),  "hex": "#F532C8"},
    {"name": "Gold",       "bgr": (30,  210, 255),  "hex": "#FFD21E"},
    {"name": "White",      "bgr": (255, 255, 255),  "hex": "#FFFFFF"},
    {"name": "Cyan",       "bgr": (255, 220, 50),   "hex": "#32DCFF"},
]

# UI measurements
HEADER_H       = 110
PALETTE_Y      = 20
PALETTE_R      = 28
PALETTE_GAP    = 70
PALETTE_START  = 160

# ──────────────────────────── HAND DETECTOR ───────────────────────────────── #

class HandDetector:
    """Wraps MediaPipe Hands for landmark detection using Tasks API."""

    def __init__(self, max_hands=1, detection_conf=0.75, tracking_conf=0.75):
        from mediapipe.tasks import python
        from mediapipe.tasks.python import vision
        base_options = python.BaseOptions(model_asset_path='hand_landmarker.task')
        options = vision.HandLandmarkerOptions(
            base_options=base_options,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_conf,
            min_hand_presence_confidence=tracking_conf,
            min_tracking_confidence=tracking_conf
        )
        self.detector = vision.HandLandmarker.create_from_options(options)

    def find_hands(self, frame, draw=True):
        """Process frame and return landmarks."""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self.detector.detect(mp_image)
        lm_list = []

        if result.hand_landmarks:
            h, w, _ = frame.shape
            for hand_landmarks in result.hand_landmarks:
                for lm in hand_landmarks:
                    cx, cy = int(lm.x * w), int(lm.y * h)
                    lm_list.append((cx, cy))
                    if draw:
                        cv2.circle(frame, (cx, cy), 5, (200, 200, 255), cv2.FILLED)
                # Just draw simple lines for the main skeleton if draw is True
                if draw and len(hand_landmarks) == 21:
                    connections = [
                        (0,1), (1,2), (2,3), (3,4),       # Thumb
                        (0,5), (5,6), (6,7), (7,8),       # Index
                        (5,9), (9,10), (10,11), (11,12),  # Middle
                        (9,13), (13,14), (14,15), (15,16),# Ring
                        (13,17), (17,18), (18,19), (19,20),# Pinky
                        (0,17)                            # Palm base
                    ]
                    for start_idx, end_idx in connections:
                        start_pt = (int(hand_landmarks[start_idx].x * w), int(hand_landmarks[start_idx].y * h))
                        end_pt = (int(hand_landmarks[end_idx].x * w), int(hand_landmarks[end_idx].y * h))
                        cv2.line(frame, start_pt, end_pt, (200, 200, 255), 2)
                        
        return lm_list

    def fingers_up(self, lm_list):
        """Return list of 5 booleans [thumb, index, middle, ring, pinky]."""
        if len(lm_list) < 21:
            return []

        fingers = []
        # Thumb (compare x since thumb is horizontal)
        fingers.append(lm_list[4][0] < lm_list[3][0])
        # Other fingers: tip y < pip y  →  finger is up
        tips = [8, 12, 16, 20]
        pips = [6, 10, 14, 18]
        for tip, pip in zip(tips, pips):
            fingers.append(lm_list[tip][1] < lm_list[pip][1])
        return fingers


# ──────────────────────────── GESTURE RECOGNIZER ─────────────────────────── #

class GestureRecognizer:
    GESTURES = {
        "DRAW":         (False, True,  False, False, False),
        "COLOR_SELECT": (False, True,  True,  False, False),
        "ERASE":        (False, True,  True,  True,  False),
        "CLEAR":        (True,  True,  True,  True,  True),
        "SAVE":         (True,  False, False, False, False),
    }

    def __init__(self, hold_frames=6):
        self._prev       = None
        self._counter    = 0
        self._hold       = hold_frames
        self.current     = "NONE"

    def recognize(self, fingers):
        if not fingers:
            self._reset()
            return self.current

        state = tuple(fingers)
        candidate = "NONE"
        for name, pattern in self.GESTURES.items():
            if state == pattern:
                candidate = name
                break

        if candidate == self._prev:
            self._counter += 1
        else:
            self._prev    = candidate
            self._counter = 1

        if self._counter >= self._hold:
            self.current = candidate
        return self.current

    def _reset(self):
        self._prev    = None
        self._counter = 0
        self.current  = "NONE"


# ──────────────────────────── CANVAS ─────────────────────────────────────── #

class Canvas:
    def __init__(self, width, height):
        self.w = width
        self.h = height
        self.reset()

    def reset(self):
        self.layer = np.zeros((self.h, self.w, 3), dtype=np.uint8)

    def draw_stroke(self, pts, color, thickness):
        if len(pts) < 2:
            return
        pts_np = np.array(list(pts), dtype=np.int32)
        for i in range(1, len(pts_np)):
            cv2.line(self.layer, tuple(pts_np[i-1]), tuple(pts_np[i]),
                     color, thickness, cv2.LINE_AA)

    def erase(self, center, radius):
        cv2.circle(self.layer, center, radius, (0, 0, 0), -1)

    def save(self, directory=SAVE_DIR):
        os.makedirs(directory, exist_ok=True)
        ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = os.path.join(directory, f"drawing_{ts}.png")
        # Save on white background
        bg = np.ones((self.h, self.w, 3), dtype=np.uint8) * 255
        mask = np.any(self.layer != [0, 0, 0], axis=-1)
        bg[mask] = self.layer[mask]
        cv2.imwrite(path, bg)
        return path

    def blend_onto(self, frame):
        """Overlay canvas onto frame using mask."""
        mask = np.any(self.layer != [0, 0, 0], axis=-1)
        out  = frame.copy()
        out[mask] = cv2.addWeighted(
            frame, 1 - CANVAS_ALPHA, self.layer, CANVAS_ALPHA, 0
        )[mask]
        return out


# ──────────────────────────── UI RENDERER ────────────────────────────────── #

class UIRenderer:
    def __init__(self, width, height):
        self.w  = width
        self.h  = height
        self._save_msg     = ""
        self._save_timer   = 0
        self._clear_flash  = False
        self._clear_timer  = 0

    def notify_save(self, path):
        self._save_msg   = f"Saved: {os.path.basename(path)}"
        self._save_timer = time.time()

    def notify_clear(self):
        self._clear_flash = True
        self._clear_timer = time.time()

    def render(self, frame, gesture, color_idx, fps, lm_list, fingers):
        frame = self._draw_header(frame, gesture, color_idx, fps)
        frame = self._draw_save_toast(frame)
        frame = self._draw_gesture_label(frame, gesture, lm_list, fingers)
        frame = self._draw_fps(frame, fps)
        return frame

    # ── internal helpers ── #

    def _draw_header(self, frame, gesture, color_idx, fps):
        # Dark translucent header bar
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (self.w, HEADER_H), (15, 15, 25), -1)
        frame = cv2.addWeighted(overlay, 0.72, frame, 0.28, 0)

        # Title
        cv2.putText(frame, "Virtual Air Writer", (14, 42),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.15, (200, 200, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, "CV Gesture System", (16, 72),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, (130, 130, 160), 1, cv2.LINE_AA)

        # Divider
        cv2.line(frame, (0, HEADER_H), (self.w, HEADER_H), (60, 60, 90), 2)

        # Color swatches
        for i, col in enumerate(COLORS):
            cx = PALETTE_START + i * PALETTE_GAP
            cy = PALETTE_Y + HEADER_H // 2
            thickness = -1
            cv2.circle(frame, (cx, cy), PALETTE_R, col["bgr"], thickness)
            if i == color_idx:
                cv2.circle(frame, (cx, cy), PALETTE_R + 5, (255, 255, 255), 3)
                cv2.circle(frame, (cx, cy), PALETTE_R + 8, col["bgr"], 2)

        # Color label
        lbl = COLORS[color_idx]["name"]
        lx  = PALETTE_START + len(COLORS) * PALETTE_GAP - 10
        cv2.putText(frame, lbl, (lx, HEADER_H // 2 + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, COLORS[color_idx]["bgr"], 1, cv2.LINE_AA)

        return frame

    def _draw_gesture_label(self, frame, gesture, lm_list, fingers):
        labels = {
            "DRAW":         ("✏ Drawing",        (80,  230, 80)),
            "COLOR_SELECT": ("🎨 Color Select",   (80,  180, 255)),
            "ERASE":        ("🧹 Eraser",          (80,  80,  255)),
            "CLEAR":        ("🗑 Clear",            (60,  60,  220)),
            "SAVE":         ("💾 Saving...",        (50,  210, 255)),
            "NONE":         ("👁 Detecting...",     (140, 140, 160)),
        }
        text, color = labels.get(gesture, ("", (255, 255, 255)))
        cv2.putText(frame, text, (14, self.h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)

        # Show finger state
        if fingers:
            icons = ["👍", "☝", "🖕", "💍", "🤙"]
            names = ["T", "I", "M", "R", "P"]
            for j, (up, name) in enumerate(zip(fingers, names)):
                c = (80, 230, 80) if up else (80, 80, 100)
                x = self.w - 180 + j * 32
                cv2.circle(frame, (x, self.h - 30), 10, c, -1)
                cv2.putText(frame, name, (x - 5, self.h - 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.32, (255, 255, 255), 1)

        return frame

    def _draw_save_toast(self, frame):
        if self._save_msg and (time.time() - self._save_timer < 3.0):
            tw, th = 480, 44
            tx = (self.w - tw) // 2
            ty = self.h - 90
            overlay = frame.copy()
            cv2.rectangle(overlay, (tx, ty), (tx + tw, ty + th), (20, 160, 20), -1)
            cv2.rectangle(overlay, (tx, ty), (tx + tw, ty + th), (80, 255, 80), 2)
            frame = cv2.addWeighted(overlay, 0.85, frame, 0.15, 0)
            cv2.putText(frame, self._save_msg, (tx + 10, ty + 29),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (220, 255, 220), 1, cv2.LINE_AA)
        elif time.time() - self._save_timer >= 3.0:
            self._save_msg = ""
        return frame

    def _draw_fps(self, frame, fps):
        cv2.putText(frame, f"{int(fps)} FPS", (self.w - 95, self.h - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (160, 160, 200), 1, cv2.LINE_AA)
        return frame


# ──────────────────────────── ERASER RING ────────────────────────────────── #

def draw_eraser_cursor(frame, pos):
    """Animated eraser ring at fingertip."""
    cv2.circle(frame, pos, ERASER_THICKNESS, (255, 255, 255), 3)
    cv2.circle(frame, pos, ERASER_THICKNESS - 4, (80, 80, 80), 1)
    cv2.putText(frame, "E", (pos[0] - 8, pos[1] + 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)


# ──────────────────────────── COLOR SELECTOR LOGIC ───────────────────────── #

def select_color_from_palette(x, color_idx):
    """Snap color index based on x position of fingertip."""
    for i in range(len(COLORS)):
        cx = PALETTE_START + i * PALETTE_GAP
        if abs(x - cx) < PALETTE_R + 10:
            return i
    return color_idx


# ──────────────────────────── MAIN APPLICATION ───────────────────────────── #

def main():
    print("\n" + "=" * 58)
    print("  [Virtual Air Writing System - Starting...]")
    print("=" * 58)
    print("  1) Index finger up      -> Draw")
    print("  2) Index + Middle       -> Change color")
    print("  3) Index+Middle+Ring    -> Erase")
    print("  4) All fingers up       -> Clear canvas")
    print("  5) Thumb only           -> Save drawing")
    print("  [Q] Keyboard Q          -> Quit")
    print("=" * 58 + "\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[!] Could not open webcam. Check camera connection.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    W = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    detector   = HandDetector()
    recognizer = GestureRecognizer(hold_frames=5)
    canvas     = Canvas(W, H)
    ui         = UIRenderer(W, H)

    color_idx      = 0
    prev_pt        = None
    smooth_buf     = deque(maxlen=SMOOTHING_BUFFER)
    prev_save_gest = False
    prev_clr_gest  = False

    # FPS
    fps_buf = deque(maxlen=30)
    t_prev  = time.time()

    cv2.namedWindow("Virtual Air Writer", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Virtual Air Writer", W, H)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[!] Frame read error - retrying ...")
            continue

        frame  = cv2.flip(frame, 1)   # Mirror
        lm_list = detector.find_hands(frame, draw=True)
        fingers  = detector.fingers_up(lm_list)
        gesture  = recognizer.recognize(fingers)

        # FPS calculation
        t_now = time.time()
        fps_buf.append(1.0 / max(t_now - t_prev, 1e-6))
        t_prev = t_now
        fps    = sum(fps_buf) / len(fps_buf)

        # ── Index fingertip position ──
        tip = lm_list[8] if len(lm_list) > 8 else None

        # ──────────────── GESTURE ACTIONS ────────────────── #

        # DRAW
        if gesture == "DRAW" and tip:
            if tip[1] > HEADER_H:         # Must be below header
                smooth_buf.append(tip)
                if prev_pt and math.dist(prev_pt, tip) > MIN_DIST:
                    canvas.draw_stroke(smooth_buf, COLORS[color_idx]["bgr"], BRUSH_THICKNESS)
                prev_pt = tip
            else:
                prev_pt = None
                smooth_buf.clear()
        else:
            prev_pt = None
            smooth_buf.clear()

        # COLOR SELECT — hover over palette in header region
        if gesture == "COLOR_SELECT" and tip:
            if tip[1] < HEADER_H:
                color_idx = select_color_from_palette(tip[0], color_idx)

        # ERASE
        if gesture == "ERASE" and tip:
            canvas.erase(tip, ERASER_THICKNESS)
            draw_eraser_cursor(frame, tip)

        # CLEAR (trigger once per gesture onset)
        is_clear = gesture == "CLEAR"
        if is_clear and not prev_clr_gest:
            canvas.reset()
            ui.notify_clear()
        prev_clr_gest = is_clear

        # SAVE (trigger once per gesture onset)
        is_save = gesture == "SAVE"
        if is_save and not prev_save_gest:
            path = canvas.save()
            ui.notify_save(path)
            print(f"[*] Saved -> {path}")
        prev_save_gest = is_save

        # ──────────────── RENDER ────────────────────────── #

        # Blend canvas
        frame = canvas.blend_onto(frame)

        # Draw brush preview dot at fingertip
        if tip and gesture == "DRAW" and tip[1] > HEADER_H:
            cv2.circle(frame, tip, BRUSH_THICKNESS // 2 + 2,
                       COLORS[color_idx]["bgr"], -1)
            cv2.circle(frame, tip, BRUSH_THICKNESS // 2 + 4,
                       (255, 255, 255), 1)

        # Render UI
        frame = ui.render(frame, gesture, color_idx, fps, lm_list, fingers)

        cv2.imshow("Virtual Air Writer", frame)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q") or key == ord("Q"):
            print("\n[Exiting Virtual Air Writer...]")
            break
        elif key == ord("s"):
            path = canvas.save()
            ui.notify_save(path)
            print(f"[*] Saved -> {path}")
        elif key == ord("c"):
            canvas.reset()

    cap.release()
    cv2.destroyAllWindows()
    print("[Session ended.]\n")


if __name__ == "__main__":
    main()
