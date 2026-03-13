"""
Foot Traffic Analytics System
================================
Real-time people counting and foot traffic analysis for retail stores,
entrances, and public spaces using YOLOv5 and DeepSORT-style tracking.

Counts people crossing a configurable virtual line (entry/exit),
tracks occupancy in real time, and exports session analytics to JSON and CSV.

Supports video files, RTSP streams, and single image input.
"""

import cv2
import numpy as np
import argparse
import json
import csv
import os
from datetime import datetime
from pathlib import Path
from collections import defaultdict, deque

import torch


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

# YOLOv5 model — nano for speed, small/medium for better accuracy
DEFAULT_MODEL = "yolov5n"

# Only detect people (COCO class 0)
PERSON_CLASS_ID = 0

# Detection confidence threshold
CONFIDENCE_THRESHOLD = 0.40

# NMS IoU threshold
NMS_IOU = 0.45

# Counting line position as fraction of frame height (0.0 = top, 1.0 = bottom)
# Objects crossing this line are counted as entries or exits
DEFAULT_LINE_POSITION = 0.50

# Pixels of tolerance around the counting line — prevents double counting
LINE_TOLERANCE = 8

# Maximum frames to keep a track alive without a detection match
MAX_LOST_FRAMES = 15

# Trail length for visualizing movement paths
TRAIL_LENGTH = 40

# Colors (BGR)
COLOR_LINE       = (0, 200, 255)   # Counting line — yellow
COLOR_ENTRY      = (0, 255, 0)     # Entry count — green
COLOR_EXIT       = (0, 0, 255)     # Exit count  — red
COLOR_BOX        = (255, 180, 0)   # Bounding box — blue
COLOR_TRAIL      = (180, 100, 255) # Motion trail  — purple
COLOR_OCCUPANCY  = (255, 255, 255) # Occupancy HUD — white

# Font settings
FONT           = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE     = 0.6
FONT_THICKNESS = 2


# ---------------------------------------------------------------------------
# Kalman Filter Tracker (single object)
# ---------------------------------------------------------------------------

class KalmanTracker:
    """
    Kalman Filter for tracking a single bounding box over time.
    State: [cx, cy, w, h, vx, vy, vw, vh] — position + velocity
    Uses constant velocity motion model for smooth prediction.
    """

    _id_counter = 0  # Global ID counter for unique track IDs

    def __init__(self, bbox):
        """
        Initialize tracker with first detection bounding box.

        Args:
            bbox (tuple): (x1, y1, x2, y2) initial bounding box
        """
        KalmanTracker._id_counter += 1
        self.id        = KalmanTracker._id_counter
        self.lost      = 0      # Frames since last successful match
        self.hits      = 1      # Total number of successful matches
        self.counted   = False  # Whether this track has been counted at the line

        # Initialize 8-state, 4-measurement Kalman Filter
        self.kf = cv2.KalmanFilter(8, 4)

        # Measurement matrix — we observe cx, cy, w, h
        self.kf.measurementMatrix = np.eye(4, 8, dtype=np.float32)

        # Transition matrix — constant velocity model
        F = np.eye(8, dtype=np.float32)
        for i in range(4):
            F[i, i + 4] = 1.0
        self.kf.transitionMatrix = F

        # Noise covariance matrices
        self.kf.processNoiseCov     = np.eye(8, dtype=np.float32) * 1e-2
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * 1e-1

        # Set initial state from first detection
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w,  h  = float(x2 - x1), float(y2 - y1)

        self.kf.statePre  = np.array([[cx], [cy], [w], [h],
                                       [0],  [0],  [0], [0]], dtype=np.float32)
        self.kf.statePost = self.kf.statePre.copy()

        # Store previous center for direction detection
        self.prev_cy = cy

    def predict(self):
        """
        Predict next bounding box position.

        Returns:
            tuple: Predicted (x1, y1, x2, y2)
        """
        pred       = self.kf.predict()
        cx, cy, w, h = pred[0,0], pred[1,0], pred[2,0], pred[3,0]
        return self._to_bbox(cx, cy, w, h)

    def update(self, bbox):
        """
        Correct Kalman state with a new matched detection.

        Args:
            bbox (tuple): Matched (x1, y1, x2, y2)
        """
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        w,  h  = float(x2 - x1), float(y2 - y1)

        # Save previous cy before updating (used for crossing direction)
        self.prev_cy = self.get_center()[1]

        meas = np.array([[cx], [cy], [w], [h]], dtype=np.float32)
        self.kf.correct(meas)

        self.lost  = 0
        self.hits += 1

    def get_center(self):
        """
        Get current estimated center position.

        Returns:
            tuple: (cx, cy)
        """
        s = self.kf.statePost
        return (int(s[0, 0]), int(s[1, 0]))

    def get_bbox(self):
        """
        Get current estimated bounding box.

        Returns:
            tuple: (x1, y1, x2, y2)
        """
        s = self.kf.statePost
        cx, cy, w, h = s[0,0], s[1,0], s[2,0], s[3,0]
        return self._to_bbox(cx, cy, w, h)

    @staticmethod
    def _to_bbox(cx, cy, w, h):
        return (int(cx - w/2), int(cy - h/2),
                int(cx + w/2), int(cy + h/2))


# ---------------------------------------------------------------------------
# Multi-Object Tracker
# ---------------------------------------------------------------------------

class MultiTracker:
    """
    Manages multiple KalmanTracker instances.
    Matches detections to existing tracks using IoU-based greedy assignment.
    New tracks are created for unmatched detections.
    Dead tracks are removed after MAX_LOST_FRAMES frames.
    """

    def __init__(self, iou_threshold=0.30, max_lost=MAX_LOST_FRAMES):
        """
        Args:
            iou_threshold (float): Minimum IoU to match detection to track
            max_lost (int): Frames before removing an unmatched track
        """
        self.trackers      = []
        self.iou_threshold = iou_threshold
        self.max_lost      = max_lost

    def _iou(self, a, b):
        """
        Calculate Intersection over Union between two boxes.

        Args:
            a, b (tuple): (x1, y1, x2, y2)

        Returns:
            float: IoU score in [0, 1]
        """
        xA = max(a[0], b[0]);  yA = max(a[1], b[1])
        xB = min(a[2], b[2]);  yB = min(a[3], b[3])
        inter = max(0, xB - xA) * max(0, yB - yA)
        if inter == 0:
            return 0.0
        areaA = (a[2]-a[0]) * (a[3]-a[1])
        areaB = (b[2]-b[0]) * (b[3]-b[1])
        return inter / float(areaA + areaB - inter)

    def update(self, detections):
        """
        Update all tracks with new detections.

        Args:
            detections (list): List of (x1, y1, x2, y2) bounding boxes

        Returns:
            list: Active KalmanTracker objects after update
        """
        # Predict next position for all existing tracks
        predicted = [t.predict() for t in self.trackers]

        matched_det   = set()
        matched_track = set()

        # Build all possible (IoU, det_idx, track_idx) pairs, sort by IoU desc
        pairs = []
        for d_idx, det in enumerate(detections):
            for t_idx, pred in enumerate(predicted):
                iou = self._iou(det, pred)
                if iou >= self.iou_threshold:
                    pairs.append((iou, d_idx, t_idx))
        pairs.sort(reverse=True)

        # Greedy assignment — best IoU pairs first
        for iou, d_idx, t_idx in pairs:
            if d_idx in matched_det or t_idx in matched_track:
                continue
            self.trackers[t_idx].update(detections[d_idx])
            matched_det.add(d_idx)
            matched_track.add(t_idx)

        # Increment lost counter for unmatched tracks
        for t_idx, tracker in enumerate(self.trackers):
            if t_idx not in matched_track:
                tracker.lost += 1

        # Create new trackers for unmatched detections
        for d_idx, det in enumerate(detections):
            if d_idx not in matched_det:
                self.trackers.append(KalmanTracker(det))

        # Remove dead tracks
        self.trackers = [t for t in self.trackers if t.lost <= self.max_lost]

        return self.trackers


# ---------------------------------------------------------------------------
# Foot Traffic Counter
# ---------------------------------------------------------------------------

class FootTrafficCounter:
    """
    Counts people crossing a virtual horizontal counting line.

    Direction logic:
    - Entry: center crosses line from top → bottom (cy increases past line)
    - Exit:  center crosses line from bottom → top (cy decreases past line)

    Maintains per-session counts and logs crossing events with timestamps.
    """

    def __init__(self, line_y, tolerance=LINE_TOLERANCE):
        """
        Args:
            line_y (int): Y-coordinate of the counting line in pixels
            tolerance (int): Pixel band around line to detect crossing
        """
        self.line_y    = line_y
        self.tolerance = tolerance
        self.entries   = 0
        self.exits     = 0
        self.events    = []   # Log of crossing events

    @property
    def occupancy(self):
        """Current estimated occupancy = entries - exits (floor 0)."""
        return max(0, self.entries - self.exits)

    def check_crossing(self, tracker):
        """
        Check if a tracked object has crossed the counting line this frame.
        Updates entry/exit counts and logs the event if a crossing is detected.

        Args:
            tracker (KalmanTracker): Active tracker to check

        Returns:
            str or None: 'entry', 'exit', or None if no crossing
        """
        if tracker.counted:
            return None  # Already counted — prevent double counting

        cx, cy    = tracker.get_center()
        prev_cy   = tracker.prev_cy
        line      = self.line_y

        crossed_down = prev_cy < line - self.tolerance and cy >= line - self.tolerance
        crossed_up   = prev_cy > line + self.tolerance and cy <= line + self.tolerance

        direction = None
        if crossed_down:
            self.entries  += 1
            direction      = "entry"
            tracker.counted = True
        elif crossed_up:
            self.exits    += 1
            direction      = "exit"
            tracker.counted = True

        if direction:
            self.events.append({
                "timestamp": datetime.now().isoformat(),
                "track_id":  tracker.id,
                "direction": direction,
                "position":  (cx, cy)
            })

        return direction


# ---------------------------------------------------------------------------
# Main Analytics System
# ---------------------------------------------------------------------------

class FootTrafficSystem:
    """
    Combines YOLOv5 detection, multi-object tracking, and foot traffic counting
    into a full real-time analytics pipeline.

    Tracks people across frames, counts entries and exits at a virtual line,
    and provides live occupancy monitoring.
    """

    def __init__(self, model_name=DEFAULT_MODEL, line_position=DEFAULT_LINE_POSITION):
        """
        Initialize the detection model, tracker, and counter.

        Args:
            model_name (str): YOLOv5 model variant (yolov5n, yolov5s, yolov5m)
            line_position (float): Counting line as fraction of frame height
        """
        print(f"[INFO] Loading YOLOv5 model: {model_name}")
        self.model = torch.hub.load(
            "ultralytics/yolov5", model_name,
            pretrained=True, trust_repo=True
        )
        self.model.conf   = CONFIDENCE_THRESHOLD
        self.model.iou    = NMS_IOU
        self.model.classes = [PERSON_CLASS_ID]  # Only detect people

        self.line_position = line_position
        self.tracker       = MultiTracker()
        self.counter       = None   # Initialized once frame size is known
        self.trails        = defaultdict(lambda: deque(maxlen=TRAIL_LENGTH))
        self.frame_count   = 0
        print("[INFO] Foot Traffic System ready.")

    def _init_counter(self, frame_height):
        """
        Initialize the counting line based on actual frame height.
        Called once on the first frame.

        Args:
            frame_height (int): Height of the video frame in pixels
        """
        line_y       = int(frame_height * self.line_position)
        self.counter = FootTrafficCounter(line_y=line_y)
        print(f"[INFO] Counting line set at y={line_y} ({self.line_position*100:.0f}% of frame)")

    def detect(self, frame):
        """
        Run YOLOv5 person detection on a single frame.

        Args:
            frame (np.ndarray): BGR input frame

        Returns:
            list: List of (x1, y1, x2, y2) bounding boxes for detected people
        """
        rgb     = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = self.model(rgb)
        preds   = results.xyxy[0].cpu().numpy()

        boxes = []
        for *xyxy, conf, cls in preds:
            if int(cls) != PERSON_CLASS_ID:
                continue
            boxes.append(tuple(map(int, xyxy)))
        return boxes

    def process(self, frame):
        """
        Run the full pipeline on a single frame:
        1. Detect people with YOLOv5
        2. Update multi-object tracker
        3. Check for line crossings
        4. Update motion trails
        5. Annotate and return frame

        Args:
            frame (np.ndarray): BGR input frame

        Returns:
            np.ndarray: Annotated frame with tracking, counting line, and HUD
        """
        h, w = frame.shape[:2]
        self.frame_count += 1

        # Initialize counter on first frame
        if self.counter is None:
            self._init_counter(h)

        # Step 1 — Detect people
        boxes = self.detect(frame)

        # Step 2 — Update tracker with detections
        active_tracks = self.tracker.update(boxes)

        # Step 3 — Check crossings + update trails
        for track in active_tracks:
            cx, cy = track.get_center()
            self.trails[track.id].append((cx, cy))
            self.counter.check_crossing(track)

        # Step 4 — Annotate frame
        frame = self._annotate(frame, active_tracks, w, h)
        return frame

    def _annotate(self, frame, tracks, w, h):
        """
        Draw all visual elements onto the frame.

        Args:
            frame (np.ndarray): BGR input frame
            tracks (list): Active KalmanTracker objects
            w, h (int): Frame dimensions

        Returns:
            np.ndarray: Annotated frame
        """
        line_y = self.counter.line_y

        # --- Draw counting line ---
        cv2.line(frame, (0, line_y), (w, line_y), COLOR_LINE, 2)
        cv2.putText(frame, "Counting Line", (10, line_y - 8),
                    FONT, 0.45, COLOR_LINE, 1)

        # --- Draw motion trails ---
        for tid, trail in self.trails.items():
            pts = list(trail)
            for i in range(1, len(pts)):
                if pts[i-1] is None or pts[i] is None:
                    continue
                alpha     = i / len(pts)
                thickness = max(1, int(3 * alpha))
                color     = tuple(int(c * alpha) for c in COLOR_TRAIL)
                cv2.line(frame, pts[i-1], pts[i], color, thickness)

        # --- Draw bounding boxes and track IDs ---
        for track in tracks:
            x1, y1, x2, y2 = track.get_bbox()
            cx, cy          = track.get_center()

            cv2.rectangle(frame, (x1, y1), (x2, y2), COLOR_BOX, FONT_THICKNESS)
            cv2.circle(frame, (cx, cy), 4, COLOR_BOX, -1)

            label = f"ID:{track.id}"
            (tw, th), _ = cv2.getTextSize(label, FONT, FONT_SCALE, FONT_THICKNESS)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), COLOR_BOX, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 4),
                        FONT, FONT_SCALE, (255, 255, 255), FONT_THICKNESS)

        # --- HUD panel (top-left) ---
        hud_lines = [
            (f"Entries:   {self.counter.entries}", COLOR_ENTRY),
            (f"Exits:     {self.counter.exits}",   COLOR_EXIT),
            (f"Occupancy: {self.counter.occupancy}", COLOR_OCCUPANCY),
            (f"In frame:  {len(tracks)}",           COLOR_OCCUPANCY),
        ]
        panel_x, panel_y = 10, 10
        panel_h = len(hud_lines) * 28 + 10
        overlay = frame.copy()
        cv2.rectangle(overlay, (panel_x - 5, panel_y - 5),
                      (220, panel_y + panel_h), (30, 30, 30), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        for i, (text, color) in enumerate(hud_lines):
            y = panel_y + 20 + i * 28
            cv2.putText(frame, text, (panel_x, y),
                        FONT, 0.6, color, FONT_THICKNESS)

        # --- Timestamp (top-right) ---
        ts = datetime.now().strftime("%Y-%m-%d  %H:%M:%S")
        (tw, _), _ = cv2.getTextSize(ts, FONT, 0.45, 1)
        cv2.putText(frame, ts, (w - tw - 10, 20),
                    FONT, 0.45, (200, 200, 200), 1)

        return frame

    def export_report(self, output_dir):
        """
        Export session analytics as JSON and CSV files.

        Args:
            output_dir (str): Directory to save the report files
        """
        if self.counter is None:
            return

        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")

        # JSON — full event log
        report = {
            "session_start": ts,
            "total_entries":  self.counter.entries,
            "total_exits":    self.counter.exits,
            "peak_occupancy": max(
                (e["direction"] == "entry") - (e["direction"] == "exit")
                for e in self.counter.events
            ) if self.counter.events else 0,
            "events": self.counter.events
        }
        json_path = os.path.join(output_dir, f"traffic_report_{ts}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"[INFO] JSON report saved: {json_path}")

        # CSV — one row per crossing event
        csv_path = os.path.join(output_dir, f"traffic_events_{ts}.csv")
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["timestamp", "track_id",
                                                    "direction", "position"])
            writer.writeheader()
            for event in self.counter.events:
                writer.writerow({
                    "timestamp":  event["timestamp"],
                    "track_id":   event["track_id"],
                    "direction":  event["direction"],
                    "position":   str(event["position"])
                })
        print(f"[INFO] CSV events saved: {csv_path}")


# ---------------------------------------------------------------------------
# Processing Modes
# ---------------------------------------------------------------------------

def run_stream(system, source, output_dir, save_video=False):
    """
    Run foot traffic analytics on a live stream or video file.
    Press 'q' to quit, 's' to save a snapshot.

    Args:
        system (FootTrafficSystem): Initialized analytics system
        source (int or str): Webcam index, video file path, or RTSP URL
        output_dir (str): Directory to save outputs
        save_video (bool): Whether to record the annotated output
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open source: {source}")
        return

    width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0

    writer = None
    if save_video:
        os.makedirs(output_dir, exist_ok=True)
        ts       = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = os.path.join(output_dir, f"traffic_{ts}.mp4")
        fourcc   = cv2.VideoWriter_fourcc(*"mp4v")
        writer   = cv2.VideoWriter(out_path, fourcc, fps, (width, height))
        print(f"[INFO] Recording to: {out_path}")

    print("[INFO] Started. Press 'q' to quit, 's' to snapshot.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        annotated = system.process(frame)
        display   = cv2.resize(annotated, (1280, 720)) if width > 1280 else annotated

        if writer:
            writer.write(annotated)

        cv2.imshow("Foot Traffic Analytics", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("s"):
            os.makedirs(output_dir, exist_ok=True)
            snap_ts   = datetime.now().strftime("%Y%m%d_%H%M%S")
            snap_path = os.path.join(output_dir, f"snapshot_{snap_ts}.jpg")
            cv2.imwrite(snap_path, annotated)
            print(f"[INFO] Snapshot saved: {snap_path}")

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()
    system.export_report(output_dir)


def run_image(system, image_path, output_dir):
    """
    Run detection and annotation on a single image file.

    Args:
        system (FootTrafficSystem): Initialized analytics system
        image_path (str): Input image path
        output_dir (str): Output directory
    """
    frame = cv2.imread(image_path)
    if frame is None:
        print(f"[ERROR] Cannot read: {image_path}")
        return

    annotated = system.process(frame)
    os.makedirs(output_dir, exist_ok=True)
    stem     = Path(image_path).stem
    out_path = os.path.join(output_dir, f"{stem}_analytics.jpg")
    cv2.imwrite(out_path, annotated)
    print(f"[INFO] Saved: {out_path}")
    system.export_report(output_dir)


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Foot Traffic Analytics — Real-time people counting using YOLOv5"
    )
    parser.add_argument(
        "--mode", choices=["stream", "image"],
        default="stream", help="Processing mode (default: stream)"
    )
    parser.add_argument(
        "--input", default="0",
        help="Webcam index (0), video file path, or RTSP URL (default: 0)"
    )
    parser.add_argument(
        "--output", default="output",
        help="Output directory for reports and snapshots (default: output)"
    )
    parser.add_argument(
        "--model", default=DEFAULT_MODEL,
        help="YOLOv5 model variant: yolov5n, yolov5s, yolov5m (default: yolov5n)"
    )
    parser.add_argument(
        "--line", type=float, default=DEFAULT_LINE_POSITION,
        help="Counting line position as fraction of frame height 0.0-1.0 (default: 0.5)"
    )
    parser.add_argument(
        "--save-video", action="store_true",
        help="Record annotated output video to disk"
    )
    return parser.parse_args()


def main():
    args   = parse_args()
    system = FootTrafficSystem(model_name=args.model, line_position=args.line)

    if args.mode == "image":
        run_image(system, args.input, args.output)
    else:
        source = int(args.input) if args.input.isdigit() else args.input
        run_stream(system, source, args.output, save_video=args.save_video)


if __name__ == "__main__":
    main()
