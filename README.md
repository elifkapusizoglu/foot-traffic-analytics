# Foot Traffic Analytics

Real-time **people counting** and **foot traffic analysis** for retail stores, entrances, and public spaces.  
Built with **YOLOv5** for person detection and a custom **Kalman Filter + IoU tracker** for persistent multi-object tracking.

Counts entries and exits across a configurable virtual line, tracks live occupancy, and exports session reports to **JSON** and **CSV**.

---

## Features

- Real-time person detection using YOLOv5 (people only — no unnecessary class overhead)
- Multi-object tracking with Kalman Filter prediction and IoU-based greedy assignment
- Virtual counting line — configurable position, counts entries and exits separately
- Live occupancy monitoring (entries − exits)
- Motion trail visualization per tracked person
- Semi-transparent HUD overlay with live counts
- Session report export: JSON (full event log) + CSV (one row per crossing event)
- RTSP stream support for IP cameras
- Optional annotated video recording

---

## Project Structure

```
foot-traffic-analytics/
├── src/
│   └── analytics.py       # Full pipeline: detection, tracking, counting, export
├── samples/               # Place test videos or images here
├── output/                # Annotated outputs, snapshots, and reports saved here
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/yourusername/foot-traffic-analytics.git
cd foot-traffic-analytics
pip install -r requirements.txt
```

YOLOv5 weights are downloaded automatically from `torch.hub` on first run.

---

## Usage

### Webcam (real-time)
```bash
python src/analytics.py --mode stream --input 0
```

### Video file
```bash
python src/analytics.py --mode stream --input samples/store.mp4 --save-video
```

### RTSP IP camera
```bash
python src/analytics.py --mode stream --input rtsp://192.168.1.100:554/stream
```

### Adjust counting line position (default: 50% of frame height)
```bash
python src/analytics.py --mode stream --input samples/store.mp4 --line 0.4
```

### Use a more accurate model
```bash
python src/analytics.py --mode stream --input samples/store.mp4 --model yolov5s
```

### Single image
```bash
python src/analytics.py --mode image --input samples/crowd.jpg
```

---

## Keyboard Controls

| Key | Action |
|-----|--------|
| `q` | Quit and export report |
| `s` | Save snapshot of current frame |

---

## Output Reports

At the end of each session, two files are saved to the output directory:

**JSON — Full session report:**
```json
{
  "session_start": "20260313_140000",
  "total_entries": 42,
  "total_exits": 38,
  "peak_occupancy": 12,
  "events": [
    {
      "timestamp": "2026-03-13T14:00:05",
      "track_id": 3,
      "direction": "entry",
      "position": [640, 360]
    }
  ]
}
```

**CSV — One row per crossing event:**
```
timestamp,track_id,direction,position
2026-03-13T14:00:05,3,entry,"(640, 360)"
2026-03-13T14:00:12,4,exit,"(620, 358)"
```

---

## How the Counting Works

1. A horizontal **counting line** is drawn at the configured height (default: 50%)
2. Each tracked person's center point is checked against the line every frame
3. If the center crosses the line **top → bottom**, it counts as an **entry**
4. If the center crosses the line **bottom → top**, it counts as an **exit**
5. Each track ID is counted **once** — prevents double counting

---

## Tech Stack

| Tool | Purpose |
|------|---------|
| YOLOv5 (torch.hub) | Person detection |
| OpenCV KalmanFilter | Smooth bounding box prediction |
| Custom IoU Tracker | Multi-object ID assignment |
| NumPy | Array operations |

---

## License

MIT License — free to use and modify.
