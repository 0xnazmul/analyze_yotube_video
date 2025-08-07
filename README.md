# YouTube Shot Pose Analysis with YOLOv8

[![Python](https://img.shields.io/badge/python-3.8%2B-blue)](https://www.python.org/)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

This Python script downloads a YouTube Shorts (or regular) video, extracts frames, performs pose estimation using the YOLOv8 Pose model, analyzes key pose angles, scores the performance, and generates annotated images plus a JSON report.

---

## Features

- Robust video download using [yt-dlp](https://github.com/yt-dlp/yt-dlp) (supports Shorts URLs)
- Frame extraction at configurable intervals
- Pose detection with [YOLOv8 Pose](https://github.com/ultralytics/ultralytics)
- Angle calculations and heuristic scoring for cricket shot analysis
- Annotated frames saved with keypoints overlay
- JSON report summarizing feedback, scores, and comments

---

## Installation

Clone the repo:

```bash
git clone https://github.com/0xnazmul/analyze_youtube_video.git
cd analyze_youtube_video
```

(Optional) Create and activate a virtual environment:

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# macOS/Linux
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Usage

Edit `analyze_youtube_shot.py` to change the YouTube URL if needed:

```python
url = "https://youtube.com/shorts/vSX3IRxGnNY"
```

Run the script:

```bash
python analyze_youtube_shot.py
```

---

## Output

Results will be saved to the `output` folder:

- Annotated frames with keypoints (JPEG images)
- `analysis_report.json` with detailed feedback and scoring

---

## Requirements

- Python 3.8+
- Internet connection for downloading videos and YOLOv8 model weights
- Optional: GPU for faster inference (CPU works but slower)

---

## Credits

Developed by [@0xnazmul](https://github.com/0xnazmul)

---

## Disclaimer

This script is for educational/demo purposes only. The scoring heuristics are approximate and may require further tuning for production use.

---

## Contributing

Feel free to open issues or contribute via pull requests!
