# Automated Runner Video Clipping System

Detects and tracks runners in race footage (YOLOv8/YOLOv9 + OSNet Re-ID) and automatically cuts a personal video clip for each runner.

> Note: Model weights (*.pt), input videos and output clips are not included because of size.

---

⚙️ Installation
เตรียม Environment:

Bash
conda create -n intern-ai python=3.10
conda activate intern-ai
ติดตั้ง Library:

Bash
pip install -r requirements.txt

Bash
pip install boxmot ultralytics opencv-python pandas torch
pip install ultralytics