import cv2
import pandas as pd
import os
import glob
import numpy as np
import gc
import time
from ultralytics import YOLO

INPUT_FOLDER = 'input'
OUTPUT_BASE  = 'runner_output'
YOLO_MODEL   = 'yolov9e.pt'
CONF_THRESH  = 0.30

IN_LANE_LEFT  = 0.20
IN_LANE_RIGHT = 0.80
MIN_HEIGHT    = 0.35
MIN_RATIO     = 1.6

MIN_VALID_FRAMES  = 10
MIN_TRACK_DUR     = 0.5
TIME_MERGE_GAP    = 4.0
OVERLAP_TOLERANCE = -1.0

CLIP_PAD_END = 2.0

os.makedirs(OUTPUT_BASE, exist_ok=True)
stats_file_path = os.path.join(OUTPUT_BASE, 'processing_stats.csv')
model = YOLO(YOLO_MODEL)

video_files = []
for ext in ('**/*.mp4', '**/*.avi', '**/*.mov', '**/*.MP4', '**/*.MOV'):
    video_files.extend(glob.glob(os.path.join(INPUT_FOLDER, ext), recursive=True))
video_files = sorted(video_files)

if not video_files:
    print(f"❌ ไม่พบไฟล์วิดีโอในโฟลเดอร์ '{INPUT_FOLDER}'")
    exit()

print(f"✅ พบวิดีโอทั้งหมด {len(video_files)} ไฟล์")


def merge_tracks(valid_tracks, time_merge_gap, overlap_tolerance):
    if not valid_tracks:
        return []

    tracks = sorted(valid_tracks, key=lambda x: x['abs_start'])
    lanes  = []

    for tr in tracks:
        best_lane    = -1
        best_abs_gap = float('inf')

        for i, lane in enumerate(lanes):
            last = lane[-1]
            gap  = tr['abs_start'] - last['abs_end']

            if gap > 0:
                if gap <= time_merge_gap and gap < best_abs_gap:
                    best_abs_gap = gap
                    best_lane    = i
            else:
                if overlap_tolerance >= 0:
                    overlap_dur = abs(gap)
                    if overlap_dur <= overlap_tolerance and overlap_dur < best_abs_gap:
                        best_abs_gap = overlap_dur
                        best_lane    = i

        if best_lane >= 0:
            lanes[best_lane].append(tr)
        else:
            lanes.append([tr])

    runners = []
    for lane in lanes:
        start_time = min(t['first_seen'] for t in lane)
        end_time   = max(t['last_seen']  for t in lane)

        # เลือกรูปจากเฟรมที่มีคนมากที่สุดในกลุ่ม
        # ถ้ากลุ่มมีหลาย tracks = วิ่งมาพร้อมกัน → เลือกเฟรมที่มีคนมากที่สุด
        best_frame     = None
        best_box_count = -1
        best_score     = -1.0

        for t in lane:
            for ts, frame_data in t['frame_data'].items():
                box_count = frame_data['box_count']
                score     = frame_data['score']
                # เลือกเฟรมที่มี box มากที่สุด
                # ถ้า box เท่ากัน เลือก score สูงสุด
                if (box_count > best_box_count or
                        (box_count == best_box_count and score > best_score)):
                    best_box_count = box_count
                    best_score     = score
                    best_frame     = frame_data['frame']

        runners.append({
            'start_time': max(0.0, start_time),
            'end_time'  : end_time + CLIP_PAD_END,
            'abs_end'   : max(t['abs_end'] for t in lane),
            'frame'     : best_frame,
            'best_score': best_score,
            'n_tracks'  : len(lane),
            'max_people': best_box_count,
        })

    runners.sort(key=lambda x: x['start_time'])
    return runners


for video_path in video_files:
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    print(f"\n{'='*52}")
    print(f"กำลังประมวลผล: {video_name}")
    start_wall = time.time()

    video_out_dir = os.path.join(OUTPUT_BASE, video_name)
    os.makedirs(video_out_dir, exist_ok=True)

    cap          = cv2.VideoCapture(video_path)
    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width        = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height       = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    unique_tracks = {}
    # เก็บข้อมูลทุกเฟรม: กี่ box ต่อเฟรม
    frame_box_counts = {}   # {timestamp: จำนวน valid box ในเฟรมนั้น}
    frame_cache      = {}   # {timestamp: frame image}

    frame_idx = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        timestamp = frame_idx / fps

        results = model.track(frame, persist=True, classes=[0],
                              verbose=False, conf=CONF_THRESH)

        if results[0].boxes.id is None:
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids   = results[0].boxes.id.cpu().numpy().astype(int)
        confs = results[0].boxes.conf.cpu().numpy()

        # นับจำนวน valid box ในเฟรมนี้
        valid_count = 0
        for box in boxes:
            x1, y1, x2, y2 = map(int, box)
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0 or bh <= 0:
                continue
            in_lane  = x1 > width  * IN_LANE_LEFT and x2 < width  * IN_LANE_RIGHT
            is_large = bh > height * MIN_HEIGHT
            upright  = (bh / bw) > MIN_RATIO if bw > 0 else False
            if in_lane and is_large and upright:
                valid_count += 1

        if valid_count > 0:
            frame_box_counts[timestamp] = valid_count
            frame_cache[timestamp]      = frame.copy()

        for box, tid, conf in zip(boxes, ids, confs):
            x1, y1, x2, y2 = map(int, box)
            bw = x2 - x1
            bh = y2 - y1
            cx = (x1 + x2) / 2.0

            if bw <= 0 or bh <= 0:
                continue

            if tid not in unique_tracks:
                unique_tracks[tid] = {
                    'first_seen'  : timestamp,
                    'last_seen'   : timestamp,
                    'abs_start'   : None,
                    'abs_end'     : None,
                    'best_score'  : -1.0,
                    'frame'       : None,
                    'is_valid'    : False,
                    'valid_frames': 0,
                    'frame_data'  : {},  # {timestamp: {score, box_count, frame}}
                }

            tr = unique_tracks[tid]
            tr['last_seen'] = timestamp

            in_lane  = x1 > width  * IN_LANE_LEFT and x2 < width  * IN_LANE_RIGHT
            is_large = bh > height * MIN_HEIGHT
            upright  = (bh / bw) > MIN_RATIO if bw > 0 else False

            if in_lane and is_large and upright:
                tr['valid_frames'] += 1
                tr['is_valid']      = True
                if tr['abs_start'] is None:
                    tr['abs_start'] = timestamp
                tr['abs_end'] = timestamp

                score = (bh * bw * conf) / (abs(cx - width / 2) + 1)
                if score > tr['best_score']:
                    tr['best_score'] = score
                    tr['frame']      = frame.copy()

                # เก็บ frame_data สำหรับเฟรมนี้
                box_count = frame_box_counts.get(timestamp, 1)
                if (timestamp not in tr['frame_data'] or
                        score > tr['frame_data'][timestamp]['score']):
                    tr['frame_data'][timestamp] = {
                        'score'    : score,
                        'box_count': box_count,
                        'frame'    : frame_cache.get(timestamp, frame.copy()),
                    }

    cap.release()

    # ล้าง cache เพื่อประหยัด RAM
    frame_cache.clear()
    frame_box_counts.clear()

    valid_tracks = [
        v for v in unique_tracks.values()
        if v['is_valid']
        and v['frame'] is not None
        and v['abs_start'] is not None
        and v['abs_end'] is not None
        and (v['abs_end'] - v['abs_start']) >= MIN_TRACK_DUR
        and v['valid_frames'] >= MIN_VALID_FRAMES
    ]

    print(f"  valid tracks: {len(valid_tracks)}")

    runners = merge_tracks(valid_tracks, TIME_MERGE_GAP, OVERLAP_TOLERANCE)

    print(f"  runners: {len(runners)}")
    for i, r in enumerate(runners, 1):
        print(f"    ID {i}: {r['start_time']:.1f}s → {r['end_time']:.1f}s  "
              f"({r['n_tracks']} tracks, {r['max_people']} คนในรูป)")

    video_data_log = []
    for idx, r in enumerate(runners, start=1):
        if r['frame'] is not None:
            cv2.imwrite(os.path.join(video_out_dir, f"ID_{idx}.jpg"), r['frame'])
        video_data_log.append({
            'id'        : idx,
            'start_time': round(r['start_time'], 3),
            'end_time'  : round(r['end_time'],   3),
        })

    pd.DataFrame(video_data_log).to_csv(
        os.path.join(video_out_dir, f"{video_name}_log.csv"), index=False
    )
    count_runners = len(video_data_log)

    gc.collect()

    processing_duration = time.time() - start_wall
    stat_entry = {
        'video_name'         : video_name,
        'total_frames'       : total_frames,
        'runners_found'      : count_runners,
        'processing_time_sec': round(processing_duration, 2),
        'fps_processing'     : round(total_frames / processing_duration, 2),
        'run_date'           : time.strftime('%Y-%m-%d %H:%M:%S'),
    }
    pd.DataFrame([stat_entry]).to_csv(
        os.path.join(video_out_dir, 'stats.csv'), index=False
    )

    if os.path.exists(stats_file_path):
        existing_df = pd.read_csv(stats_file_path)
        existing_df = existing_df[existing_df['video_name'] != video_name]
        updated_df  = pd.concat([existing_df, pd.DataFrame([stat_entry])],
                                ignore_index=True)
    else:
        updated_df = pd.DataFrame([stat_entry])
    updated_df.to_csv(stats_file_path, index=False)

    print(f"✅ พบนักวิ่ง {count_runners} คน  ใช้เวลา {round(processing_duration, 2)} วิ")

print(f"\n🎉 วิเคราะห์เสร็จสิ้น! สถิติรวมอยู่ที่ {stats_file_path}")