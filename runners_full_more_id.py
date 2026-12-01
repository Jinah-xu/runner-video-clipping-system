import cv2
import pandas as pd
import os
import glob
import numpy as np
from ultralytics import YOLO
import gc
import time  # เพิ่มไลบรารีจัดการเวลา

input_folder = 'input'
output_base = 'runner_output'
os.makedirs(output_base, exist_ok=True)

# ใช้ yolov8s.pt เพื่อความแม่นยำในการ Track
model = YOLO('yolov8s.pt') 

video_files = []
for ext in ('**/*.mp4', '**/*.avi', '**/*.mov', '**/*.MP4', '**/*.MOV'):
    video_files.extend(glob.glob(os.path.join(input_folder, ext), recursive=True))
video_files = sorted(video_files)

# เพิ่มตัวช่วยเช็คว่าเจอไฟล์ไหม ระบบจะได้แจ้งเตือนถ้าวิดีโอหาย
if not video_files:
    print(f"❌ ไม่พบไฟล์วิดีโอในโฟลเดอร์ '{input_folder}'")
    exit()

print(f"✅ พบวิดีโอทั้งหมด {len(video_files)} ไฟล์")

# รายการสำหรับเก็บสถิติรวมของทุกวิดีโอ
overall_stats = []

for video_path in video_files:
    video_name = os.path.basename(video_path).split('.')[0]
    print(f"กำลังประมวลผลวิดีโอ: {video_name}")
    
    # --- เริ่มจับเวลา ---
    start_wall_time = time.time()
    
    video_output_dir = os.path.join(output_base, video_name)
    os.makedirs(video_output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # เก็บข้อมูลทุกจังหวะที่เจอแยกตาม Track ID
    track_data = {} 

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        timestamp = frame_idx / fps

        results = model.track(frame, persist=True, classes=[0], verbose=False)
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for box, track_id, conf in zip(boxes, ids, confidences):
                x1, y1, x2, y2 = map(int, box)
                box_w, box_h = x2 - x1, y2 - y1
                center_x = (x1 + x2) / 2
                
                # --- Filter จากโค้ดที่ดีที่สุดของคุณ ---
                is_in_lane = x1 > (width * 0.2) and x2 < (width * 0.8)
                is_large = box_h > (height * 0.35)
                is_upright = (box_h / box_w) > 1.6

                if is_in_lane and is_large and is_upright:
                    score = (box_h * box_w * conf) / (abs(center_x - width/2) + 1)
                    
                    if track_id not in track_data:
                        track_data[track_id] = {
                            'start': timestamp,
                            'end': timestamp,
                            'score': score,
                            'frame': frame.copy()
                        }
                    else:
                        # อัปเดตเวลาสุดท้ายที่เจอ
                        track_data[track_id]['end'] = timestamp
                        # อัปเดตรูปถ้าจังหวะนี้ชัดกว่า (Best Shot)
                        if score > track_data[track_id]['score']:
                            track_data[track_id]['score'] = score
                            track_data[track_id]['frame'] = frame.copy()

    # --- ขั้นตอนการเลือกและเรียงลำดับ (Merging Duplicate Tracks) ---
    if track_data:
        # เรียงตามเวลาที่เจอครั้งแรก
        sorted_tracks = sorted(track_data.values(), key=lambda x: x['start'])
        
        # final_runners = []
        last_saved_end_time = -999
        
        real_id_counter = 1
        video_data_log = []

        for runner in sorted_tracks:
            # เช็คว่าคนนี้ห่างจาก "เวลาที่คนก่อนหน้าหายไป" มากกว่า 1.5 วินาทีหรือไม่
            # (Logic นี้เป็นหัวใจที่ทำให้โค้ดของคุณไม่ซ้ำ)
            if (runner['start'] - last_saved_end_time) > 1.5:
                img_path = os.path.join(video_output_dir, f"ID_{real_id_counter}.jpg")
                cv2.imwrite(img_path, runner['frame'])
                
                video_data_log.append({
                    "id": real_id_counter,
                    "start_time": runner['start'],
                    "end_time": runner['end']
                })
                
                last_saved_end_time = runner['end']
                real_id_counter += 1
            else:
                # ถ้าห่างไม่เกิน 1.5 วิ ให้ถือว่าเป็นคนเดิม และอัปเดตเวลาจบ (end_time)
                if video_data_log:
                    video_data_log[-1]['end_time'] = max(video_data_log[-1]['end_time'], runner['end'])
                    last_saved_end_time = video_data_log[-1]['end_time']

        # บันทึก CSV แยกตามวิดีโอ
        csv_name = f"{video_name}_log.csv"
        pd.DataFrame(video_data_log).to_csv(os.path.join(video_output_dir, csv_name), index=False)
        # print(f"บันทึกรูปและ CSV ของ {video_name} เรียบร้อย (พบทั้งหมด {len(video_data_log)} คน)")
        count_runners = len(video_data_log)

    cap.release()
    gc.collect()
    
    # --- จบจับเวลา และเก็บสถิติ ---
    end_wall_time = time.time()
    processing_duration = end_wall_time - start_wall_time
    
    # เก็บข้อมูลลงรายการสรุป
    stat_entry = {
        "video_name": video_name,
        "total_frames": total_frames,
        "runners_found": count_runners,
        "processing_time_sec": round(processing_duration, 2),
        # "processing_time_min": round(processing_duration / 60, 2),
        "fps_processing": round(total_frames / processing_duration, 2)
    }
    overall_stats.append(stat_entry)
    
    # บันทึกสถิติแยกรายวิดีโอ (stats.csv) ไว้ในโฟลเดอร์ของมันเอง
    pd.DataFrame([stat_entry]).to_csv(os.path.join(video_output_dir, "stats.csv"), index=False)
    
    print(f"บันทึกรูปและ CSV เรียบร้อย (ใช้เวลา: {round(processing_duration, 2)} วินาที)")

# --- บันทึกสถิติรวมทุกวิดีโอเป็นไฟล์เดียว ---
df_stats = pd.DataFrame(overall_stats)
df_stats.to_csv(os.path.join(output_base, 'processing_stats.csv'), index=False)

print("\nสรุปผลเสร็จสิ้น! ตรวจสอบไฟล์ processing_stats.csv ในโฟลเดอร์ " + output_base)