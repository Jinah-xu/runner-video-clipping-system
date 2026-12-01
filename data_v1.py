import cv2
import pandas as pd
import os
import glob
import numpy as np
from ultralytics import YOLO
import gc
import time

input_folder = 'input'
output_base = 'runner_output'
os.makedirs(output_base, exist_ok=True)

# ประกาศตัวแปร Path 
stats_file_path = os.path.join(output_base, 'processing_stats.csv')

model = YOLO('yolov8s.pt') 

# Recursive
video_files = []
for ext in ('**/*.mp4', '**/*.avi', '**/*.mov', '**/*.MP4', '**/*.MOV'):
    video_files.extend(glob.glob(os.path.join(input_folder, ext), recursive=True))
video_files = sorted(video_files)

if not video_files:
    print(f"❌ ไม่พบไฟล์วิดีโอในโฟลเดอร์ '{input_folder}' หรือโฟลเดอร์ย่อย")
    print(f"กรุณาตรวจสอบว่าวางไฟล์วิดีโอไว้ถูกที่หรือไม่")
    exit()
else:
    print(f"✅ พบวิดีโอทั้งหมด {len(video_files)} ไฟล์")

overall_stats = []

for video_path in video_files:
    video_name = os.path.basename(video_path).split('.')[0]
    print(f"กำลังประมวลผลวิดีโอ: {video_name}")
    
    start_wall_time = time.time()
    
    video_output_dir = os.path.join(output_base, video_name)
    os.makedirs(video_output_dir, exist_ok=True)
    
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    unique_tracks = {} 


    while cap.isOpened():
        ret, frame = cap.read()
        if not ret: break
        
        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        timestamp = frame_idx / fps

        results = model.track(frame, persist=True, classes=[0], verbose=False, conf=0.3) # ลด conf เล็กน้อยเพื่อให้จับขอบจอได้ไวขึ้น
        
        if results[0].boxes.id is not None:
            boxes = results[0].boxes.xyxy.cpu().numpy()
            ids = results[0].boxes.id.cpu().numpy().astype(int)
            confidences = results[0].boxes.conf.cpu().numpy()
            
            for box, track_id, conf in zip(boxes, ids, confidences):
                x1, y1, x2, y2 = map(int, box)
                box_w, box_h = x2 - x1, y2 - y1
                center_x = (x1 + x2) / 2
                
                if track_id not in unique_tracks:
                    unique_tracks[track_id] = {
                        'abs_start': timestamp, 
                        'abs_end': timestamp,  
                        'best_score': -1.0,
                        'frame': None,
                        'is_valid_runner': False 
                    }
                
                unique_tracks[track_id]['abs_end'] = timestamp

                is_in_lane = x1 > (width * 0.2) and x2 < (width * 0.8)
                is_large = box_h > (height * 0.35)
                is_upright = (box_h / box_w) > 1.6

                if is_in_lane and is_large and is_upright:
                    unique_tracks[track_id]['is_valid_runner'] = True 
                    score = (box_h * box_w * conf) / (abs(center_x - width/2) + 1)
                    if score > unique_tracks[track_id]['best_score']:
                        unique_tracks[track_id]['best_score'] = score
                        unique_tracks[track_id]['frame'] = frame.copy()

    count_runners = 0
    # ขั้นตอน Merging
    if unique_tracks:
        valid_candidates = [v for v in unique_tracks.values() if v['is_valid_runner'] and v['frame'] is not None]
        
        sorted_candidates = sorted(valid_candidates, key=lambda x: x['abs_start'])
        
        real_id_counter = 1
        video_data_log = []
        last_saved_time = -999 

        for runner in sorted_candidates:
            if (runner['abs_start'] - last_saved_time) > 1.5:
                img_path = os.path.join(video_output_dir, f"ID_{real_id_counter}.jpg")
                cv2.imwrite(img_path, runner['frame'])
                
                video_data_log.append({
                    "id": real_id_counter,
                    "start_time": max(0, runner['abs_start'] - 0.5), 
                    "end_time": runner['abs_end'] + 2.0           
                })
                
                last_saved_time = runner['abs_start']
                real_id_counter += 1
            else:
                if video_data_log:
                    video_data_log[-1]['end_time'] = max(video_data_log[-1]['end_time'], runner['abs_end'] + 2.0)


        # บันทึก CSV แยกตามวิดีโอ
        csv_name = f"{video_name}_log.csv"
        pd.DataFrame(video_data_log).to_csv(os.path.join(video_output_dir, csv_name), index=False)
        count_runners = len(video_data_log)

    cap.release()
    gc.collect()
    
    # จบจับเวลา และเก็บสถิติ
    end_wall_time = time.time()
    processing_duration = end_wall_time - start_wall_time
    
    stat_entry = {
        "video_name": video_name,
        "total_frames": total_frames,
        "runners_found": count_runners,
        "processing_time_sec": round(processing_duration, 2),
        "fps_processing": round(total_frames / processing_duration, 2),
        "run_date": time.strftime("%Y-%m-%d %H:%M:%S") 
    }

    pd.DataFrame([stat_entry]).to_csv(os.path.join(video_output_dir, "stats.csv"), index=False)
    
    if os.path.exists(stats_file_path):
        existing_df = pd.read_csv(stats_file_path)
        existing_df = existing_df[existing_df['video_name'] != video_name]
        updated_df = pd.concat([existing_df, pd.DataFrame([stat_entry])], ignore_index=True)
    else:
        updated_df = pd.DataFrame([stat_entry])
    
    updated_df.to_csv(stats_file_path, index=False)
    
    print(f"บันทึกรูปและ CSV เรียบร้อย (พบทั้งหมด {count_runners} คน ใช้เวลา {round(processing_duration, 2)} วินาที)")

print(f"\nวิเคราะห์เสร็จสิ้น! ข้อมูลถูกบันทึก/อัปเดตลงใน {stats_file_path}")