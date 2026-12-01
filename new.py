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

# ประกาศตัวแปร Path ไว้ด้านนอกเพื่อให้บรรทัดสุดท้ายเรียกใช้ได้เสมอ
stats_file_path = os.path.join(output_base, 'processing_stats.csv')

# ใช้ yolov8s.pt เพื่อความแม่นยำในการ Track
# บังคับใช้ CPU (ปิด GPU) เพื่อหลีกเลี่ยงปัญหา OOM / process ถูก kill
os.environ['CUDA_VISIBLE_DEVICES'] = ''
model = YOLO('yolov8s.pt')

# ค้นหาไฟล์ในโฟลเดอร์ย่อยทั้งหมด (Recursive)
video_files = []
for ext in ('**/*.mp4', '**/*.avi', '**/*.mov', '**/*.MP4', '**/*.MOV'):
    video_files.extend(glob.glob(os.path.join(input_folder, ext), recursive=True))
video_files = sorted(video_files)

# ตรวจสอบว่าพบไฟล์ไหม ถ้าไม่พบให้แจ้งเตือนและหยุดทำงาน
if not video_files:
    print(f"❌ ไม่พบไฟล์วิดีโอในโฟลเดอร์ '{input_folder}' หรือโฟลเดอร์ย่อย")
    exit()
else:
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

    # เก็บข้อมูลการตรวจจับทุกเฟรมแยกตาม Track ID
    # โครงสร้าง: { track_id: { 'abs_start': time, 'abs_end': time, 'best_score': val, 'frame': img, ... } }
    unique_tracks = {}
    count_runners = 0
    real_id_counter = 1
    last_saved_time = -999
    saved_runner_avg_xs = []

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break

        frame_idx = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        timestamp = frame_idx / fps

        # ในบางเคส (codec / corrupt) จะมี warning แบบที่เห็น ถ้าเกิด error ให้ข้าม
        try:
            results = model.track(frame, persist=True, classes=[0], verbose=False, conf=0.3)
        except Exception as e:
            print(f"⚠️ ข้าม frame {frame_idx} (track error): {e}")
            continue

        if results[0].boxes.id is None:
            continue

        boxes = results[0].boxes.xyxy.cpu().numpy()
        ids = results[0].boxes.id.cpu().numpy().astype(int)
        confidences = results[0].boxes.conf.cpu().numpy()

        for box, track_id, conf in zip(boxes, ids, confidences):
            x1, y1, x2, y2 = map(int, box)
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2

            # 1. บันทึกเวลา "ทุกครั้ง" ที่เจอ ID นี้ (เพื่อหาจุดเข้า-ออกเฟรมจริงๆ)
            if track_id not in unique_tracks:
                unique_tracks[track_id] = {
                    'abs_start': timestamp,  # เวลาแรกที่เจอขอบจอ
                    'abs_end': timestamp,    # เวลาสุดท้ายที่เจอขอบจอ
                    'best_score': -1.0,
                    'frame': None,
                    'is_valid_runner': False,  # ตัวแปรเช็คว่าเป็นนักวิ่งตัวจริงที่ผ่าน Filter หรือไม่
                    'sum_x': 0,  # ใช้เก็บผลรวมตำแหน่ง X
                    'count_x': 0,  # ใช้เก็บจำนวนครั้งที่เจอเพื่อหาค่าเฉลี่ย
                    'first_box': (x1, y1, x2, y2),
                    'last_box': (x1, y1, x2, y2),
                    'first_pos': (center_x, center_y),
                    'last_pos': (center_x, center_y),
                }
            track = unique_tracks[track_id]
            track['abs_end'] = timestamp
            track['sum_x'] += center_x
            track['count_x'] += 1
            track['last_box'] = (x1, y1, x2, y2)
            track['last_pos'] = (center_x, center_y)

            # # คะแนนภาพที่ดีที่สุด (เน้นคนใหญ่ ตรงกลาง อยู่เลน)
            # is_in_lane = x1 > (width * 0.05) and x2 < (width * 0.95)
            # is_large = (y2 - y1) > (height * 0.20)
            # is_upright = ((y2 - y1) / max(1, x2 - x1)) > 1.2
            # score = ((y2 - y1) * (x2 - x1) * conf) / (abs(center_x - width/2) + 1)

            # if is_in_lane and is_large and is_upright:
            #     if score > track['best_score']:
            #         track['best_score'] = score
            #         track['frame'] = frame.copy()

            # ล้าง track เก่าที่ไม่น่าสนใจ (ประหยัด RAM)
            if len(unique_tracks) > 700:
                prune_time = timestamp - 4.0
                for tid in list(unique_tracks.keys()):
                    t = unique_tracks[tid]
                    if t['abs_end'] < prune_time and t['best_score'] < 0.05:
                        del unique_tracks[tid]

            # 2. คำนวณคะแนนและเก็บ "Best Frame" เสมอ เพื่อให้สามารถนำภาพที่ชัดที่สุดมาใช้ได้
            #    (ไม่ต้องกรองแบบเข้มจนเกินไป เพราะอาจทำให้คนวิ่งหลุดไป)
            is_in_lane = x1 > (width * 0.05) and x2 < (width * 0.95)
            is_large = (y2 - y1) > (height * 0.20)
            is_upright = ((y2 - y1) / (max(1, x2 - x1))) > 1.2
            score = ((y2 - y1) * (x2 - x1) * conf) / (abs(center_x - width/2) + 1)

            # ให้คะแนนคนวิ่งถ้าผ่านเกณฑ์พื้นฐาน (ขนาด/อัตราส่วน/อยู่กลางจอ)
            # แต่ให้เก็บกรอบภาพที่ชัดที่สุดเสมอ (ไม่ว่าจะเป็นช่วงไหนของเฟรม)
            if is_in_lane and is_large and is_upright:
                track['is_valid_runner'] = True
                if score > track['best_score']:
                    track['best_score'] = score
                    track['frame'] = frame.copy()
    for runner in unique_tracks.values():
        if runner['frame'] is None or runner['best_score'] <= 1e-3:
            continue

        is_new_runner = False
        time_gap = runner['abs_start'] - last_saved_time
        pos_duplicate = False
        for saved_x in saved_runner_avg_xs:
            if abs(runner['avg_x'] - saved_x) < (width * 0.08):
                pos_duplicate = True
                break

        if time_gap > 1.5 and not pos_duplicate:
            is_new_runner = True

        if is_new_runner:
            img_path = os.path.join(video_output_dir, f"ID_{real_id_counter}.jpg")
            cv2.imwrite(img_path, runner['frame'])
            video_data_log.append({
                "id": real_id_counter,
                "start_time": max(0, runner['abs_start'] - 0.8),
                "end_time": runner['abs_end'] + 2.5
            })
            last_saved_time = runner['abs_start']
            saved_runner_avg_xs.append(runner['avg_x'])
            real_id_counter += 1
        else:
            if video_data_log:
                video_data_log[-1]['end_time'] = max(video_data_log[-1]['end_time'], runner['abs_end'] + 2.5)

    pd.DataFrame(video_data_log).to_csv(os.path.join(video_output_dir, f"{video_name}_log.csv"), index=False)
    count_runners = len(video_data_log)
        # real_id_counter = 1
        # video_data_log = []
        # last_saved_time = -999 
        # เพิ่มระบบจำตำแหน่ง X ของ ID ที่ถูกตัดสินว่าเป็น "นักวิ่งคนละคน" ที่วิ่งไล่ตามมา
        # saved_runner_avg_xs = [] 

        # for runner in sorted_candidates:
        #      # Logic แยกคน: ห่างกัน 1.5 วิ (อ้างอิงจากเวลาเริ่มเจอขอบจอ)
        #     if (runner['abs_start'] - last_saved_time) > 1.5:
        #         img_path = os.path.join(video_output_dir, f"ID_{real_id_counter}.jpg")
        #         cv2.imwrite(img_path, runner['frame'])
                
        #         # ใช้เวลา abs_start และ abs_end ที่เจอจริง แล้วบวก Padding ให้พ้นจอ
        #         video_data_log.append({
        #             "id": real_id_counter,
        #             "start_time": max(0, runner['abs_start'] - 0.5), # เผื่อหัวคลิป
        #             "end_time": runner['abs_end'] + 2.0             # เผื่อท้ายคลิปให้เดินพ้นจอ
        #         })
                
        #         last_saved_time = runner['abs_start']
        #         real_id_counter += 1
        #     else:
        #         # ถ้าห่างไม่เกิน 1.5 วิ ให้ยุบรวมและขยายเวลาตอนจบออกไป
        #         if video_data_log:
        #             video_data_log[-1]['end_time'] = max(video_data_log[-1]['end_time'], runner['abs_end'] + 2.0)


        # # บันทึก CSV แยกตามวิดีโอ
        # csv_name = f"{video_name}_log.csv"
        # pd.DataFrame(video_data_log).to_csv(os.path.join(video_output_dir, csv_name), index=False)
        
        # for i, runner in enumerate(final_runners, 1):
        #     img_path = os.path.join(video_output_dir, f"ID_{i}.jpg")
        #     cv2.imwrite(img_path, runner['frame'])
        
        
        # last_saved_x = -999

        # for runner in sorted_candidates:
        #     # เงื่อนไขการตัดสินว่าเป็น "คนใหม่":
        #     is_new_runner = False
            
        #     # 1. มาห่างจากคนก่อนหน้าเกิน 1.5 วินาที (ดึง ID กลับมาได้นานขึ้น)
        #     time_gap = runner['abs_start'] - last_saved_time
        #     if time_gap > 1.5:
        #         is_new_runner = True
            
        #     # 2. หรือ ถ้ามาเวลาใกล้กันมาก แต่ตำแหน่งเลน (X) ไม่เคยซ้ำกับ ID ก่อนหน้านี้เลย
        #     # (เพื่อแยกตากล้องซ้าย-ขวาออกจากกัน)
        #     pos_duplicate = False
        #     for saved_x in saved_runner_avg_xs:
        #         if abs(runner['avg_x'] - saved_x) < (width * 0.08): # ห่างกันไม่เกิน 8% ของจอถือเป็นเลนเดียวกัน
        #             pos_duplicate = True
        #             break
            
        #     # ถ้าเป็นคนใหม่จริงๆ
        #     if is_new_runner and not pos_duplicate:
        #         img_path = os.path.join(video_output_dir, f"ID_{real_id_counter}.jpg")
        #         cv2.imwrite(img_path, runner['frame'])
        #         video_data_log.append({
        #             "id": real_id_counter,
        #             "start_time": max(0, runner['abs_start'] - 0.5), # เผื่อหัวคลิป
        #             "end_time": runner['abs_end'] + 2.0             # เผื่อท้ายคลิปยาวขึ้น
        #         })
                
        #         last_saved_time = runner['abs_start']
        #         saved_runner_avg_xs.append(runner['avg_x'])
        #         real_id_counter += 1
        #     else:
        #         # ถ้าห่างไม่เกิน 1.5 วิ และตำแหน่งเดิม ให้ถือว่าเป็นคนเดิม ขยายแค่เวลาจบ
        #         if video_data_log:
        #             video_data_log[-1]['end_time'] = max(video_data_log[-1]['end_time'], runner['abs_end'] + 2.0)

        # # ลบ IDs เก่าๆ ทิ้งเพื่อประหยัด RAM
        # saved_runner_avg_xs = []
        
        
        # for i, runner in enumerate(final_runners, 1):
        #     img_path = os.path.join(video_output_dir, f"runner_{i:02d}.jpg")
        #     cv2.imwrite(img_path, runner['frame'])
        #     video_data_log.append({
        #         "id": i,
        #         "start_time": max(0.0, runner['abs_start'] - 0.8),
        #         "end_time": runner['abs_end'] + 2.5,
        #     })

        # # pd.DataFrame(video_data_log).to_csv(os.path.join(video_output_dir, f"{video_name}_log.csv"), index=False)
        # count_runners = len(video_data_log)
        # pd.DataFrame(video_data_log).to_csv(
        #     os.path.join(video_output_dir, f"{video_name}_log.csv"),
        #     index=False
        # )

    cap.release()
    gc.collect()
    
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass

    # --- จบจับเวลา และเก็บสถิติ ---
    end_wall_time = time.time()
    processing_duration = end_wall_time - start_wall_time
    
    stat_entry = {
        "video_name": video_name,
        "total_frames": total_frames,
        "runners_found": count_runners,
        "processing_time_sec": round(processing_duration, 2),
        "fps_processing": round(total_frames / processing_duration, 2),
        "run_date": time.strftime("%Y-%m-%d %H:%M:%S") # เพิ่มวันที่รันเพื่อความชัดเจน
    }
    # 1. บันทึกสถิติรายวิดีโอ (stats.csv) ไว้ในโฟลเดอร์ของมันเอง (เหมือนเดิม)
    pd.DataFrame([stat_entry]).to_csv(os.path.join(video_output_dir, "stats.csv"), index=False)
    
    # # 2. จัดการกับไฟล์รวม (processing_stats.csv) แบบไม่ให้ข้อมูลเก่าหาย
    # stats_file_path = os.path.join(output_base, 'processing_stats.csv')
    
    if os.path.exists(stats_file_path):
        # ถ้ามีไฟล์เดิมอยู่แล้ว ให้โหลดมา
        existing_df = pd.read_csv(stats_file_path)
        # ลบข้อมูลเก่าที่มีชื่อวิดีโอซ้ำกันออกก่อน (เผื่อเรารันวิดีโอเดิมซ้ำ สถิติจะได้เป็นตัวล่าสุด)
        existing_df = existing_df[existing_df['video_name'] != video_name]
        # รวมข้อมูลใหม่เข้าไป
        updated_df = pd.concat([existing_df, pd.DataFrame([stat_entry])], ignore_index=True)
    else:
        # ถ้ายังไม่มีไฟล์ ให้สร้างใหม่จากข้อมูลแรก
        updated_df = pd.DataFrame([stat_entry])
    
    # บันทึกทับไฟล์รวมด้วยข้อมูลที่รวมแล้ว
    updated_df.to_csv(stats_file_path, index=False)
    
    print(f"✅ บันทึก {video_name} เรียบร้อย (เจอ {count_runners} คน)")

# ลบส่วนสุดท้ายที่เคยสั่ง df_stats.to_csv นอก Loop ออก เพราะเราบันทึกทีละตัวใน Loop แล้ว
print(f"\nวิเคราะห์เสร็จสิ้น! ดูผลรวมที่ {stats_file_path}")