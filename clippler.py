import cv2
import pandas as pd
import os
import glob
import time

def run_final_clipper():
    input_dir = 'input'
    data_dir = 'runner_output' 

    if not os.path.exists(data_dir):
        print(f"❌ ไม่พบโฟลเดอร์ {data_dir}")
        return

    # ค้นหาไฟล์วิดีโอทั้งหมดใน input รวมถึงโฟลเดอร์ย่อย (เหมือน data.py)
    video_src_list = []
    for ext in ('**/*.mp4', '**/*.avi', '**/*.mov', '**/*.MP4', '**/*.MOV'):
        video_src_list.extend(glob.glob(os.path.join(input_dir, ext), recursive=True))

    video_folders = [f for f in os.listdir(data_dir) if os.path.isdir(os.path.join(data_dir, f))]

    for v_name in video_folders:
        video_folder_path = os.path.join(data_dir, v_name)
        csv_file = os.path.join(video_folder_path, f"{v_name}_log.csv")
        
        # ค้นหาไฟล์วิดีโอต้นฉบับที่ชื่อตรงกับโฟลเดอร์
        video_src = next((f for f in video_src_list if os.path.basename(f).split('.')[0] == v_name), None)
        
        if video_src is None or not os.path.exists(csv_file):
            continue
        
        print(f"\n🎬 กำลังเริ่มตัดคลิป: {v_name}")
        
        # --- เริ่มจับเวลาการตัดคลิป ---
        start_clip_time = time.time()
        
        df = pd.read_csv(csv_file)
        cap = cv2.VideoCapture(video_src)
        
        fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        size = (int(cap.get(3)), int(cap.get(4)))
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        clip_output_dir = os.path.join(video_folder_path, "clips")
        os.makedirs(clip_output_dir, exist_ok=True)

        clip_count = 0
        for _, row in df.iterrows():
            runner_id = int(row['id'])
            start_f = max(0, int(row['start_time'] * fps))
            end_f = min(total_frames - 1, int(row['end_time'] * fps))
            
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
            out_path = os.path.join(clip_output_dir, f"ID_{runner_id}.mp4")
            out = cv2.VideoWriter(out_path, fourcc, fps, size)

            for curr_f in range(start_f, end_f + 1):
                ret, frame = cap.read()
                if not ret: break
                out.write(frame)
            
            out.release()
            clip_count += 1
            # print(f"  > ตัดคลิป ID_{runner_id} สำเร็จ")

        cap.release()
        
        # --- จบการจับเวลาและบันทึกสถิติ ---
        end_clip_time = time.time()
        duration = round(end_clip_time - start_clip_time, 2)
        
        clipper_stat = {
            "video_name": v_name,
            "clips_generated": clip_count,
            "clipping_duration_sec": duration,
            "clipping_date": time.strftime("%Y-%m-%d %H:%M:%S")
        }
        
        # บันทึกเป็น clipper_stats.csv ในโฟลเดอร์วิดีโอนั้นๆ
        pd.DataFrame([clipper_stat]).to_csv(os.path.join(video_folder_path, "clipper_stats.csv"), index=False)
        print(f"✅ ตัดเสร็จ {clip_count} คลิป ใช้เวลา: {duration} วินาที (สถิติถูกบันทึกใน clipper_stats.csv)")

    print("\n--- 🏁 ระบบตัดคลิปและบันทึกสถิติเสร็จสิ้นทุกไฟล์ ---")

if __name__ == "__main__":
    run_final_clipper()