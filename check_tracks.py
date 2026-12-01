import cv2
import glob
from ultralytics import YOLO

model = YOLO('yolov9e.pt')

TARGET = ['video_20260201_070904', 'video_20260201_071258']

for vname in TARGET:
    vfile = None
    for ext in ('input/**/*.mp4', 'input/**/*.MOV', 'input/**/*.mov',
                'input/**/*.MP4', 'input/**/*.avi'):
        files = glob.glob(ext, recursive=True)
        vfile = next((f for f in files if vname in f), None)
        if vfile:
            break

    if not vfile:
        print(f'ไม่พบไฟล์: {vname}')
        continue

    cap = cv2.VideoCapture(vfile)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w   = int(cap.get(3))
    h   = int(cap.get(4))

    trks = {}
    fi   = 0

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        fi  += 1
        ts   = fi / fps

        res = model.track(frame, persist=True, classes=[0],
                          verbose=False, conf=0.3)
        if res[0].boxes.id is None:
            continue

        for box, tid, conf in zip(res[0].boxes.xyxy.cpu().numpy(),
                                  res[0].boxes.id.cpu().numpy().astype(int),
                                  res[0].boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = map(int, box)
            bw = x2 - x1
            bh = y2 - y1
            if bw <= 0 or bh <= 0:
                continue

            if tid not in trks:
                trks[tid] = {'s': ts, 'e': ts, 'vf': 0, 'v': False}

            trks[tid]['e'] = ts

            if (x1 > w * 0.2 and x2 < w * 0.8
                    and bh > h * 0.35
                    and (bh / bw) > 1.6):
                trks[tid]['vf'] += 1
                trks[tid]['v']   = True

    cap.release()

    valid = [(tid, t) for tid, t in trks.items()
             if t['v'] and t['vf'] >= 10]
    valid.sort(key=lambda x: x[1]['s'])

    print(f'\n=== {vname} ===')
    print(f"{'TID':>5} {'start':>7} {'end':>7} {'dur':>7} {'vframes':>8}")
    print('-' * 40)
    for tid, t in valid:
        dur = t['e'] - t['s']
        print(f"{tid:>5} {t['s']:>7.1f} {t['e']:>7.1f} {dur:>7.1f}s {t['vf']:>8}")

    print('\n[Gap ระหว่าง tracks]')
    for i in range(1, len(valid)):
        prev_tid, prev = valid[i - 1]
        curr_tid, curr = valid[i]
        gap = curr['s'] - prev['e']
        note = 'OVERLAP' if gap < 0 else ('← merge?' if gap <= 4 else '← คนใหม่')
        print(f"  {prev_tid}→{curr_tid}  gap={gap:>6.2f}s  {note}")