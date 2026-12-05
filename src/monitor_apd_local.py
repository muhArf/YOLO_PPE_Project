import cv2
import numpy as np
import threading
import time
import os
from dotenv import load_dotenv
load_dotenv()
from ultralytics import YOLO

# ==========================================
# KONFIGURASI
# ==========================================
MODEL_PATH = "models/Deteksi_APD.onnx"
model = YOLO(MODEL_PATH, task="detect")

# Nama kelas dari model (hasil diagnosa)
# ID 0 → Helmet | ID 1 → Mask | ID 2 → Person | ID 3 → Vest
PERSON_CLASS_ID = 2
APD_CLASS_NAMES = {
    0: "Helm",
    1: "Masker",
    3: "Rompi",
}
MANDATORY_NAMES = list(APD_CLASS_NAMES.values()) # ["Helm", "Masker", "Rompi"]

CONF_THRESHOLD    = 0.35   # Diperbarui sesuai pengaturan Anda
OVERLAP_THRESHOLD = 0.10   # Toleransi overlap APD ↔ Person
EXPAND_RATIO      = 0.30   # Perluas bounding box Person ke atas (untuk helm)
SMOOTH_ALPHA      = 0.35   # EMA smoothing: makin kecil makin halus

# ==========================================
# KONFIGURASI RTSP IP CAMERA
# ==========================================
RTSP_IP         = os.getenv("RTSP_IP", "")
RTSP_PORT       = os.getenv("RTSP_PORT", "554")
RTSP_USERNAME   = os.getenv("RTSP_USERNAME", "")
RTSP_PASSWORD   = os.getenv("RTSP_PASSWORD", "")
RTSP_CHANNEL    = os.getenv("RTSP_CHANNEL", "1")
RTSP_STREAM     = os.getenv("RTSP_STREAM", "0")
RTSP_URL = f"rtsp://{RTSP_USERNAME}:{RTSP_PASSWORD}@{RTSP_IP}:{RTSP_PORT}/user={RTSP_USERNAME}_password={RTSP_PASSWORD}_channel={RTSP_CHANNEL}_stream={RTSP_STREAM}.sdp?real_stream"

# ==========================================
# KAMERA
# ==========================================
os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = "rtsp_transport;tcp"
cap = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)

cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
cap.set(cv2.CAP_PROP_BUFFERSIZE,   1)

if not cap.isOpened():
    exit(1)

# ==========================================
# SHARED STATE
# ==========================================
latest_frame   = None
latest_results = None
lock           = threading.Lock()
running        = True
smooth_boxes   = {}   # { track_id → np.array([x1,y1,x2,y2]) }

# ==========================================
# UTILITAS
# ==========================================

def ema_smooth(tid, new_box):
    """Exponential Moving Average untuk stabilkan bounding box."""
    nb = np.array(new_box, dtype=float)
    if tid not in smooth_boxes:
        smooth_boxes[tid] = nb
    else:
        smooth_boxes[tid] = SMOOTH_ALPHA * nb + (1 - SMOOTH_ALPHA) * smooth_boxes[tid]
    return smooth_boxes[tid].astype(int)


def expand_box(box, frame_h, frame_w, ratio=EXPAND_RATIO):
    """
    Perluas bounding box ke atas sebesar `ratio` dari tinggi box.
    Tujuan: memastikan helm yang menjulur ke atas tetap tercover
    oleh box Person.
    """
    x1, y1, x2, y2 = box
    h = y2 - y1
    y1_exp = max(0, int(y1 - h * ratio))
    return [x1, y1_exp, x2, y2]


def has_overlap(box_apd, box_person, min_ratio=OVERLAP_THRESHOLD):
    """
    Cek overlap: rasio intersection terhadap area APD.
    Lebih toleran dari is_inside murni.
    """
    ax1, ay1, ax2, ay2 = [float(v) for v in box_apd]
    px1, py1, px2, py2 = [float(v) for v in box_person]

    ix1 = max(ax1, px1); iy1 = max(ay1, py1)
    ix2 = min(ax2, px2); iy2 = min(ay2, py2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih

    apd_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    return (intersection / apd_area) >= min_ratio


def apd_center_in_person(box_apd, box_person):
    """Cek apakah titik tengah APD berada di dalam box Person (diperluas)."""
    cx = (box_apd[0] + box_apd[2]) / 2
    cy = (box_apd[1] + box_apd[3]) / 2
    return (box_person[0] <= cx <= box_person[2] and
            box_person[1] <= cy <= box_person[3])


def merge_boxes(boxes):
    """Buat satu bounding box yang mencakup semua box dalam list."""
    arr = np.array(boxes)
    return [arr[:, 0].min(), arr[:, 1].min(),
            arr[:, 2].max(), arr[:, 3].max()]


def cleanup_stale_tracks(active_ids):
    for k in list(smooth_boxes.keys()):
        if k not in active_ids:
            del smooth_boxes[k]


# ==========================================
# THREAD AI
# ==========================================
def ai_worker():
    global latest_results, running
    while running:
        frame_to_process = None
        with lock:
            if latest_frame is not None:
                frame_to_process = latest_frame.copy()

        if frame_to_process is None:
            time.sleep(0.02)
            continue

        try:
            results = model.track(
                frame_to_process,
                conf=CONF_THRESHOLD,
                persist=True,
                tracker="botsort.yaml",
                verbose=False
            )[0]
        except Exception:
            try:
                results = model.predict(
                    frame_to_process,
                    conf=CONF_THRESHOLD,
                    verbose=False
                )[0]
            except Exception:
                time.sleep(0.1)
                continue

        with lock:
            latest_results = results

        time.sleep(0.01)


# ==========================================
# MAIN
# ==========================================
def main():
    global latest_frame, running

    threading.Thread(target=ai_worker, daemon=True).start()

    win_name = "Safety Monitor APD"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)

    H, W = 720, 1280  # resolusi awal

    rotate_mode = 0  # 0: normal, 1: 90 CW, 2: 180, 3: 90 CCW
    force_landscape = True  # Aktif otomatis agar gambar melebar ke samping

    while True:
        ret, frame_raw = cap.read()
        if not ret:
            time.sleep(0.02)
            continue

        frame = frame_raw.copy()
        
        if rotate_mode == 1:
            frame = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
        elif rotate_mode == 2:
            frame = cv2.rotate(frame, cv2.ROTATE_180)
        elif rotate_mode == 3:
            frame = cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
            
        if force_landscape:
            frame = cv2.resize(frame, (1280, 720))

        H, W = frame.shape[:2]

        with lock:
            latest_frame = frame.copy()
            res = latest_results

        if res is not None and res.boxes is not None and len(res.boxes):
            boxes = res.boxes
            has_ids = boxes.id is not None
            ids = boxes.id.int().cpu().tolist() if has_ids else None
            clss  = boxes.cls.int().cpu().tolist()
            xyxys = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist()

            smoothed = []
            if has_ids:
                active_ids = set(ids)
                for tid, cls_id, xyxy, conf in zip(ids, clss, xyxys, confs):
                    sx = ema_smooth(tid, xyxy)
                    smoothed.append((tid, cls_id, list(sx), conf))
                cleanup_stale_tracks(active_ids)
            else:
                for i, (cls_id, xyxy, conf) in enumerate(zip(clss, xyxys, confs)):
                    sx_int = [int(v) for v in xyxy]
                    smoothed.append((i, cls_id, sx_int, conf))
                smooth_boxes.clear()

            persons = [(tid, sx, conf)
                       for tid, cls_id, sx, conf in smoothed
                       if cls_id == PERSON_CLASS_ID]
            apds    = [(tid, cls_id, sx, conf)
                       for tid, cls_id, sx, conf in smoothed
                       if cls_id != PERSON_CLASS_ID and cls_id in APD_CLASS_NAMES]

            if not persons and apds:
                all_apd_boxes = [sx for _, _, sx, _ in apds]
                virtual_box   = merge_boxes(all_apd_boxes)
                persons = [(-1, virtual_box, 1.0)]

            for p_tid, p_sx, p_conf in persons:
                p_expanded = expand_box(p_sx, H, W, ratio=EXPAND_RATIO)

                status = {name: False for name in MANDATORY_NAMES}

                for _, cls_id, a_sx, _ in apds:
                    apd_name = APD_CLASS_NAMES.get(cls_id)
                    if apd_name is None:
                        continue
                    if (has_overlap(a_sx, p_expanded) or
                            apd_center_in_person(a_sx, p_expanded)):
                        status[apd_name] = True

                if p_tid == -1:
                    for _, cls_id, _, _ in apds:
                        apd_name = APD_CLASS_NAMES.get(cls_id)
                        if apd_name:
                            status[apd_name] = True

                missing      = [k for k, v in status.items() if not v]
                is_compliant = len(missing) == 0

                color = (0, 255, 0) if is_compliant else (0, 0, 255)
                x1, y1, x2, y2 = map(int, p_sx)

                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                label = "PATUH" if is_compliant else "PELANGGARAN!"
                cv2.putText(frame, label, (x1, y1 - 8),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                if not is_compliant:
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    missing_text = ", ".join(missing)
                    cv2.putText(frame, f"({missing_text})",
                                (x1 + w + 6, y1 - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        cv2.imshow(win_name, frame)
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            rotate_mode = (rotate_mode + 1) % 4
        elif key == ord('f'):
            force_landscape = not force_landscape

    running = False
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()