import os
import time
import subprocess
import threading
import shutil
import io
import json
import requests
import numpy as np
import cv2
import streamlit as st
from datetime import datetime
from ultralytics import YOLO

# ==============================================================================
# 1. KONFIGURASI UTAMA APLIKASI & PENYIMPANAN SETTING
# ==============================================================================
CONFIG_FILE = "config_setting.json"

def load_config_file():
    if os.path.exists(CONFIG_FILE):
        try:
            with open(CONFIG_FILE, "r") as f:
                return json.load(f)
        except:
            pass
    return {}

def save_config_file(data):
    try:
        with open(CONFIG_FILE, "w") as f:
            json.dump(data, f, indent=4)
        st.sidebar.success("Setting tersimpan permanen!")
    except Exception as e:
        st.sidebar.error(f"Gagal simpan: {e}")

class AppConfig:
    PAGE_TITLE = "Sistem Monitoring APD"
    LAYOUT = "wide"
    
    PERSON_CLASS_ID = 2
    APD_CLASS_NAMES = {0: "Helm", 1: "Masker", 3: "Rompi"}
    MANDATORY_NAMES = list(APD_CLASS_NAMES.values())
    
    DEFAULT_MODEL_PATH = "models/Deteksi_APD.onnx"
    
    OVERLAP_THRESHOLD = 0.10
    EXPAND_RATIO = 0.30
    SMOOTH_ALPHA = 0.35
    
    FRAME_WIDTH = 640
    FRAME_HEIGHT = 360
    MAX_LOGS = 10


# ==============================================================================
# 2. PENGATURAN GAYA TAMPILAN (CSS)
# ==============================================================================
class CSSStyles:
    STYLES = """
        <style>
            .main-title { 
                font-size: 32px; 
                font-weight: bold; 
                color: #1E3A8A; 
                margin-bottom: 20px; 
            }
            .metric-card { 
                background-color: #F3F4F6; 
                padding: 15px; 
                border-radius: 10px; 
                border-left: 5px solid #3B82F6; 
                margin-bottom: 10px;
            }
            .violation-card { 
                background-color: #FEE2E2; 
                padding: 15px; 
                border-radius: 10px; 
                border-left: 5px solid #EF4444; 
                margin-bottom: 10px;
            }
            .log-container {
                background-color: #F9FAFB;
                padding: 10px;
                border-radius: 10px;
                border: 1px solid #E5E7EB;
                max-height: 500px;
                overflow-y: auto;
            }
            .log-entry {
                padding: 8px 12px;
                margin: 4px 0;
                background-color: white;
                border-radius: 6px;
                border-left: 3px solid #EF4444;
                font-size: 14px;
                box-shadow: 0 1px 2px rgba(0,0,0,0.05);
            }
            .stButton>button { 
                width: 100%; 
                background-color: #3B82F6; 
                color: white; 
                border-radius: 8px; 
                font-weight: bold; 
            }
            .stButton>button:hover { 
                background-color: #1D4ED8; 
                color: white; 
            }
        </style>
    """


# ==============================================================================
# 3. KELAS PEMBACA FRAME RTSP
# ==============================================================================
class FrameReaderRTSP:
    def __init__(self, url, width=1280, height=720):
        self.url = url
        self.width = width
        self.height = height
        self.frame = None
        self.running = False
        self.thread = None
        self.ffmpeg = shutil.which('ffmpeg') or '/usr/local/bin/ffmpeg'

    def start(self):
        if not self.running:
            self.running = True
            self.thread = threading.Thread(target=self._run, daemon=True)
            self.thread.start()

    def _run(self):
        size = self.width * self.height * 3
        while self.running:
            cmd = [
                self.ffmpeg, '-rtsp_transport', 'tcp', '-i', self.url,
                '-vf', f'scale={self.width}:{self.height},fps=15',
                '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'
            ]
            try:
                proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
                while self.running:
                    raw = proc.stdout.read(size)
                    if not raw or len(raw) != size:
                        break
                    self.frame = np.frombuffer(raw, np.uint8).reshape((self.height, self.width, 3))
                proc.terminate()
                proc.wait()
            except Exception:
                pass
            
            if self.running:
                time.sleep(2)

    def get_frame(self):
        return self.frame

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=1)


# ==============================================================================
# 4. SHARED STATE & THREAD INFERENSI AI
# ==============================================================================
@st.cache_resource
def get_shared_state():
    return {
        "latest_frame": None,
        "latest_results": None,
        "lock": threading.Lock(),
        "running": False,
        "ai_thread": None,
        "model": None,
        "conf_threshold": 0.35
    }

def ai_worker():
    shared_state = get_shared_state()
    
    while shared_state["running"]:
        frame_to_process = None
        with shared_state["lock"]:
            if shared_state["latest_frame"] is not None:
                frame_to_process = shared_state["latest_frame"].copy()
        
        if frame_to_process is None:
            time.sleep(0.02)
            continue
        
        model = shared_state["model"]
        if model is None:
            time.sleep(0.1)
            continue
        
        try:
            results = model.track(
                frame_to_process, 
                conf=shared_state["conf_threshold"], 
                persist=True, 
                tracker="botsort.yaml", 
                verbose=False
            )[0]
        except Exception:
            try:
                results = model.predict(
                    frame_to_process, 
                    conf=shared_state["conf_threshold"], 
                    verbose=False
                )[0]
            except Exception:
                time.sleep(0.1)
                continue
        
        with shared_state["lock"]:
            shared_state["latest_results"] = results
        
        time.sleep(0.01)


# ==============================================================================
# 5. INISIALISASI SESSION STATE STREAMLIT
# ==============================================================================
def initialize_session_state():
    defaults = {
        'running': False,
        'smooth_boxes': {},
        'log_list': [],
        'reader': None,
        'status_placeholder': None,
        'total_workers_placeholder': None,
        'violation_placeholder': None
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ==============================================================================
# 6. FUNGSI UTILITAS & GEOMETRI BBOX
# ==============================================================================
def expand_box(box, ratio):
    x1, y1, x2, y2 = box
    h = y2 - y1
    y1_exp = max(0, int(y1 - h * ratio))
    return [x1, y1_exp, x2, y2]

def has_overlap(box_apd, box_person, min_ratio):
    ax1, ay1, ax2, ay2 = [float(v) for v in box_apd]
    px1, py1, px2, py2 = [float(v) for v in box_person]
    
    ix1 = max(ax1, px1)
    iy1 = max(ay1, py1)
    ix2 = min(ax2, px2)
    iy2 = min(ay2, py2)
    
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih
    
    apd_area = max(1.0, (ax2 - ax1) * (ay2 - ay1))
    return (intersection / apd_area) >= min_ratio

def apd_center_in_person(box_apd, box_person):
    cx = (box_apd[0] + box_apd[2]) / 2
    cy = (box_apd[1] + box_apd[3]) / 2
    return (box_person[0] <= cx <= box_person[2] and 
            box_person[1] <= cy <= box_person[3])

def merge_boxes(boxes):
    arr = np.array(boxes)
    return [arr[:, 0].min(), arr[:, 1].min(), arr[:, 2].max(), arr[:, 3].max()]

def cleanup_stale_tracks(active_ids, smooth_dict):
    for k in list(smooth_dict.keys()):
        if k not in active_ids:
            del smooth_dict[k]

def ema_smooth(track_id, new_box, smooth_dict, alpha):
    nb = np.array(new_box, dtype=float)
    if track_id not in smooth_dict:
        smooth_dict[track_id] = nb
    else:
        smooth_dict[track_id] = alpha * nb + (1 - alpha) * smooth_dict[track_id]
    return smooth_dict[track_id].astype(int)


# ==============================================================================
# 7. FUNGSI KIRIM NOTIFIKASI (TELEGRAM & ESP32)
# ==============================================================================
def trigger_alarm_async(frame_img, missing_items, esp32_url, bot_token, chat_id, location_name="Kamera Proyek 1"):
    def task():
        try:
            requests.get(esp32_url, timeout=3)
        except Exception:
            pass
        
        try:
            ret, buffer = cv2.imencode('.jpg', frame_img)
            if ret:
                io_buf = io.BytesIO(buffer)
                url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
                
                missing_str = ", ".join(missing_items)
                current_time_str = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
                
                message = (
                    "PELANGGARAN APD TERDETEKSI\n\n"
                    f"Waktu        : {current_time_str}\n"
                    f"Lokasi       : {location_name}\n"
                    f"Pelanggaran  : {missing_str}\n"
                )
                
                files = {'photo': ('alarm.jpg', io_buf, 'image/jpeg')}
                data = {'chat_id': chat_id, 'caption': message}
                requests.post(url, data=data, files=files, timeout=10)
        except Exception:
            pass
    threading.Thread(target=task, daemon=True).start()


# ==============================================================================
# 8. RENDER KOMPONEN ANTARMUKA PENGGUNA (SIDEBAR & KONTROL PANEL)
# ==============================================================================
def render_sidebar():
    saved = load_config_file()
    
    st.sidebar.markdown("### Kontrol Panel")
    
    col_start, col_stop = st.sidebar.columns(2)
    with col_start:
        if st.button("MULAI", width='stretch'):
            st.session_state.running = True
            st.rerun()
    with col_stop:
        if st.button("BERHENTI", width='stretch'):
            st.session_state.running = False
            st.rerun()
    
    st.sidebar.markdown("---")
    
    with st.sidebar.expander("Pengaturan Model AI", expanded=False):
        model_path = st.text_input("Path Model (.onnx)", saved.get("model_path", AppConfig.DEFAULT_MODEL_PATH))
        conf_threshold = st.slider("Confidence Threshold", 0.1, 1.0, saved.get("conf_threshold", 0.35), 0.05)
    
    with st.sidebar.expander("Kamera RTSP", expanded=False):
        rtsp_ip = st.text_input("IP RTSP", saved.get("rtsp_ip", ""))
        rtsp_port = st.text_input("Port RTSP", saved.get("rtsp_port", "554"))
        rtsp_user = st.text_input("User RTSP", saved.get("rtsp_user", ""))
        rtsp_pass = st.text_input("Pass RTSP", saved.get("rtsp_pass", ""), type="password")
        rtsp_channel = st.text_input("Channel RTSP", saved.get("rtsp_channel", "0"))
        rtsp_stream = st.text_input("Stream RTSP", saved.get("rtsp_stream", "0"))
        camera_location = st.text_input("Nama Lokasi Kamera", saved.get("camera_location", "Kamera Proyek 1"))
        force_landscape = st.checkbox("Force Landscape (1280x720)", value=saved.get("force_landscape", True))
    
    with st.sidebar.expander("Notifikasi", expanded=False):
        esp32_url = st.text_input("ESP32 Alarm URL", saved.get("esp32_url", ""))
        bot_token = st.text_input("Bot Token", saved.get("bot_token", ""))
        chat_id = st.text_input("Chat ID", saved.get("chat_id", ""))
        alarm_cooldown = st.number_input("Alarm Cooldown (detik)", value=saved.get("alarm_cooldown", 2))
    
    st.sidebar.markdown("---")
    if st.sidebar.button("Simpan Pengaturan", width='stretch'):
        config_data = {
            "model_path": model_path, "conf_threshold": conf_threshold,
            "rtsp_ip": rtsp_ip, "rtsp_port": rtsp_port,
            "rtsp_user": rtsp_user, "rtsp_pass": rtsp_pass, "rtsp_channel": rtsp_channel,
            "rtsp_stream": rtsp_stream, "camera_location": camera_location,
            "force_landscape": force_landscape,
            "esp32_url": esp32_url, "bot_token": bot_token, "chat_id": chat_id, 
            "alarm_cooldown": alarm_cooldown
        }
        save_config_file(config_data)

    return {
        "model_path": model_path, "conf_threshold": conf_threshold,
        "overlap_threshold": AppConfig.OVERLAP_THRESHOLD, 
        "expand_ratio": AppConfig.EXPAND_RATIO,
        "smooth_alpha": AppConfig.SMOOTH_ALPHA, 
        "rtsp_ip": rtsp_ip, "rtsp_port": rtsp_port,
        "rtsp_user": rtsp_user, "rtsp_pass": rtsp_pass, "rtsp_channel": rtsp_channel,
        "rtsp_stream": rtsp_stream, "camera_location": camera_location,
        "force_landscape": force_landscape,
        "esp32_url": esp32_url, "bot_token": bot_token, "chat_id": chat_id, 
        "alarm_cooldown": alarm_cooldown
    }

def render_kpi_metrics():
    st.markdown("---")
    kpi1, kpi2, kpi3 = st.columns(3)
    st.session_state.status_placeholder = kpi1.empty()
    st.session_state.total_workers_placeholder = kpi2.empty()
    st.session_state.violation_placeholder = kpi3.empty()

def update_kpi_metrics(status, total_workers, num_violators):
    if status == "active":
        st.session_state.status_placeholder.markdown("<div class='metric-card'>STATUS<br><b>Sistem Aktif</b></div>", unsafe_allow_html=True)
    else:
        st.session_state.status_placeholder.markdown("<div class='metric-card' style='border-left:5px solid #6B7280;'>STATUS<br><b>Standby</b></div>", unsafe_allow_html=True)
    
    st.session_state.total_workers_placeholder.markdown(f"<div class='metric-card'>TOTAL PEKERJA<br><b>{total_workers} Orang</b></div>", unsafe_allow_html=True)
    
    if num_violators > 0:
        st.session_state.violation_placeholder.markdown(f"<div class='violation-card'>PELANGGAR<br><b>{num_violators} Orang</b></div>", unsafe_allow_html=True)
    else:
        st.session_state.violation_placeholder.markdown(f"<div class='metric-card'>PELANGGAR<br><b>0 Orang</b></div>", unsafe_allow_html=True)

def render_logs(log_list, placeholder):
    if not log_list:
        placeholder.info("Tidak ada log pelanggaran.")
        return
    log_html = '<div class="log-container">'
    for log in log_list[:AppConfig.MAX_LOGS]:
        log_html += f'<div class="log-entry">{log}</div>'
    log_html += '</div>'
    placeholder.markdown(log_html, unsafe_allow_html=True)


# ==============================================================================
# 9. LOOP UTAMA EKSEKUSI APLIKASI
# ==============================================================================
def run_main_loop(config, video_placeholder, log_placeholder):
    shared_state = get_shared_state()
    shared_state["running"] = True
    shared_state["conf_threshold"] = config["conf_threshold"]
    
    if shared_state["model"] is None:
        try:
            shared_state["model"] = YOLO(config["model_path"], task="detect")
        except Exception as e:
            st.error(f"Gagal memuat model: {e}")
            st.session_state.running = False
            shared_state["running"] = False
            return

    if shared_state["ai_thread"] is None or not shared_state["ai_thread"].is_alive():
        shared_state["ai_thread"] = threading.Thread(target=ai_worker, daemon=True)
        shared_state["ai_thread"].start()

    rtsp_url = (
        f"rtsp://{config['rtsp_user']}:{config['rtsp_pass']}@"
        f"{config['rtsp_ip']}:{config['rtsp_port']}/"
        f"user={config['rtsp_user']}_password={config['rtsp_pass']}_"
        f"channel={config['rtsp_channel']}_stream={config['rtsp_stream']}.sdp?real_stream"
    )

    if st.session_state.reader is None or not st.session_state.reader.running:
        st.session_state.reader = FrameReaderRTSP(rtsp_url, AppConfig.FRAME_WIDTH, AppConfig.FRAME_HEIGHT)
        st.session_state.reader.start()

    last_alarm_time = 0
    update_kpi_metrics("active", 0, 0)

    while st.session_state.running:
        frame_raw = st.session_state.reader.get_frame()
        if frame_raw is None:
            video_placeholder.warning("Menghubungkan ulang / Menunggu frame dari RTSP stream...")
            time.sleep(0.1)
            continue
        
        frame = frame_raw.copy()
        
        if config["force_landscape"]:
            frame = cv2.resize(frame, (AppConfig.FRAME_WIDTH, AppConfig.FRAME_HEIGHT))

        with shared_state["lock"]:
            shared_state["latest_frame"] = frame.copy()
            results = shared_state["latest_results"]

        num_violators = 0
        total_workers = 0

        if results is not None and results.boxes is not None and len(results.boxes):
            boxes = results.boxes
            has_ids = boxes.id is not None
            ids = boxes.id.int().cpu().tolist() if has_ids else None
            clss = boxes.cls.int().cpu().tolist()
            xyxys = boxes.xyxy.cpu().tolist()
            confs = boxes.conf.cpu().tolist()
            
            smoothed = []
            if has_ids:
                active_ids = set(ids)
                for tid, cls_id, xyxy, conf in zip(ids, clss, xyxys, confs):
                    sx = ema_smooth(tid, xyxy, st.session_state.smooth_boxes, config["smooth_alpha"])
                    smoothed.append((tid, cls_id, list(sx), conf))
                cleanup_stale_tracks(active_ids, st.session_state.smooth_boxes)
            else:
                for i, (cls_id, xyxy, conf) in enumerate(zip(clss, xyxys, confs)):
                    smoothed.append((i, cls_id, [int(v) for v in xyxy], conf))
                st.session_state.smooth_boxes.clear()

            persons = [(tid, sx, conf) for tid, cls_id, sx, conf in smoothed if cls_id == AppConfig.PERSON_CLASS_ID]
            apds = [(tid, cls_id, sx, conf) for tid, cls_id, sx, conf in smoothed if cls_id != AppConfig.PERSON_CLASS_ID and cls_id in AppConfig.APD_CLASS_NAMES]

            if not persons and apds:
                virtual_box = merge_boxes([sx for _, _, sx, _ in apds])
                persons = [(-1, virtual_box, 1.0)]

            total_workers = len(persons)

            for p_tid, p_sx, p_conf in persons:
                p_expanded = expand_box(p_sx, config["expand_ratio"])
                status = {name: False for name in AppConfig.MANDATORY_NAMES}
                
                for _, cls_id, a_sx, _ in apds:
                    apd_name = AppConfig.APD_CLASS_NAMES.get(cls_id)
                    if apd_name is None:
                        continue
                    if (has_overlap(a_sx, p_expanded, config["overlap_threshold"]) or apd_center_in_person(a_sx, p_expanded)):
                        status[apd_name] = True
                
                if p_tid == -1:
                    for _, cls_id, _, _ in apds:
                        apd_name = AppConfig.APD_CLASS_NAMES.get(cls_id)
                        if apd_name:
                            status[apd_name] = True

                missing = [k for k, v in status.items() if not v]
                is_compliant = len(missing) == 0

                color = (0, 255, 0) if is_compliant else (0, 0, 255)
                x1, y1, x2, y2 = map(int, p_sx)
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3)

                label = "PATUH" if is_compliant else "PELANGGARAN!"
                cv2.putText(frame, label, (x1, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

                if not is_compliant:
                    num_violators += 1
                    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2)
                    missing_text = ", ".join(missing)
                    cv2.putText(frame, f"({missing_text})", (x1 + w + 6, y1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    now = time.time()
                    if now - last_alarm_time > config["alarm_cooldown"]:
                        last_alarm_time = now
                        trigger_alarm_async(
                            frame.copy(), 
                            missing, 
                            config["esp32_url"], 
                            config["bot_token"], 
                            config["chat_id"], 
                            config["camera_location"]
                        )
                        timestamp = time.strftime('%H:%M:%S')
                        st.session_state.log_list.insert(0, f"[{timestamp}] Melanggar: {missing_text}")
                        if len(st.session_state.log_list) > 100:
                            st.session_state.log_list = st.session_state.log_list[:100]

        update_kpi_metrics("active", total_workers, num_violators)
        render_logs(st.session_state.log_list, log_placeholder)
        
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        video_placeholder.image(frame_rgb, channels="RGB", width='stretch')
        time.sleep(0.01)

    shared_state["running"] = False
    if st.session_state.reader:
        st.session_state.reader.stop()
        st.session_state.reader = None
    update_kpi_metrics("standby", 0, 0)


# ==============================================================================
# 10. FUNGSI UTAMA (ENTRY POINT APLIKASI STREAMLIT)
# ==============================================================================
def main():
    st.set_page_config(page_title=AppConfig.PAGE_TITLE, layout=AppConfig.LAYOUT)
    st.markdown(CSSStyles.STYLES, unsafe_allow_html=True)
    initialize_session_state()
    
    st.markdown("<div class='main-title'>Real-time Monitoring APD</div>", unsafe_allow_html=True)
    
    config = render_sidebar()
    render_kpi_metrics()
    
    st.markdown("---")
    col_video, col_logs = st.columns([2.5, 1])
    
    with col_video:
        st.subheader("Live Video Stream")
        video_placeholder = st.empty()
    
    with col_logs:
        st.subheader("Log Pelanggaran")
        log_placeholder = st.empty()
    
    if st.session_state.running:
        run_main_loop(config, video_placeholder, log_placeholder)
    else:
        update_kpi_metrics("standby", 0, 0)
        video_placeholder.info("Sistem standby. Klik MULAI untuk memulai monitoring.")
        log_placeholder.info("Tidak ada log pelanggaran.")

if __name__ == "__main__":
    main()