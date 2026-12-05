# YOLO PPE Project

Aplikasi pemantauan penggunaan APD dengan YOLO, OpenCV, dan Streamlit.

## Isi

- `src/monitor_apd_local.py`: pemantauan dari kamera RTSP.
- `src/monitor_apd_streamlit.py`: dashboard Streamlit.
- `models/Deteksi_APD.onnx`: model deteksi.
- `requirements.txt`: paket Python yang diperlukan.

## Menjalankan

1. Buat environment: `python3 -m venv .venv` lalu aktifkan dengan `source .venv/bin/activate`.
2. Pasang paket: `pip install -r requirements.txt`.
3. Untuk pemantauan lokal, salin `.env.example` menjadi `.env` dan isi pengaturan RTSP.
4. Jalankan `python src/monitor_apd_local.py` atau buka dashboard dengan `streamlit run src/monitor_apd_streamlit.py`.

Dashboard menyimpan pengaturan lokal ke `config_setting.json`; file itu diabaikan Git karena dapat berisi kredensial. Jangan unggah `.env`, konfigurasi lokal, atau foto CCTV yang belum ditinjau.
