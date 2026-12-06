# YOLO PPE Monitoring System

An AI-powered PPE monitoring project using YOLO, OpenCV, and Streamlit. It monitors CCTV or IP camera streams and detects helmets, masks, and safety vests.

## Contents

- `src/monitor_apd_local.py`: local monitoring through an RTSP camera stream.
- `src/monitor_apd_streamlit.py`: Streamlit monitoring dashboard.
- `models/Deteksi_APD.onnx`: PPE detection model.
- `requirements.txt`: required Python packages.

## Setup and Run

1. Create and activate a virtual environment: `python3 -m venv .venv` followed by `source .venv/bin/activate`.
2. Install the dependencies: `pip install -r requirements.txt`.
3. For local RTSP monitoring, copy `.env.example` to `.env` and enter your camera settings.
4. Run `python src/monitor_apd_local.py`, or start the dashboard with `streamlit run src/monitor_apd_streamlit.py`.

The dashboard saves its local settings to `config_setting.json`. Git ignores this file because it may contain credentials. Do not commit `.env`, local settings, or CCTV footage unless they have been reviewed for sharing.
