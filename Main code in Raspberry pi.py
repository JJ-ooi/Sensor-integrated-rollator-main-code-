import asyncio
import glob
import json
import os
import queue
import re
import shutil
import threading
import time
import traceback
from collections import deque
from datetime import datetime

import cv2
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import BoundaryNorm, ListedColormap
import pyrealsense2 as rs
import serial
from scipy.spatial.distance import cdist
from fastapi.responses import StreamingResponse
from nicegui import app, ui, run
from ultralytics import YOLO

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, 'recordings')
os.makedirs(OUT_DIR, exist_ok=True)

# ==========================================
# SETTINGS
# ==========================================
DEPTH_MIN_MM = 250
DEPTH_MAX_MM = 1200
TOP_CROP_FRAC = 0.20
CROP_LEFT_PX = 190
CROP_RIGHT_PX = 540
FRAME_TIMEOUT_MS = 5000
MAX_FRAME_TIMEOUTS = 3
MISSING_RESET_FRAMES = 15
DEFAULT_DURATION_S = 10
JPEG_EVERY_N_FRAMES = 2

# --- YOLO Settings ---
MIN_KP_CONF = 0.5
KP_LEFT_ANKLE = 15
KP_RIGHT_ANKLE = 16
DETECT_EVERY_N_FRAMES = 2

# --- Foot Kalman filter (constant-velocity model) ---
FOOT_ACCEL_STD = 4.0
FOOT_MEAS_STD = 0.03

# --- ESP32 serial ports ---
PORT_ESP1_ID = '/dev/serial/by-id/usb-Silicon_Labs_CP2102_USB_to_UART_Bridge_Controller_0001-if00-port0'
PORT_ESP1_FALLBACK = None
PORT_ESP2_ID = '/dev/serial/by-id/usb-1a86_USB_Single_Serial_5B53015041-if00'
PORT_ESP2_FALLBACK = None
BAUD_RATE = 115200
NO_DATA_TIMEOUT_S = 5.0
SYNC_TOLERANCE_S = 0.3

TOF_KF = (200.0, 800.0)
SPEED_KF = (25.0, 100.0)
ESP_MISSING_RESET = 10

# --- Adaptive brake pattern (IDW, Hirotomi 2021, Sec. 3.2) ---
BRAKE_SKIP_S = 0.0
BRAKE_DIST_MAX_CM = 100
BRAKE_DIST_OFFSET_CM = 0.0
BRAKE_SPEED_MIN_CMS = -50
BRAKE_SPEED_MAX_CMS = 150
BRAKE_DIST_STEP_CM = 4
BRAKE_SPEED_STEP_CMS = 1
BRAKE_EDGE_DIST_STEP_CM = 4

BRAKE_EDGE_SPEED_STEP_CMS = 1

BRAKE_IDW_POWER = 3
BRAKE_EDGE_VALUE = 90.0
BRAKE_MILD_THRESHOLD = 30
BRAKE_HARD_THRESHOLD = 60
BRAKE_MAX_POINTS = 1500
BRAKE_STANDSTILL_CMS = 0.0


BRAKE_REF_POINTS = 300


# --- Arduino Mega (electric brake motors, brake_controller.ino) ---
PORT_MEGA_GLOB = '/dev/serial/by-id/usb-Arduino*'
PORT_MEGA_FALLBACK = None

MEGA_BAUD = 115200
MEGA_STATUS_STALE_S = 1.0
MEGA_BOOT_QUIET_S = 2.0

MEGA_NO_DATA_RESET_S = 5.0


# --- Live brake control ---


BRAKE_ANGLE_DEG = (10.0, 53.0, 68.0)
BRAKE_LIVE_SOURCE = 'Filtered'
BRAKE_RELEASE_DELAY_S = 1.0
BRAKE_SLOWDOWN_CMS = 5.0
BRAKE_RELEASE_FULL = False

BRAKE_NO_DIST_HARD_S = 0.5

BRAKE_PATTERN_FILE = os.path.join(OUT_DIR, 'active_brake_pattern.npz')
BRAKE_LEVEL_NAMES = ('none', 'mild', 'hard')

# --- Brake Test tab ---
BT_REACH_TOL_DEG = 1.0
BT_PLACEHOLDER = 'https://dummyimage.com/1200x700/f3f4f6/a1a1aa.png&text=Press+START+BRAKE+TEST'

PLACEHOLDER_IMAGE = 'https://dummyimage.com/1200x700/f3f4f6/a1a1aa.png&text=Press+RECORD+GAIT+to+Generate+Plots'

# ==========================================
# YOLO SETUP
# ==========================================
print("Loading custom fine-tuned YOLOv8 pose model...")
model = YOLO('/home/jetboss/Desktop/best.pt')
model.to('cpu')
model.fuse()

# ==========================================
# SHARED STATE
# ==========================================
state = {
    'camera_connected': False,
    'camera_error': '',
    'camera_diag': '',
    'jpeg': None,

    'live_left_z': None,
    'live_right_z': None,
    'live_sep_cm': None,
    'live_width_cm': None,
    'live_feet': 0,

    'is_recording': False,
    'start_time': 0.0,
    'frame_id': 0,
    'rows': [],
    'reset_filters': False,

    'esp1_connected': False,
    'esp1_last': 0.0,
    'live_esp1_dist_cm': None,
    'live_wheel_speed_cms': 0.0,
    'esp1_rows': [],
    'reset_esp1_filters': False,

    'esp2_connected': False,
    'esp2_last': 0.0,
    'live_esp2_left_cm': None,
    'live_esp2_right_cm': None,
    'live_esp2_sep_cm': None,
    'esp2_rows': [],
    'reset_esp2_filters': False,

    'live_esp1_dist_f': None,
    'live_wheel_speed_f': None,


    'mega_connected': False,
    'mega_port': '',
    'mega_last': 0.0,
    'mega_status': {},
    'mega_events': deque(maxlen=6),
    'mega_rows': [],
    'brake_event_rows': [],


    'brake_enabled': False,
    'brake_enable_t': 0.0,
    'brake_level': 0,
    'brake_pattern_level': None,
    'brake_target_deg': BRAKE_ANGLE_DEG[0],
    'brake_note': '',
    'brake_notice': (0, ''),


    'bt_active': False,
    'bt_start': 0.0,
    'bt_esp1_rows': [],
    'bt_mega_rows': [],
    'bt_event_rows': [],
    'bt_count': 0,
    'bt_last_level': 0,
}

latest_files = {}
stop_event = threading.Event()
cam_thread = None
plot_lock = threading.Lock()


# ==========================================
# KALMAN FILTERS + PER-FOOT TRACKER
# ==========================================
class KalmanFilter1D:
    def __init__(self, process_noise=0.02, measurement_noise=0.08):
        self.q = process_noise
        self.r = measurement_noise
        self.x = None
        self.p = 1.0

    def reset(self):
        self.x = None
        self.p = 1.0

    def update(self, measurement):
        if self.x is None:
            self.x = measurement
        p_predict = self.p + self.q
        gain = p_predict / (p_predict + self.r)
        self.x = self.x + gain * (measurement - self.x)
        self.p = (1.0 - gain) * p_predict
        return self.x


class KalmanCV:
    def __init__(self, accel_std=FOOT_ACCEL_STD, meas_std=FOOT_MEAS_STD):
        self.q = accel_std ** 2
        self.r = meas_std ** 2
        self.reset()

    def reset(self):
        self.x = None
        self.P = None
        self.t = None

    def update(self, z, t):
        if self.x is None:
            self.x = np.array([z, 0.0])
            self.P = np.diag([self.r, 1.0])
            self.t = t
            return float(z)
        dt = max(t - self.t, 1e-3)
        self.t = t
        F = np.array([[1.0, dt], [0.0, 1.0]])
        Q = self.q * np.array([[dt ** 4 / 4.0, dt ** 3 / 2.0],
                               [dt ** 3 / 2.0, dt ** 2]])
        x_pred = F @ self.x
        P_pred = F @ self.P @ F.T + Q
        K = P_pred[:, 0] / (P_pred[0, 0] + self.r)
        self.x = x_pred + K * (z - x_pred[0])
        self.P = P_pred - np.outer(K, P_pred[0, :])
        return float(self.x[0])


class FootTracker:
    def __init__(self):
        self.kz = KalmanCV()
        self.kx = KalmanCV()
        self.missing = 0

    def reset(self):
        self.kz.reset()
        self.kx.reset()
        self.missing = 0

    def update(self, leg, t):
        if leg is None:
            self.missing += 1
            if self.missing > MISSING_RESET_FRAMES:
                self.kz.reset()
                self.kx.reset()
            return None, None
        self.missing = 0
        return self.kz.update(leg['dist_z'], t), self.kx.update(leg['pos_x'], t)


# ==========================================
# FOOT DETECTION (YOLO Only)
# ==========================================
def median_depth_at(depth_mm, px, py, patch=10, min_mm=150, max_mm=4000):
    h, w = depth_mm.shape
    x0, x1 = max(0, px - patch), min(w, px + patch + 1)
    y0, y1 = max(0, py - patch), min(h, py + patch + 1)
    patch_vals = depth_mm[y0:y1, x0:x1]
    valid = patch_vals[(patch_vals >= min_mm) & (patch_vals <= max_mm)]
    if valid.size == 0:
        return None
    return float(np.median(valid)) * 0.001


def detect_feet(depth_image, color_image, intrinsics):
    results = model(color_image, verbose=False, classes=[0], imgsz=320)

    pose_ok = False
    kps, confs = None, None
    leg_l, leg_r = None, None
    conf_l, conf_r = 0.0, 0.0

    if len(results) > 0 and results[0].keypoints is not None and len(results[0].keypoints) > 0:
        kps = results[0].keypoints.xy[0].cpu().numpy()
        confs = results[0].keypoints.conf[0].cpu().numpy()

        def leg_from_kp(kp_idx):
            if confs[kp_idx] < MIN_KP_CONF:
                return None, 0.0
            px = int(kps[kp_idx][0])
            py = int(kps[kp_idx][1])

            if not (0 <= px < 640 and 0 <= py < 480):
                return None, 0.0

            z_m = median_depth_at(depth_image, px, py, patch=10)
            if z_m is None:
                return None, float(confs[kp_idx])

            pos_x = (px - intrinsics.ppx) * z_m / intrinsics.fx

            leg = {
                'px_x': px, 'px_y': py, 'dist_z': z_m, 'pos_x': float(pos_x),
                'x_min': max(0, px - 20), 'x_max': min(640, px + 20),
                'y_min': max(0, py - 20), 'y_max': min(480, py + 20),
                'split_y': py,
            }
            return leg, float(confs[kp_idx])

        leg_l, conf_l = leg_from_kp(KP_LEFT_ANKLE)
        leg_r, conf_r = leg_from_kp(KP_RIGHT_ANKLE)
        pose_ok = (leg_l is not None) or (leg_r is not None)

    return leg_r, leg_l, pose_ok, conf_l, conf_r, kps, confs


def draw_overlay(img, leg_r, leg_l, z_r, z_l, pose_ok, kps, confs):
    if pose_ok and kps is not None:
        for i, (kp_x, kp_y) in enumerate(kps):
            if confs[i] > MIN_KP_CONF:
                cv2.circle(img, (int(kp_x), int(kp_y)), 3, (0, 255, 0), -1)

    for leg, label, z, color in ((leg_r, 'Right', z_r, (0, 0, 255)),
                                 (leg_l, 'Left', z_l, (255, 0, 0))):
        if leg is None:
            continue
        cv2.circle(img, (leg['px_x'], leg['px_y']), 6, color, -1)
        if z is not None:
            cv2.putText(img, f"{z:.2f}m", (leg['px_x'] + 10, leg['px_y']),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
        cv2.putText(img, label, (leg['px_x'] - 25, leg['px_y'] - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    status = "YOLO-Pose-Active" if pose_ok else "NO-POSE"
    cv2.putText(img, f"Mode: {status}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

    if state['is_recording']:
        cv2.circle(img, (25, 45), 8, (0, 0, 255), -1)
        cv2.putText(img, f"REC {state['frame_id']}", (40, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    else:
        cv2.circle(img, (25, 45), 8, (0, 255, 0), -1)
        cv2.putText(img, 'LIVE', (40, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)


# ==========================================
# CAMERA THREAD
# ==========================================
def clear_live_values():
    state['camera_diag'] = ''
    state['jpeg'] = None
    state['live_left_z'] = None
    state['live_right_z'] = None
    state['live_sep_cm'] = None
    state['live_width_cm'] = None
    state['live_feet'] = 0


def camera_worker():
    pipeline = None
    intrinsics = None
    align = None
    timeouts = 0
    start_failures = 0
    tracker_l, tracker_r = FootTracker(), FootTracker()
    diag_frames, diag_t0 = 0, time.time()
    n_frame = 0
    last_detect = None
    r_z = l_z = None

    try:
        while not stop_event.is_set():
            if not state['camera_connected']:
                try:
                    pipeline = rs.pipeline()
                    config = rs.config()
                    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
                    config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
                    profile = pipeline.start(config)
                    intrinsics = profile.get_stream(rs.stream.color) \
                        .as_video_stream_profile().get_intrinsics()
                    align = rs.align(rs.stream.color)

                    state['camera_connected'] = True
                    state['camera_error'] = ''
                    timeouts = 0
                    start_failures = 0
                    print('[CAMERA] RealSense started.')
                except Exception as e:
                    start_failures += 1
                    state['camera_connected'] = False
                    state['camera_error'] = f'start failed: {e}'
                    print(f'[CAMERA] Start failed ({start_failures}): {e}')
                    traceback.print_exc()
                    try:
                        if pipeline:
                            pipeline.stop()
                    except Exception:
                        pass
                    if start_failures % 3 == 2:
                        try:
                            print('[CAMERA] Trying hardware reset...')
                            for d in rs.context().query_devices():
                                d.hardware_reset()
                            stop_event.wait(4.0)
                        except Exception:
                            pass
                    stop_event.wait(2.0)
                    continue

            try:
                frames = pipeline.wait_for_frames(timeout_ms=FRAME_TIMEOUT_MS)
                timeouts = 0
            except RuntimeError as e:
                timeouts += 1
                state['camera_error'] = f'frame timeout {timeouts}/{MAX_FRAME_TIMEOUTS}'
                print(f'[CAMERA] Frame timeout {timeouts}/{MAX_FRAME_TIMEOUTS}: {e}')
                if timeouts >= MAX_FRAME_TIMEOUTS:
                    state['camera_connected'] = False
                    clear_live_values()
                    try:
                        pipeline.stop()
                    except Exception:
                        pass
                    stop_event.wait(1.0)
                continue

            try:
                if state['reset_filters']:
                    state['reset_filters'] = False
                    tracker_l.reset()
                    tracker_r.reset()
                    last_detect = None
                    r_z = l_z = None

                frames = align.process(frames)
                depth_frame = frames.get_depth_frame()
                color_frame = frames.get_color_frame()
                if not depth_frame or not color_frame:
                    continue

                depth_image = np.asanyarray(depth_frame.get_data())
                color_image = np.asanyarray(color_frame.get_data()).copy()


                fresh = (n_frame % DETECT_EVERY_N_FRAMES == 0) or last_detect is None
                if fresh:
                    last_detect = detect_feet(depth_image, color_image, intrinsics)

                leg_r, leg_l, pose_ok, conf_l, conf_r, kps, confs = last_detect

                if fresh:
                    t_now = time.time()
                    r_z, r_x = tracker_r.update(leg_r, t_now)
                    l_z, l_x = tracker_l.update(leg_l, t_now)
                    both_z = l_z is not None and r_z is not None
                    both_x = l_x is not None and r_x is not None

                    state['live_left_z'] = l_z
                    state['live_right_z'] = r_z
                    state['live_sep_cm'] = abs(l_z - r_z) * 100.0 if both_z else None
                    state['live_width_cm'] = abs(r_x - l_x) * 100.0 if both_x else None
                    state['live_feet'] = (1 if leg_l else 0) + (1 if leg_r else 0)

                    if state['is_recording']:
                        state['frame_id'] += 1
                        state['rows'].append({
                            'Frame': state['frame_id'],
                            'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S.%f')[:-3],
                            'Elapsed_Time_s': round(t_now - state['start_time'], 3),

                            'Left_Leg_Detected': leg_l is not None,
                            'Left_Leg_Distance_m_Raw': round(leg_l['dist_z'], 3) if leg_l else None,
                            'Left_Leg_Distance_m_Filtered': round(l_z, 3) if l_z is not None else None,
                            'Left_Leg_X_m_Raw': round(leg_l['pos_x'], 3) if leg_l else None,
                            'Left_Leg_X_m_Filtered': round(l_x, 3) if l_x is not None else None,
                            'Left_Leg_Pixel_X': leg_l['px_x'] if leg_l else None,
                            'Left_Leg_Pixel_Y': leg_l['px_y'] if leg_l else None,

                            'Right_Leg_Detected': leg_r is not None,
                            'Right_Leg_Distance_m_Raw': round(leg_r['dist_z'], 3) if leg_r else None,
                            'Right_Leg_Distance_m_Filtered': round(r_z, 3) if r_z is not None else None,
                            'Right_Leg_X_m_Raw': round(leg_r['pos_x'], 3) if leg_r else None,
                            'Right_Leg_X_m_Filtered': round(r_x, 3) if r_x is not None else None,
                            'Right_Leg_Pixel_X': leg_r['px_x'] if leg_r else None,
                            'Right_Leg_Pixel_Y': leg_r['px_y'] if leg_r else None,

                            'Step_Separation_Depth_m_Raw': round(abs(leg_l['dist_z'] - leg_r['dist_z']), 3) if (leg_l and leg_r) else None,
                            'Step_Separation_Depth_m_Filtered': round(abs(l_z - r_z), 3) if both_z else None,
                            'Step_Width_X_m_Raw': round(abs(leg_r['pos_x'] - leg_l['pos_x']), 3) if (leg_l and leg_r) else None,
                            'Step_Width_X_m_Filtered': round(abs(r_x - l_x), 3) if both_x else None,

                            'Pose_Detected': int(pose_ok),
                            'Left_KP_Confidence': round(conf_l, 2),
                            'Right_KP_Confidence': round(conf_r, 2),
                        })

                n_frame += 1
                if n_frame % JPEG_EVERY_N_FRAMES == 0:
                    draw_overlay(color_image, leg_r, leg_l, r_z, l_z, pose_ok, kps, confs)
                    ok, buf = cv2.imencode('.jpg', color_image, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    if ok:
                        state['jpeg'] = buf.tobytes()

                diag_frames += 1
                now = time.time()
                if now - diag_t0 >= 1.0:
                    roi = depth_image[:, CROP_LEFT_PX:CROP_RIGHT_PX]
                    n_roi = int(np.count_nonzero((roi > DEPTH_MIN_MM) & (roi < DEPTH_MAX_MM)))
                    state['camera_diag'] = (f'{diag_frames / (now - diag_t0):.0f} fps, '
                                            f'{n_roi} px in range, {state["live_feet"]} feet')
                    diag_frames, diag_t0 = 0, now

            except Exception as e:
                state['camera_error'] = f'processing error: {e}'
                print('[CAMERA] Processing error:')
                traceback.print_exc()
    finally:
        try:
            if pipeline:
                pipeline.stop()
        except Exception:
            pass
        state['camera_connected'] = False
        print('[CAMERA] Stopped cleanly.')


def start_camera():
    global cam_thread
    stop_event.clear()
    cam_thread = threading.Thread(target=camera_worker, daemon=True)
    cam_thread.start()


def stop_camera():
    stop_event.set()
    if cam_thread is not None:
        cam_thread.join(timeout=5.0)


# ==========================================
# LIVE VIDEO (MJPEG stream)
# ==========================================
@app.get('/video')
async def video_feed():
    async def frames():
        last = None
        while not stop_event.is_set():
            jpg = state['jpeg']
            if jpg is not None and jpg is not last:
                last = jpg
                yield (b'--frame\r\nContent-Type: image/jpeg\r\n\r\n' + jpg + b'\r\n')
            await asyncio.sleep(0.03)

    return StreamingResponse(frames(), media_type='multipart/x-mixed-replace; boundary=frame')


# ==========================================
# ESP32 SERIAL READERS
# ==========================================
def parse_esp1_line(line):
    try:
        if 'Distance:' in line and 'Speed:' in line:
            d = re.search(r'Distance:\s*(\d+)\s*mm', line)
            dist_cm = float(d.group(1)) / 10.0 if d else None
            sp = re.search(r'Speed:\s*(-?[\d\.]+)\s*m/s', line)
            speed_cms = float(sp.group(1)) * 100.0 if sp else 0.0
            return True, dist_cm, speed_cms
    except Exception as e:
        print(f'ESP1 parse error: {e}')
    return False, None, 0.0


def parse_esp2_line(line):
    try:
        if 'Left:' in line and 'Right:' in line:
            l = re.search(r'Left:\s*(\d+)\s*mm', line)
            r = re.search(r'Right:\s*(\d+)\s*mm', line)
            left_cm = float(l.group(1)) / 10.0 if l else None
            right_cm = float(r.group(1)) / 10.0 if r else None
            sep_cm = abs(left_cm - right_cm) if (left_cm is not None and right_cm is not None) else None
            return True, left_cm, right_cm, sep_cm
    except Exception as e:
        print(f'ESP2 parse error: {e}')
    return False, None, None, None


class ScalarFilter:
    def __init__(self, process_noise, measurement_noise):
        self.kf = KalmanFilter1D(process_noise, measurement_noise)
        self.missing = 0

    def reset(self):
        self.kf.reset()
        self.missing = 0

    def update(self, value):
        if value is None:
            self.missing += 1
            if self.missing > ESP_MISSING_RESET:
                self.kf.reset()
            return None
        self.missing = 0
        return self.kf.update(value)


esp1_dist_f = ScalarFilter(*TOF_KF)
esp1_speed_f = ScalarFilter(*SPEED_KF)
esp2_left_f = ScalarFilter(*TOF_KF)
esp2_right_f = ScalarFilter(*TOF_KF)


def r2(value):
    return round(value, 2) if value is not None else None


def handle_esp1_line(line):
    ok, dist_cm, speed_cms = parse_esp1_line(line)
    if not ok:
        return
    if state['reset_esp1_filters']:
        state['reset_esp1_filters'] = False
        esp1_dist_f.reset()
        esp1_speed_f.reset()
    dist_f = esp1_dist_f.update(dist_cm)
    speed_f = esp1_speed_f.update(speed_cms)

    state['live_esp1_dist_cm'] = dist_cm
    state['live_wheel_speed_cms'] = speed_cms
    state['live_esp1_dist_f'] = dist_f
    state['live_wheel_speed_f'] = speed_f
    state['esp1_last'] = time.time()


    brake_step(dist_cm, dist_f, speed_cms, speed_f)

    def row(t0):
        return {
            'Time_s': round(time.time() - t0, 3),
            'ESP1_ToF_Dist_cm_Raw': dist_cm,
            'ESP1_ToF_Dist_cm_Filtered': r2(dist_f),
            'Wheel_Speed_cms_Raw': speed_cms,
            'Wheel_Speed_cms_Filtered': r2(speed_f),
            'Brake_Enabled': state['brake_enabled'],
            'Brake_Pattern_Level': state['brake_pattern_level'] if state['brake_enabled'] else None,
            'Brake_Level': state['brake_level'] if state['brake_enabled'] else None,
            'Brake_Target_deg': state['brake_target_deg'] if state['brake_enabled'] else None,
        }

    if state['is_recording']:
        state['esp1_rows'].append(row(state['start_time']))

    if state['bt_active']:
        level = state['brake_level'] if state['brake_enabled'] else 0
        if level > 0 and state['bt_last_level'] == 0:
            state['bt_count'] += 1
        state['bt_last_level'] = level
        state['bt_esp1_rows'].append(row(state['bt_start']))


def handle_esp2_line(line):
    ok, left_cm, right_cm, sep_cm = parse_esp2_line(line)
    if not ok:
        return
    if state['reset_esp2_filters']:
        state['reset_esp2_filters'] = False
        esp2_left_f.reset()
        esp2_right_f.reset()
    left_f = esp2_left_f.update(left_cm)
    right_f = esp2_right_f.update(right_cm)
    sep_f = abs(left_f - right_f) if (left_f is not None and right_f is not None) else None

    state['live_esp2_left_cm'] = left_cm
    state['live_esp2_right_cm'] = right_cm
    state['live_esp2_sep_cm'] = sep_cm
    state['esp2_last'] = time.time()
    if state['is_recording']:
        state['esp2_rows'].append({
            'Time_s': round(time.time() - state['start_time'], 3),
            'ESP2_Left_cm_Raw': left_cm,
            'ESP2_Left_cm_Filtered': r2(left_f),
            'ESP2_Right_cm_Raw': right_cm,
            'ESP2_Right_cm_Filtered': r2(right_f),
            'ESP2_Step_Sep_cm_Raw': r2(sep_cm),
            'ESP2_Step_Sep_cm_Filtered': r2(sep_f),
        })


# ==========================================
# ELECTRIC BRAKES: PATTERN, CONTROLLER AND MEGA LINK
# ==========================================
active_pattern = None
latest_recording = {'esp1': None, 'name': None}
brake_lock = threading.Lock()
mega_tx = queue.Queue()


def make_pattern(df_esp1, kind):
    pts, _ = brake_input_points(df_esp1, kind)
    if pts is None:
        raise ValueError(f'no usable {kind} ESP32 #1 data in this recording')
    gx, gy, z, k = brake_pattern(pts)
    levels = np.where(z <= BRAKE_MILD_THRESHOLD, 0, np.where(z <= BRAKE_HARD_THRESHOLD, 1, 2)).astype(np.int8)
    return {'levels': levels, 'z': z, 'xs': gx[0].copy(), 'vs': gy[:, 0].copy(),
            'offset': float(BRAKE_DIST_OFFSET_CM), 'kind': kind, 'n': int(len(pts)), 'weight': float(k)}


def save_pattern(pat, recording_name):
    meta = {
        'recording': recording_name, 'saved': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'kind': pat['kind'], 'n_points': pat['n'], 'point_weight': pat['weight'], 'offset_cm': pat['offset'],
        'settings': {k: v for k, v in globals().items() if k.startswith('BRAKE_') and isinstance(v, (int, float, str, tuple))},
    }
    path = os.path.join(OUT_DIR, f'{recording_name}_brake_pattern.npz')
    np.savez(path, levels=pat['levels'], z=pat['z'], xs=pat['xs'], vs=pat['vs'], meta=json.dumps(meta))
    pd.DataFrame(pat['levels'], index=pat['vs'], columns=pat['xs']).to_csv(
        os.path.join(OUT_DIR, f'{recording_name}_brake_pattern_levels.csv'), index_label='speed_cms \\ dist_cm')
    shutil.copyfile(path, BRAKE_PATTERN_FILE)
    return load_pattern(BRAKE_PATTERN_FILE)


def load_pattern(path):
    with np.load(path, allow_pickle=False) as d:
        meta = json.loads(str(d['meta']))
        return {'levels': d['levels'].copy(), 'z': d['z'].copy(), 'xs': d['xs'].copy(), 'vs': d['vs'].copy(),
                'offset': float(meta['offset_cm']), 'kind': meta['kind'], 'n': meta['n_points'],
                'recording': meta['recording'], 'saved': meta['saved']}


def pattern_level_at(pat, dist_cm, speed_cms):
    xs, vs = pat['xs'], pat['vs']
    d = dist_cm - pat['offset']
    if d > xs[-1] or speed_cms > vs[-1] or speed_cms < vs[0]:
        return 2
    d = max(d, xs[0])
    ix = int(np.clip(np.rint((d - xs[0]) / (xs[1] - xs[0])), 0, len(xs) - 1))
    iy = int(np.clip(np.rint((speed_cms - vs[0]) / (vs[1] - vs[0])), 0, len(vs) - 1))
    return int(pat['levels'][iy, ix])


class BrakeController:

    def __init__(self):
        self.reset()

    def reset(self):
        self.level = 0
        self.onset_speed = 0.0
        self.relax_since = None
        self.no_dist_since = None
        self.note = ''

    def update(self, dist_cm, speed_cms, now):
        if dist_cm is None:
            if self.no_dist_since is None:
                self.no_dist_since = now
            if now - self.no_dist_since < BRAKE_NO_DIST_HARD_S:
                self.note = 'distance reading lost: holding'
                return self.level, None
            want = 2
        else:
            self.no_dist_since = None
            want = pattern_level_at(active_pattern, dist_cm, speed_cms)

        if want > self.level:
            self.level = want
            self.onset_speed = speed_cms
            self.relax_since = None
            self.note = 'no distance reading: hard' if dist_cm is None else f'{BRAKE_LEVEL_NAMES[want]} brake on'
        elif self.level > 0:
            slowed = speed_cms <= self.onset_speed - BRAKE_SLOWDOWN_CMS
            if want < self.level or slowed:
                if self.relax_since is None:
                    self.relax_since = now
                left = BRAKE_RELEASE_DELAY_S - (now - self.relax_since)
                if left > 0:
                    self.note = f'slowed down: letting go in {left:.1f} s'
                else:
                    old = self.level
                    self.level = 0 if BRAKE_RELEASE_FULL else want
                    self.onset_speed = speed_cms
                    self.relax_since = None
                    if self.level == 0:
                        self.note = 'let go'
                    elif self.level < old:
                        self.note = f'eased to {BRAKE_LEVEL_NAMES[self.level]}'
                    else:
                        self.note = 'still in the brake zone: holding'
            else:
                self.relax_since = None
                self.note = 'holding'
        else:
            self.note = ''
        return self.level, want


brake_ctrl = BrakeController()


def brake_step(dist_raw, dist_f, speed_raw, speed_f):
    if not state['brake_enabled'] or active_pattern is None:
        return
    if BRAKE_LIVE_SOURCE == 'Filtered':
        dist, speed = dist_f, (speed_f if speed_f is not None else speed_raw)
    else:
        dist, speed = dist_raw, speed_raw
    with brake_lock:
        if not state['brake_enabled']:
            return
        level, want = brake_ctrl.update(dist, speed, time.time())
        state['brake_level'] = level
        state['brake_pattern_level'] = want
        state['brake_target_deg'] = BRAKE_ANGLE_DEG[level]
        state['brake_note'] = brake_ctrl.note
    mega_send(f'T{BRAKE_ANGLE_DEG[level]:.1f}')


def post_brake_notice(text):
    seq = state['brake_notice'][0] + 1
    state['brake_notice'] = (seq, text)
    print(f'[BRAKES] {text}')


def brakes_off_local(reason):
    with brake_lock:
        was_on = state['brake_enabled']
        state['brake_enabled'] = False
        brake_ctrl.reset()
        state['brake_level'] = 0
        state['brake_pattern_level'] = None
        state['brake_target_deg'] = BRAKE_ANGLE_DEG[0]
        state['brake_note'] = ''
    if was_on:
        post_brake_notice(f'Brakes switched off: {reason}')


def brake_enable_problems():
    st = state['mega_status']
    if not state['mega_connected']:
        return 'brake controller (Mega) not connected'
    if time.time() - state['mega_last'] > MEGA_STATUS_STALE_S or not st:
        return 'brake controller not responding'
    if st.get('homed') != 3:
        return 'brake motors not homed (press HOME)'
    if st.get('mode') == 'H':
        return 'homing in progress'
    if active_pattern is None:
        return 'no brake pattern saved yet (record a walk, then USE AS BRAKE PATTERN)'
    if time.time() - state['esp1_last'] > 1.0:
        return 'no live data from ESP32 #1'
    if finishing['busy']:
        return 'a recording is being saved'
    return ''


def mega_send(cmd):
    if state['mega_connected']:
        mega_tx.put(cmd)


def find_mega_port():
    hits = sorted(glob.glob(PORT_MEGA_GLOB))
    if hits:
        return hits[0]
    if PORT_MEGA_FALLBACK and os.path.exists(PORT_MEGA_FALLBACK):
        return PORT_MEGA_FALLBACK
    return None


def handle_mega_line(line):
    now = time.time()
    if line.startswith('S,'):
        p = line.split(',')
        if len(p) < 9:
            return
        try:
            st = {'mode': p[1], 'a1': float(p[2]), 'a2': float(p[3]), 'target': float(p[4]),
                  'pwm1': int(p[5]), 'pwm2': int(p[6]), 'limits': int(p[7]), 'homed': int(p[8]),
                  'rehome': int(p[9]) if len(p) > 9 else 0}
        except ValueError:
            return
        state['mega_status'] = st
        state['mega_last'] = now

        def mrow(t0):
            return {
                'Time_s': round(now - t0, 3), 'Mega_Mode': st['mode'],
                'Brake_M1_deg': st['a1'], 'Brake_M2_deg': st['a2'], 'Brake_Mega_Target_deg': st['target'],
                'Brake_M1_PWM': st['pwm1'], 'Brake_M2_PWM': st['pwm2'],
                'Limit_Mask': st['limits'], 'Homed_Mask': st['homed'], 'Rehoming': st['rehome'],
            }
        if state['is_recording']:
            state['mega_rows'].append(mrow(state['start_time']))
        if state['bt_active']:
            state['bt_mega_rows'].append(mrow(state['bt_start']))

        if state['brake_enabled'] and st['mode'] != 'B' and now - state['brake_enable_t'] > 1.0:
            last = state['mega_events'][0][1] if state['mega_events'] else 'unknown reason'
            brakes_off_local(f'the brake controller left brake mode ({last})')
    elif line.startswith('E,'):
        text = line[2:]
        state['mega_events'].appendleft((datetime.now().strftime('%H:%M:%S'), text))
        print(f'[MEGA] {text}')
        if state['is_recording']:
            state['brake_event_rows'].append({'Time_s': round(now - state['start_time'], 3), 'Event': text})
        if state['bt_active']:
            state['bt_event_rows'].append({'Time_s': round(now - state['bt_start'], 3), 'Event': text})
        if text.startswith('READY'):
            state['mega_status'] = {}
            brakes_off_local('the brake controller restarted (it homes again by itself)')
        elif text.startswith(('REHOME_FAILED', 'HOMING_FAILED')):
            post_brake_notice(f'Brake controller: {text}')


def mega_worker():
    ser = None
    opened_at = last_rx = 0.0
    resets = 0
    while not stop_event.is_set():
        if ser is None:
            port = find_mega_port()
            try:
                ser = serial.Serial(port, MEGA_BAUD, timeout=0.05, write_timeout=0.5) if port else None
            except Exception:
                ser = None
            state['mega_connected'] = ser is not None
            if ser is None:
                stop_event.wait(2.0)
                continue
            state['mega_port'] = port
            opened_at = last_rx = time.time()
            resets = 0
            while not mega_tx.empty():
                mega_tx.get_nowait()
            print(f'[MEGA] connected on {port} (opening the port restarts the Mega)')
        try:
            booting = time.time() - opened_at < MEGA_BOOT_QUIET_S
            while True:
                try:
                    cmd = mega_tx.get_nowait()
                except queue.Empty:
                    break
                if not booting:
                    ser.write((cmd + '\n').encode('ascii'))
            raw = ser.readline()
            if raw:
                last_rx = time.time()
                resets = 0
                handle_mega_line(raw.decode('ascii', errors='ignore').strip())
            elif MEGA_NO_DATA_RESET_S > 0 and time.time() - last_rx > MEGA_NO_DATA_RESET_S:
                if resets == 0:
                    print(f'[MEGA] silent for {MEGA_NO_DATA_RESET_S:.0f} s: restarting it through the USB line')
                    ser.dtr = False
                    time.sleep(0.1)
                    ser.dtr = True
                    ser.reset_input_buffer()
                    resets = 1
                    opened_at = last_rx = time.time()
                else:
                    raise serial.SerialException('still silent after a restart')
        except (OSError, serial.SerialException) as e:
            print(f'[MEGA] disconnected ({e}), will retry')
            try:
                ser.close()
            except Exception:
                pass
            ser = None
            state['mega_connected'] = False
            state['mega_status'] = {}
            brakes_off_local('the brake controller was disconnected')
        except Exception:
            traceback.print_exc()
    if ser is not None:
        try:
            ser.write(b'E0\n')
            ser.flush()
            ser.close()
        except Exception:
            pass
    state['mega_connected'] = False


def open_serial_port(port_path):
    if not os.path.exists(port_path):
        return None
    try:
        s = serial.Serial()
        s.port = port_path
        s.baudrate = BAUD_RATE
        s.timeout = 0.2


        s.dtr = False
        s.rts = False
        s.open()
        s.reset_input_buffer()
        return s
    except Exception:
        return None


def reset_esp32(ser):
    try:
        ser.dtr = False
        ser.rts = True
        time.sleep(0.1)
        ser.rts = False
    except Exception:
        pass


def serial_worker(key, id_path, fallback_path, handler):
    ser = None
    opened_at = 0.0
    while not stop_event.is_set():
        if ser is None:
            port = id_path if os.path.exists(id_path) else fallback_path
            ser = open_serial_port(port) if port else None
            state[f'{key}_connected'] = ser is not None
            if ser is None:
                stop_event.wait(2.0)
                continue
            opened_at = time.time()
            print(f'[{key.upper()}] connected on {port}')
        try:
            raw = ser.readline()
            if raw:
                handler(raw.decode('utf-8', errors='ignore').strip())


            if NO_DATA_TIMEOUT_S > 0 and time.time() - max(opened_at, state[f'{key}_last']) > NO_DATA_TIMEOUT_S:
                print(f'[{key.upper()}] no data for {NO_DATA_TIMEOUT_S:.0f} s, resetting the ESP32 and reopening')
                reset_esp32(ser)
                try:
                    ser.close()
                except Exception:
                    pass
                ser = None
                state[f'{key}_connected'] = False
                stop_event.wait(1.0)
        except (OSError, serial.SerialException):
            print(f'[{key.upper()}] disconnected, will retry')
            try:
                ser.close()
            except Exception:
                pass
            ser = None
            state[f'{key}_connected'] = False
        except Exception:
            traceback.print_exc()
    if ser is not None:
        try:
            ser.close()
        except Exception:
            pass
    state[f'{key}_connected'] = False


serial_threads = []


def start_all():
    global active_pattern
    if os.path.exists(BRAKE_PATTERN_FILE):
        try:
            active_pattern = load_pattern(BRAKE_PATTERN_FILE)
            print(f"[BRAKES] active pattern: {active_pattern['recording']} ({active_pattern['kind']}, "
                  f"{active_pattern['n']} points, saved {active_pattern['saved']})")
        except Exception as e:
            print(f'[BRAKES] could not load {BRAKE_PATTERN_FILE}: {e}')
    start_camera()
    for key, id_path, fallback, handler in (
            ('esp1', PORT_ESP1_ID, PORT_ESP1_FALLBACK, handle_esp1_line),
            ('esp2', PORT_ESP2_ID, PORT_ESP2_FALLBACK, handle_esp2_line)):
        t = threading.Thread(target=serial_worker, args=(key, id_path, fallback, handler), daemon=True)
        t.start()
        serial_threads.append(t)
    t = threading.Thread(target=mega_worker, daemon=True)
    t.start()
    serial_threads.append(t)


def stop_all():
    brakes_off_local('GUI shutting down')
    stop_camera()
    for t in serial_threads:
        t.join(timeout=2.0)


app.on_startup(start_all)
app.on_shutdown(stop_all)


# ==========================================
# SYNC, SAVE AND DASHBOARD PLOTS
# ==========================================
C_LEFT, C_RIGHT, C_SEP, C_WIDTH = '#1f77b4', '#ff7f0e', '#2ca02c', '#9467bd'
KINDS = ('Raw', 'Filtered')


def col(df, name):
    return pd.to_numeric(df[name], errors='coerce')


def has(df, name):
    return df is not None and name in df.columns and col(df, name).notna().any()


def no_data(ax, text='No data recorded'):
    ax.text(0.5, 0.5, text, ha='center', va='center', transform=ax.transAxes, fontsize=11, color='gray')


def style(ax, title, xlabel, ylabel):
    ax.set_title(title, fontsize=11, fontweight='bold')
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.3)
    if ax.get_legend_handles_labels()[0]:
        ax.legend(loc='upper right', fontsize=8, framealpha=0.9)


def sync_ylim(a, b):
    if a.has_data() and b.has_data():
        lo = min(a.get_ylim()[0], b.get_ylim()[0])
        hi = max(a.get_ylim()[1], b.get_ylim()[1])
        a.set_ylim(lo, hi)
        b.set_ylim(lo, hi)


def build_synced(df_cam, df_esp1, df_esp2, df_mega=None):
    d = df_cam.copy()
    d['Time_s'] = d['Elapsed_Time_s'].astype(float)
    d = d.sort_values('Time_s')
    for e in (df_esp1, df_esp2, df_mega):
        if e is not None and len(e) > 0:
            e = e.sort_values('Time_s')
            d = pd.merge_asof(d, e, on='Time_s', direction='nearest', tolerance=SYNC_TOLERANCE_S)
    return d


def fig_camera(df):
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), layout='constrained')
    fig.suptitle('RealSense depth camera: raw (left) vs Kalman-filtered (right)', fontsize=14, fontweight='bold')
    t = col(df, 'Elapsed_Time_s')
    for c, kind in enumerate(KINDS):
        ax = axes[0, c]
        ax.plot(t, col(df, f'Left_Leg_Distance_m_{kind}'), color=C_LEFT, linewidth=1.8, label='Left foot')
        ax.plot(t, col(df, f'Right_Leg_Distance_m_{kind}'), color=C_RIGHT, linewidth=1.8, label='Right foot')
        style(ax, f'Foot depth over time ({kind})', 'Elapsed Time (s)', 'Distance from camera (m)')

        ax = axes[1, c]
        ax.plot(t, col(df, f'Step_Separation_Depth_m_{kind}') * 100.0, color=C_SEP, linewidth=1.8, label='Step separation (depth)')
        ax.plot(t, col(df, f'Step_Width_X_m_{kind}') * 100.0, color=C_WIDTH, linewidth=1.8, label='Step width (lateral)')
        style(ax, f'Step separation and width ({kind})', 'Elapsed Time (s)', 'Distance (cm)')

        ax = axes[2, c]
        ax.scatter(col(df, f'Left_Leg_X_m_{kind}'), col(df, f'Left_Leg_Distance_m_{kind}'), color=C_LEFT, alpha=0.6, s=18, label='Left foot')
        ax.scatter(col(df, f'Right_Leg_X_m_{kind}'), col(df, f'Right_Leg_Distance_m_{kind}'), color=C_RIGHT, alpha=0.6, s=18, label='Right foot')
        ax.axvline(0, color='black', linestyle='--', linewidth=1, label='Centreline (X=0)')
        ax.set_xlim(-0.6, 0.6)
        style(ax, f'Top-down footprint ({kind})', 'Lateral position X (m)', 'Depth Z (m)')
    for r in range(3):
        sync_ylim(axes[r, 0], axes[r, 1])
    return fig


def fig_tof(df1, df2):
    fig, axes = plt.subplots(3, 2, figsize=(14, 12), layout='constrained')
    fig.suptitle('ToF sensors (ESP32 #1 and #2): raw (left) vs Kalman-filtered (right)', fontsize=14, fontweight='bold')
    twins = []
    for c, kind in enumerate(KINDS):
        ax = axes[0, c]
        if has(df2, f'ESP2_Left_cm_{kind}') or has(df2, f'ESP2_Right_cm_{kind}'):
            t2 = col(df2, 'Time_s')
            ax.plot(t2, col(df2, f'ESP2_Left_cm_{kind}'), color=C_LEFT, linewidth=1.8, label='Left leg')
            ax.plot(t2, col(df2, f'ESP2_Right_cm_{kind}'), color=C_RIGHT, linewidth=1.8, label='Right leg')
        else:
            no_data(ax, 'No ESP32 #2 data recorded')
        style(ax, f'ESP32 #2: leg distance ({kind})', 'Elapsed Time (s)', 'Distance (cm)')

        ax = axes[1, c]
        name = f'ESP2_Step_Sep_cm_{kind}'
        if has(df2, name):
            ax.plot(col(df2, 'Time_s'), col(df2, name), color=C_SEP, linewidth=1.8, label='Step separation')
        else:
            no_data(ax, 'No ESP32 #2 data recorded')
        style(ax, f'ESP32 #2: step separation ({kind})', 'Elapsed Time (s)', 'Distance (cm)')

        ax = axes[2, c]
        twin = ax.twinx()
        twins.append(twin)
        d_name, s_name = f'ESP1_ToF_Dist_cm_{kind}', f'Wheel_Speed_cms_{kind}'
        if has(df1, d_name) or has(df1, s_name):
            t1 = col(df1, 'Time_s')
            ax.plot(t1, col(df1, d_name), color='#d62728', linewidth=1.8, label='Frame ToF distance (cm)')
            twin.plot(t1, col(df1, s_name), color='gray', linewidth=1.5, linestyle='--', label='Wheel speed (cm/s)')
            twin.set_ylabel('Wheel speed (cm/s)', color='gray')
        else:
            no_data(ax, 'No ESP32 #1 data recorded')
        style(ax, f'ESP32 #1: frame ToF and wheel speed ({kind})', 'Elapsed Time (s)', 'Distance (cm)')
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = twin.get_legend_handles_labels()
        if h1 or h2:
            ax.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8, framealpha=0.9)
    for r in range(3):
        sync_ylim(axes[r, 0], axes[r, 1])
    sync_ylim(twins[0], twins[1])
    return fig


def fig_compare(df_cam, df1, df2):
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), layout='constrained')
    fig.suptitle('Camera vs ToF sensors: raw (left) vs Kalman-filtered (right)', fontsize=14, fontweight='bold')
    tc = col(df_cam, 'Elapsed_Time_s')
    for c, kind in enumerate(KINDS):
        ax = axes[0, c]
        ax.plot(tc, col(df_cam, f'Left_Leg_Distance_m_{kind}'), color=C_LEFT, linewidth=2.0, label='Camera left')
        ax.plot(tc, col(df_cam, f'Right_Leg_Distance_m_{kind}'), color=C_RIGHT, linewidth=2.0, label='Camera right')
        if has(df2, f'ESP2_Left_cm_{kind}'):
            ax.plot(col(df2, 'Time_s'), col(df2, f'ESP2_Left_cm_{kind}') / 100.0, color=C_LEFT, linestyle='--', linewidth=1.6, label='ToF left')
        if has(df2, f'ESP2_Right_cm_{kind}'):
            ax.plot(col(df2, 'Time_s'), col(df2, f'ESP2_Right_cm_{kind}') / 100.0, color=C_RIGHT, linestyle='--', linewidth=1.6, label='ToF right')
        style(ax, f'Leg distance: camera vs ToF ({kind})', 'Elapsed Time (s)', 'Distance (m)')

        ax = axes[1, c]
        ax.plot(tc, col(df_cam, f'Step_Separation_Depth_m_{kind}') * 100.0, color=C_SEP, linewidth=2.0, label='Camera')
        if has(df2, f'ESP2_Step_Sep_cm_{kind}'):
            ax.plot(col(df2, 'Time_s'), col(df2, f'ESP2_Step_Sep_cm_{kind}'), color='darkorange', linestyle='--', linewidth=1.8, label='ESP32 #2 ToF')
        style(ax, f'Step separation: camera vs ToF ({kind})', 'Elapsed Time (s)', 'Step separation (cm)')
    for r in range(2):
        sync_ylim(axes[r, 0], axes[r, 1])
    return fig


BRAKE_CMAP = ListedColormap(['#eef5ee', '#f2d600', '#d1506a'])


def brake_boundary_points():
    dmax = float(BRAKE_DIST_MAX_CM)
    vmin, vmax = float(BRAKE_SPEED_MIN_CMS), float(BRAKE_SPEED_MAX_CMS)
    xs = np.unique(np.append(np.arange(0.0, dmax, BRAKE_EDGE_DIST_STEP_CM), dmax))
    vs = np.unique(np.append(np.arange(vmin, vmax, BRAKE_EDGE_SPEED_STEP_CMS), vmax))
    return np.unique(np.vstack((
        np.column_stack((xs, np.full(len(xs), vmin))),
        np.column_stack((xs, np.full(len(xs), vmax))),
        np.column_stack((np.full(len(vs), dmax), vs)),
    )), axis=0)


def brake_pattern(pts):
    edges = brake_boundary_points()
    known_pts = np.vstack((pts, edges))
    known_z = np.concatenate((np.zeros(len(pts)), np.full(len(edges), BRAKE_EDGE_VALUE)))


    k = max(1.0, BRAKE_REF_POINTS / len(pts)) if BRAKE_REF_POINTS else 1.0
    point_w = np.concatenate((np.full(len(pts), k), np.ones(len(edges))))

    xs = np.arange(0.0, BRAKE_DIST_MAX_CM + 1e-9, BRAKE_DIST_STEP_CM)
    vs = np.arange(float(BRAKE_SPEED_MIN_CMS), BRAKE_SPEED_MAX_CMS + 1e-9, BRAKE_SPEED_STEP_CMS)
    gx, gy = np.meshgrid(xs, vs)
    dist = cdist(np.c_[gx.ravel(), gy.ravel()], known_pts)
    dist[dist == 0] = 1e-10
    w = point_w / (dist ** BRAKE_IDW_POWER)
    z_grid = (w @ known_z / w.sum(axis=1)).reshape(gx.shape)


    if BRAKE_STANDSTILL_CMS > 0:
        z_grid[np.abs(gy) <= BRAKE_STANDSTILL_CMS] = 0.0
    return gx, gy, z_grid, k


def brake_input_points(df1, kind):
    d_name, s_name = f'ESP1_ToF_Dist_cm_{kind}', f'Wheel_Speed_cms_{kind}'
    if not (has(df1, d_name) and has(df1, s_name)):
        return None, 0
    d = df1[col(df1, 'Time_s') >= BRAKE_SKIP_S]
    pts = pd.concat([col(d, d_name) - BRAKE_DIST_OFFSET_CM, col(d, s_name)], axis=1).dropna().to_numpy()
    inside = ((pts[:, 0] >= 0) & (pts[:, 0] <= BRAKE_DIST_MAX_CM) &
              (pts[:, 1] >= BRAKE_SPEED_MIN_CMS) & (pts[:, 1] <= BRAKE_SPEED_MAX_CMS))
    dropped = int((~inside).sum())
    pts = pts[inside]
    if len(pts) == 0:
        return None, dropped
    if len(pts) > BRAKE_MAX_POINTS:
        pts = pts[np.linspace(0, len(pts) - 1, BRAKE_MAX_POINTS).astype(int)]
    return pts, dropped


def idw_panel(fig, ax, pts, title, dropped=0):
    ax.set_title(title, fontsize=11, fontweight='bold')
    if pts is None or len(pts) == 0:
        msg = f'No ESP32 #1 data after the first {BRAKE_SKIP_S:g} s'
        if dropped:
            msg += f'\n({dropped} points outside the chart)'
        no_data(ax, msg)
        ax.set_xticks([])
        ax.set_yticks([])
        return

    gx, gy, z_grid, k = brake_pattern(pts)
    levels = [0.0, BRAKE_MILD_THRESHOLD, BRAKE_HARD_THRESHOLD, BRAKE_EDGE_VALUE + 0.01]
    contour = ax.contourf(gx, gy, z_grid, levels=levels, cmap=BRAKE_CMAP,
                          norm=BoundaryNorm(levels, BRAKE_CMAP.N))
    mids = [(levels[i] + levels[i + 1]) / 2.0 for i in range(3)]
    cbar = fig.colorbar(contour, ax=ax, ticks=mids, label='Brake strength')
    cbar.ax.set_yticklabels([f'none\n(≤{BRAKE_MILD_THRESHOLD})',
                             f'mild\n(≤{BRAKE_HARD_THRESHOLD})',
                             f'hard\n(>{BRAKE_HARD_THRESHOLD})'])

    if BRAKE_STANDSTILL_CMS > 0:
        for v in (-BRAKE_STANDSTILL_CMS, BRAKE_STANDSTILL_CMS):
            ax.axhline(v, color='dimgray', linestyle='--', linewidth=0.9)
        ax.text(1.5, BRAKE_STANDSTILL_CMS + 2, f'standstill band (±{BRAKE_STANDSTILL_CMS:g} cm/s): no brake',
                fontsize=8, color='dimgray', va='bottom')
    path_label = f'Walking path, value 0 (n={len(pts)})'
    if k > 1.0:
        path_label += f', each weighted x{k:.1f} (= {BRAKE_REF_POINTS} pts)'
    ax.scatter(pts[:, 0], pts[:, 1], c='#1f5fa8', edgecolors='white', linewidths=0.5, s=22,
               label=path_label)
    ax.set_xlim(0, BRAKE_DIST_MAX_CM)
    ax.set_ylim(BRAKE_SPEED_MIN_CMS, BRAKE_SPEED_MAX_CMS)
    xlabel = 'Distance from walker (cm)'
    if BRAKE_DIST_OFFSET_CM:
        xlabel += f', sensor offset {BRAKE_DIST_OFFSET_CM:g} cm removed'
    ax.set_xlabel(xlabel)
    ax.set_ylabel('Speed (cm/s)')
    if dropped:
        ax.text(0.99, 0.01, f'{dropped} points outside the chart not used', transform=ax.transAxes,
                ha='right', va='bottom', fontsize=8, color='dimgray')
    ax.legend(loc='upper left', fontsize=8)
    ax.grid(True, alpha=0.3)


def fig_brake(df1):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), layout='constrained')
    settings = [f'u = {BRAKE_IDW_POWER}', f'grid {BRAKE_SPEED_STEP_CMS:g} cm/s x {BRAKE_DIST_STEP_CM:g} cm',
                f'boundary at {BRAKE_DIST_MAX_CM:g} cm',
                f'edge points every {BRAKE_EDGE_DIST_STEP_CM:g} cm / {BRAKE_EDGE_SPEED_STEP_CMS:g} cm/s']
    changes = [] if BRAKE_SKIP_S == 0 else [f'first {BRAKE_SKIP_S:g} s skipped']
    if BRAKE_REF_POINTS:
        changes.append(f'short walks weighted to {BRAKE_REF_POINTS} samples')
    if BRAKE_STANDSTILL_CMS > 0:
        changes.append(f'standstill band ±{BRAKE_STANDSTILL_CMS:g} cm/s = no brake')
    fig.suptitle('Adaptive brake pattern: raw (left) vs filtered (right) inputs',
                 fontsize=14, fontweight='bold')
    fig.supxlabel('Settings: ' + ', '.join(settings) + '\nChanges from the paper: ' + ', '.join(changes),
                  fontsize=10, color='dimgray')
    for c, kind in enumerate(KINDS):
        pts, dropped = brake_input_points(df1, kind)
        idw_panel(fig, axes[c], pts, f'Brake pattern ({kind} ESP32 #1 data)', dropped)
    return fig


def analyse_brake_test(df1, dfm):
    brakes = []
    if df1 is None or 'Brake_Level' not in df1:
        return brakes
    kind = BRAKE_LIVE_SOURCE
    t = col(df1, 'Time_s').to_numpy()
    lvl = col(df1, 'Brake_Level').fillna(0).to_numpy().astype(int)
    speed = col(df1, f'Wheel_Speed_cms_{kind}').to_numpy()
    dist = col(df1, f'ESP1_ToF_Dist_cm_{kind}').to_numpy()
    n, i = len(t), 0
    while i < n:
        if lvl[i] > 0 and (i == 0 or lvl[i - 1] == 0):
            j = i
            while j + 1 < n and lvl[j + 1] > 0:
                j += 1
            released = j + 1 < n
            end = t[j + 1] if released else t[j]
            peak = int(lvl[i:j + 1].max())
            brakes.append({
                'Brake': len(brakes) + 1,
                'Start_s': round(float(t[i]), 2), 'End_s': round(float(end), 2),
                'Duration_s': round(float(end - t[i]), 2),
                'First_Level': BRAKE_LEVEL_NAMES[int(lvl[i])], 'Max_Level': BRAKE_LEVEL_NAMES[peak],
                'Speed_at_start_cms': r2(float(speed[i])) if np.isfinite(speed[i]) else None,
                'Distance_at_start_cm': r2(float(dist[i])) if np.isfinite(dist[i]) else None,
                'Released_before_stop': released,
                'Reach_time_s': None, 'Peak_angle_deg': None,
            })
            i = j + 1
        else:
            i += 1

    if has(dfm, 'Brake_M1_deg') and brakes:
        tm = col(dfm, 'Time_s').to_numpy()
        a1 = col(dfm, 'Brake_M1_deg').to_numpy()
        a2 = col(dfm, 'Brake_M2_deg').to_numpy()
        tg = col(dfm, 'Brake_Mega_Target_deg').to_numpy()
        for b in brakes:
            win = (tm >= b['Start_s']) & (tm <= b['End_s'] + 0.5)
            if win.any():
                b['Peak_angle_deg'] = r2(float(np.nanmax(np.maximum(a1[win], a2[win]))))
            reached = win & (tg >= BRAKE_ANGLE_DEG[0] + 3.0) & \
                (np.abs(a1 - tg) <= BT_REACH_TOL_DEG) & (np.abs(a2 - tg) <= BT_REACH_TOL_DEG)
            if reached.any():
                b['Reach_time_s'] = round(float(tm[reached][0] - b['Start_s']), 2)
    return brakes


BT_SUMMARY_KEYS = ('Test duration (s)', 'Brakes enabled during test', 'Number of brakes', 'Reached hard',
                   'Mild only', 'Total time braking (s)', 'Mean brake duration (s)',
                   'Mean time to reach angle (s)', 'Brakes that never reached the angle')


def brake_test_summary(df1, brakes, duration):
    n = len(brakes)
    enabled = bool(df1 is not None and 'Brake_Enabled' in df1 and df1['Brake_Enabled'].astype(bool).any())
    durations = [b['Duration_s'] for b in brakes]
    reach = [b['Reach_time_s'] for b in brakes if b['Reach_time_s'] is not None]
    values = (round(duration, 1), 'yes' if enabled else 'NO', n,
              sum(b['Max_Level'] == 'hard' for b in brakes), sum(b['Max_Level'] == 'mild' for b in brakes),
              round(sum(durations), 1),
              round(float(np.mean(durations)), 2) if durations else None,
              round(float(np.mean(reach)), 2) if reach else None,
              sum(b['Reach_time_s'] is None for b in brakes))
    return dict(zip(BT_SUMMARY_KEYS, values))


def fig_brake_test(df1, dfm, brakes, summary):
    fig, axes = plt.subplots(3, 1, figsize=(14, 10), sharex=True, layout='constrained')
    fig.suptitle(f"Brake test: {summary['Number of brakes']} brakes in {summary['Test duration (s)']:g} s "
                 f"({summary['Reached hard']} reached hard)", fontsize=14, fontweight='bold')
    if not has(df1, 'Brake_Level'):
        for ax in axes:
            no_data(ax, 'Brakes were not enabled during this test')
        return fig
    kind = BRAKE_LIVE_SOURCE
    t1 = col(df1, 'Time_s')

    ax = axes[0]
    ax.plot(t1, col(df1, f'Wheel_Speed_cms_{kind}'), color='gray', linewidth=1.6, label=f'Wheel speed ({kind})')
    ax.set_ylabel('Speed (cm/s)')
    twin = ax.twinx()
    twin.plot(t1, col(df1, f'ESP1_ToF_Dist_cm_{kind}'), color='#d62728', linewidth=1.6, label=f'Distance ({kind})')
    twin.set_ylabel('Distance from walker (cm)', color='#d62728')
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = twin.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc='upper right', fontsize=8)
    ax.set_title('Inputs to the brake pattern', fontsize=11, fontweight='bold')
    ax.grid(True, alpha=0.3)

    ax = axes[1]
    ax.step(t1, col(df1, 'Brake_Pattern_Level'), where='post', color='#9467bd', linewidth=1.2,
            linestyle='--', label='Pattern says')
    ax.step(t1, col(df1, 'Brake_Level'), where='post', color='#d1506a', linewidth=2.0,
            label=f'Applied (released {BRAKE_RELEASE_DELAY_S:g} s after slowing down)')
    ax.set_yticks([0, 1, 2])
    ax.set_yticklabels(BRAKE_LEVEL_NAMES)
    ax.set_ylim(-0.3, 2.6)
    style(ax, 'Brake level', '', 'Level')

    ax = axes[2]
    if has(dfm, 'Brake_M1_deg'):
        tm = col(dfm, 'Time_s')
        ax.plot(tm, col(dfm, 'Brake_Mega_Target_deg'), color='black', linestyle='--', linewidth=1.2, label='Target')
        ax.plot(tm, col(dfm, 'Brake_M1_deg'), color=C_LEFT, linewidth=1.6, label='Motor 1')
        ax.plot(tm, col(dfm, 'Brake_M2_deg'), color=C_RIGHT, linewidth=1.6, label='Motor 2')
    else:
        no_data(ax, 'No brake controller data recorded')
    style(ax, 'Brake motor angles', 'Elapsed Time (s)', 'Angle (deg)')


    for b in brakes:
        colour = '#d1506a' if b['Max_Level'] == 'hard' else '#f2d600'
        for a in axes:
            a.axvspan(b['Start_s'], b['End_s'], color=colour, alpha=0.18, linewidth=0)
        axes[1].text((b['Start_s'] + b['End_s']) / 2.0, 2.35, str(b['Brake']), ha='center', va='center',
                     fontsize=8, fontweight='bold')
    return fig


def save_brake_test(df1, dfm, dfe, base, duration):
    brakes = analyse_brake_test(df1, dfm)
    summary = brake_test_summary(df1, brakes, duration)
    df_b = pd.DataFrame(brakes) if brakes else pd.DataFrame(columns=['Brake', 'Start_s', 'End_s', 'Duration_s'])
    df_s = pd.DataFrame(list(summary.items()), columns=['Measure', 'Value'])
    try:
        data_path = base + '_data.xlsx'
        with pd.ExcelWriter(data_path) as xw:
            df_s.to_excel(xw, sheet_name='Summary', index=False)
            df_b.to_excel(xw, sheet_name='Brakes', index=False)
            if df1 is not None:
                df1.to_excel(xw, sheet_name='ESP32 1 + brake level', index=False)
            if dfm is not None:
                dfm.to_excel(xw, sheet_name='Brake motors', index=False)
            if dfe is not None:
                dfe.to_excel(xw, sheet_name='Controller events', index=False)
    except Exception as e:
        print(f'Excel export failed ({e}); saving CSV files instead')
        data_path = base + '_brakes.csv'
        df_b.to_csv(data_path, index=False)
        df_s.to_csv(base + '_summary.csv', index=False)
        if df1 is not None:
            df1.to_csv(base + '_esp1.csv', index=False)
        if dfm is not None:
            dfm.to_csv(base + '_motors.csv', index=False)
    with plot_lock:
        fig = fig_brake_test(df1, dfm, brakes, summary)
        fig.savefig(base + '_plot.png', dpi=130, bbox_inches='tight')
        fig.savefig(base + '_plot.pdf', bbox_inches='tight')
        plt.close(fig)
    names = {'data': os.path.basename(data_path), 'png': os.path.basename(base + '_plot.png'),
             'pdf': os.path.basename(base + '_plot.pdf')}
    return names, summary


def make_dashboards(df_cam, df_esp1, df_esp2, base_path, df_mega=None):
    builders = {
        'camera': lambda: fig_camera(df_cam),
        'tof': lambda: fig_tof(df_esp1, df_esp2),
        'compare': lambda: fig_compare(df_cam, df_esp1, df_esp2),
        'brake': lambda: fig_brake(df_esp1),
    }
    pdf_path = base_path + '_plots.pdf'
    pngs = {}
    with plot_lock:
        with PdfPages(pdf_path) as pdf:
            for key, build in builders.items():
                try:
                    fig = build()
                    png = f'{base_path}_{key}.png'
                    fig.savefig(png, dpi=130, bbox_inches='tight')
                    pdf.savefig(fig, bbox_inches='tight')
                    plt.close(fig)
                    pngs[key] = os.path.basename(png)
                except Exception:
                    print(f'Plot "{key}" failed:')
                    traceback.print_exc()
                    plt.close('all')
    return pngs, os.path.basename(pdf_path)


def save_outputs(df_cam, df_esp1, df_esp2, base, df_mega=None, df_bev=None):
    df_sync = build_synced(df_cam, df_esp1, df_esp2, df_mega)

    cam_csv = base + '_camera.csv'
    df_cam.to_csv(cam_csv, index=False)

    try:
        data_path = base + '_data.xlsx'
        with pd.ExcelWriter(data_path) as xw:
            df_sync.to_excel(xw, sheet_name='Synced', index=False)
            df_cam.to_excel(xw, sheet_name='Camera', index=False)
            if df_esp1 is not None:
                df_esp1.to_excel(xw, sheet_name='ESP32 1 wheel+ToF', index=False)
            if df_esp2 is not None:
                df_esp2.to_excel(xw, sheet_name='ESP32 2 leg ToF', index=False)
            if df_mega is not None:
                df_mega.to_excel(xw, sheet_name='Brake motors', index=False)
            if df_bev is not None:
                df_bev.to_excel(xw, sheet_name='Brake events', index=False)
    except Exception as e:
        print(f'Excel export failed ({e}); saving the synced data as CSV instead')
        data_path = base + '_synced.csv'
        df_sync.to_csv(data_path, index=False)

    pngs, pdf_name = make_dashboards(df_cam, df_esp1, df_esp2, base, df_mega)
    names = {'csv': os.path.basename(cam_csv), 'data': os.path.basename(data_path), 'pdf': pdf_name}
    names.update({f'png_{k}': v for k, v in pngs.items()})
    return names


# ==========================================
# RECORDING + PAGE
# ==========================================
finishing = {'busy': False}

app.add_static_files('/recordings', OUT_DIR)


@ui.page('/')
def index():

    result_images = {}

    def begin_recording():
        state['rows'] = []
        state['esp1_rows'] = []
        state['esp2_rows'] = []
        state['mega_rows'] = []
        state['brake_event_rows'] = []
        if state['brake_enabled']:
            ui.notify('Brakes are ON: this walk is braked, so do not use it as a brake pattern '
                      '(Hirotomi builds patterns from unassisted walking).', type='warning', timeout=6000)
        state['reset_esp1_filters'] = True
        state['reset_esp2_filters'] = True
        state['frame_id'] = 0
        state['reset_filters'] = True
        state['start_time'] = time.time()
        state['is_recording'] = True
        btn_record.set_text('STOP RECORDING')
        btn_record.props('color=grey-8')
        ui.notify('Recording started', type='info')

    async def finish_recording():
        if finishing['busy']:
            return
        finishing['busy'] = True
        try:
            state['is_recording'] = False
            btn_record.set_text('RECORD GAIT')
            btn_record.props('color=red-7')

            rows = list(state['rows'])
            esp1_rows = list(state['esp1_rows'])
            esp2_rows = list(state['esp2_rows'])
            mega_rows = list(state['mega_rows'])
            bev_rows = list(state['brake_event_rows'])
            if len(rows) < 3:
                ui_timer.set_text('Too few camera frames recorded')
                ui.notify('Not enough camera frames were recorded. Is the camera Active?', type='warning')
                return

            ui_timer.set_text('Saving and plotting...')
            stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            base = os.path.join(OUT_DIR, f'gait_{stamp}')
            df_cam = pd.DataFrame(rows)
            df_esp1 = pd.DataFrame(esp1_rows) if esp1_rows else None
            df_esp2 = pd.DataFrame(esp2_rows) if esp2_rows else None
            df_mega = pd.DataFrame(mega_rows) if mega_rows else None
            df_bev = pd.DataFrame(bev_rows) if bev_rows else None

            names = await run.io_bound(save_outputs, df_cam, df_esp1, df_esp2, base, df_mega, df_bev)
            latest_files.update(names)
            latest_recording['esp1'] = df_esp1
            latest_recording['name'] = os.path.basename(base)
            latest_recording['braked'] = bool(df_esp1 is not None and 'Brake_Enabled' in df_esp1
                                              and df_esp1['Brake_Enabled'].astype(bool).any())
            if df_esp1 is not None:
                btn_use_pattern.enable()

            stamp_q = int(time.time())
            for key, img in result_images.items():
                if f'png_{key}' in names:
                    img.set_source(f"/recordings/{names['png_' + key]}?t={stamp_q}")
            for b in (btn_dl_csv, btn_dl_data, btn_dl_png, btn_dl_pdf):
                b.enable()
            summary = f'Saved: {len(rows)} cam, {len(esp1_rows)} ESP1, {len(esp2_rows)} ESP2 samples'
            ui_timer.set_text(summary)
            ui_results_info.set_text(summary + "  (files are in the 'recordings' folder)")
            tabs.set_value('results')
            if not esp1_rows or not esp2_rows:
                missing = [n for n, r in (('ESP32 #1', esp1_rows), ('ESP32 #2', esp2_rows)) if not r]
                ui.notify(f"No data received from {' and '.join(missing)} during the recording", type='warning')
            else:
                ui.notify('Recording saved', type='positive')
        except Exception as e:
            traceback.print_exc()
            ui.notify(f'Save/plot error: {e}', type='negative')
        finally:
            finishing['busy'] = False

    async def on_record_click():
        if state['is_recording']:
            await finish_recording()
        else:
            begin_recording()

    # ---------- Electric brakes ----------
    async def use_as_pattern():
        global active_pattern
        if state['brake_enabled']:
            ui.notify('Switch the brakes off before changing the pattern.', type='warning')
            return
        df1, name = latest_recording['esp1'], latest_recording['name']
        if df1 is None:
            ui.notify('Record a walk first.', type='warning')
            return
        if latest_recording.get('braked'):
            ui.notify('Note: the brakes were on during this walk, so the pattern is built from braked walking.',
                      type='warning', timeout=6000)
        try:
            pat = await run.io_bound(make_pattern, df1, BRAKE_LIVE_SOURCE)
            active_pattern = await run.io_bound(save_pattern, pat, name)
            ui.notify(f"Brake pattern saved from {name} ({BRAKE_LIVE_SOURCE}, {pat['n']} points) and now active",
                      type='positive')
        except Exception as e:
            traceback.print_exc()
            ui.notify(f'Could not save the pattern: {e}', type='negative')

    def toggle_brakes():
        if state['brake_enabled']:
            brakes_off_local('switched off in the GUI')
            mega_send('E0')
            return
        problem = brake_enable_problems()
        if problem:
            ui.notify(f'Cannot enable the brakes: {problem}', type='warning')
            return
        with brake_lock:
            brake_ctrl.reset()
            state['brake_level'] = 0
            state['brake_pattern_level'] = None
            state['brake_target_deg'] = BRAKE_ANGLE_DEG[0]
            state['brake_enable_t'] = time.time()
            state['brake_enabled'] = True
        mega_send('E1')
        ui.notify('Brakes ENABLED: the brake now follows the pattern', type='positive')

    def home_brakes():
        if state['brake_enabled']:
            ui.notify('Switch the brakes off before homing.', type='warning')
            return
        if not state['mega_connected']:
            ui.notify('Brake controller not connected.', type='warning')
            return
        mega_send('H')
        ui.notify('Homing the brake motors...', type='info')

    def stop_brakes():
        mega_send('X')
        brakes_off_local('STOP pressed')
        ui.notify('Brake motors stopped', type='warning')

    def download_latest(kind):
        name = latest_files.get(kind)
        if name:
            ui.download(f'/recordings/{name}')

    def download_current_png():
        name = latest_files.get('png_' + str(result_tabs.value))
        if name:
            ui.download(f'/recordings/{name}')

    async def tick_recording():
        if not state['is_recording']:
            return
        elapsed = time.time() - state['start_time']
        duration = float(duration_input.value or 0)
        if duration > 0:
            ui_timer.set_text(f'Recording: {elapsed:.1f}s / {duration:.0f}s')
            if elapsed >= duration:
                await finish_recording()
        else:
            ui_timer.set_text(f'Recording: {elapsed:.1f}s')

    def set_esp_status(label, name, key):
        fresh = state[f'{key}_connected'] and (time.time() - state[f'{key}_last']) < 2.0
        if fresh:
            label.set_text(f'{name}: Connected')
            label.classes(replace='text-xs text-green-600')
        elif state[f'{key}_connected']:
            label.set_text(f'{name}: Connected, no data')
            label.classes(replace='text-xs text-amber-600')
        else:
            label.set_text(f'{name}: Disconnected')
            label.classes(replace='text-xs text-red-600')
        return fresh

    async def update_live_metrics():
        if state['camera_connected']:
            diag = state['camera_diag']
            ui_cam_status.set_text(f'Camera: Active ({diag})' if diag else 'Camera: Active')
            ui_cam_status.classes(replace='text-xs text-green-600')
        else:
            err = state['camera_error']
            ui_cam_status.set_text(f'Camera: Connecting... ({err[:60]})' if err else 'Camera: Connecting...')
            ui_cam_status.classes(replace='text-xs text-amber-600')

        lz, rz = state['live_left_z'], state['live_right_z']
        sep, wid = state['live_sep_cm'], state['live_width_cm']
        ui_left_z.set_text(f'{lz:.2f} m' if lz is not None else '--')
        ui_right_z.set_text(f'{rz:.2f} m' if rz is not None else '--')
        ui_sep.set_text(f'{sep:.1f} cm' if sep is not None else '--')
        ui_width.set_text(f'{wid:.1f} cm' if wid is not None else '--')

        if set_esp_status(ui_esp1_status, 'ESP32 #1', 'esp1'):
            d, s = state['live_esp1_dist_cm'], state['live_wheel_speed_cms']
            ui_esp1_dist.set_text(f'{d:.1f} cm' if d is not None else 'Out of range')
            ui_esp1_speed.set_text(f'{s:.1f} cm/s ({s * 0.036:.1f} km/h)')
        else:
            ui_esp1_dist.set_text('--')
            ui_esp1_speed.set_text('--')

        if set_esp_status(ui_esp2_status, 'ESP32 #2', 'esp2'):
            l, r, sp = state['live_esp2_left_cm'], state['live_esp2_right_cm'], state['live_esp2_sep_cm']
            ui_esp2_l.set_text(f'{l:.1f} cm' if l is not None else 'Out of range')
            ui_esp2_r.set_text(f'{r:.1f} cm' if r is not None else 'Out of range')
            ui_esp2_sep.set_text(f'{sp:.1f} cm' if sp is not None else '--')
        else:
            ui_esp2_l.set_text('--')
            ui_esp2_r.set_text('--')
            ui_esp2_sep.set_text('--')

        update_brake_card()

    page_view = {'notice': state['brake_notice'][0], 'enabled': None}

    def update_brake_card():
        st = state['mega_status']
        fresh = state['mega_connected'] and st and time.time() - state['mega_last'] < MEGA_STATUS_STALE_S
        mode_names = {'I': 'idle', 'H': 'homing', 'M': 'moving', 'B': 'brake mode'}
        if not state['mega_connected']:
            ui_mega_status.set_text('Controller: Disconnected')
            ui_mega_status.classes(replace='text-xs text-red-600')
        elif not fresh:
            ui_mega_status.set_text('Controller: Connected, not responding')
            ui_mega_status.classes(replace='text-xs text-amber-600')
        else:
            mode_text = mode_names.get(st['mode'], st['mode'])
            if st.get('rehome'):
                mode_text += ', re-homing'
            ui_mega_status.set_text(f'Controller: Connected ({mode_text})')
            ui_mega_status.classes(replace='text-xs text-green-600')

        if active_pattern is None:
            ui_pattern_info.set_text('Pattern: none saved yet')
        else:
            ui_pattern_info.set_text(f"Pattern: {active_pattern['recording']} ({active_pattern['kind']}, "
                                     f"{active_pattern['n']} pts)")

        if fresh:
            ui_bm1.set_text(f"{st['a1']:.1f}°")
            ui_bm2.set_text(f"{st['a2']:.1f}°")
            ui_btarget.set_text(f"{st['target']:.1f}°")
            homed = st['homed']
            lim = st['limits']
            ui_bhome.set_text(f"Homed: M1 {'yes' if homed & 1 else 'NO'}, M2 {'yes' if homed & 2 else 'NO'}"
                              f"  |  Switch: M1 {'PRESSED' if lim & 1 else 'free'}, M2 {'PRESSED' if lim & 2 else 'free'}")
        else:
            for lbl in (ui_bm1, ui_bm2, ui_btarget):
                lbl.set_text('--')
            ui_bhome.set_text('')

        enabled = state['brake_enabled']
        if enabled:
            lvl = state['brake_level']
            colours = ('text-green-600', 'text-amber-500', 'text-red-600')
            ui_bstate.set_text(f'BRAKES ON: {BRAKE_LEVEL_NAMES[lvl].upper()}')
            ui_bstate.classes(replace=f'text-lg font-bold {colours[lvl]}')
            pl = state['brake_pattern_level']
            ui_bpattern.set_text(BRAKE_LEVEL_NAMES[pl] if pl is not None else '--')
            ui_bnote.set_text(state['brake_note'])
        else:
            ui_bstate.set_text('BRAKES OFF (idle)')
            ui_bstate.classes(replace='text-lg font-bold text-gray-500')
            ui_bpattern.set_text('--')
            ui_bnote.set_text(state['mega_events'][0][1] if state['mega_events'] else '')

        if page_view['enabled'] != enabled:
            page_view['enabled'] = enabled
            btn_brake.set_text('DISABLE BRAKES' if enabled else 'ENABLE BRAKES')
            btn_brake.props(f"color={'grey-8' if enabled else 'green-7'}")
            if enabled:
                btn_bhome.disable()
            else:
                btn_bhome.enable()

        seq, text = state['brake_notice']
        if seq != page_view['notice']:
            page_view['notice'] = seq
            ui.notify(text, type='warning', timeout=6000)

    # ---------- Brake Test tab ----------
    bt = {'busy': False, 'files': {}}

    def begin_brake_test():
        state['bt_esp1_rows'] = []
        state['bt_mega_rows'] = []
        state['bt_event_rows'] = []
        state['bt_count'] = 0

        state['bt_last_level'] = state['brake_level'] if state['brake_enabled'] else 0
        state['bt_start'] = time.time()
        state['bt_active'] = True
        btn_bt.set_text('STOP BRAKE TEST')
        btn_bt.props('color=red-7')
        if state['brake_enabled']:
            ui.notify('Brake test started', type='info')
        else:
            ui.notify('Brake test started, but the brakes are OFF: nothing will be counted. '
                      'Enable them in the Live tab.', type='warning', timeout=6000)

    async def finish_brake_test():
        if bt['busy']:
            return
        bt['busy'] = True
        try:
            state['bt_active'] = False
            duration = time.time() - state['bt_start']
            btn_bt.set_text('START BRAKE TEST')
            btn_bt.props('color=green-7')
            esp1_rows = list(state['bt_esp1_rows'])
            mega_rows = list(state['bt_mega_rows'])
            ev_rows = list(state['bt_event_rows'])
            if not esp1_rows:
                ui_bt_timer.set_text('No ESP32 #1 data recorded')
                ui.notify('No ESP32 #1 data was recorded during the brake test.', type='warning')
                return
            ui_bt_timer.set_text('Analysing and saving...')
            base = os.path.join(OUT_DIR, f"braketest_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
            df1 = pd.DataFrame(esp1_rows)
            dfm = pd.DataFrame(mega_rows) if mega_rows else None
            dfe = pd.DataFrame(ev_rows) if ev_rows else None
            names, summary = await run.io_bound(save_brake_test, df1, dfm, dfe, base, duration)
            bt['files'] = names
            bt_image.set_source(f"/recordings/{names['png']}?t={int(time.time())}")
            for b in (btn_bt_data, btn_bt_png, btn_bt_pdf):
                b.enable()
            show_bt_summary(summary)
            text = f"Saved {os.path.basename(base)}: {summary['Number of brakes']} brakes in {summary['Test duration (s)']:g} s"
            ui_bt_timer.set_text(text)
            ui_bt_info.set_text("(files are in the 'recordings' folder)")
            ui.notify(text, type='positive')
        except Exception as e:
            traceback.print_exc()
            ui.notify(f'Brake test save error: {e}', type='negative')
        finally:
            bt['busy'] = False

    async def on_bt_click():
        if state['bt_active']:
            await finish_brake_test()
        else:
            begin_brake_test()

    def download_bt(kind):
        name = bt['files'].get(kind)
        if name:
            ui.download(f'/recordings/{name}')

    def bt_table_rows(summary=None):
        summary = summary or {}
        return [{'measure': k, 'value': '--' if summary.get(k) is None else str(summary[k])}
                for k in BT_SUMMARY_KEYS]

    def show_bt_summary(summary):
        ui_bt_table.rows = bt_table_rows(summary)
        ui_bt_table.update()

    async def tick_brake_test():
        if not state['bt_active']:
            return
        elapsed = time.time() - state['bt_start']
        duration = float(bt_duration.value or 0)
        limit = f' / {duration:.0f}s' if duration > 0 else ''
        ui_bt_timer.set_text(f"Brake test: {elapsed:.1f}s{limit}  |  brakes so far: {state['bt_count']}")
        st = state['mega_status']
        lvl = BRAKE_LEVEL_NAMES[state['brake_level']].upper() if state['brake_enabled'] else 'OFF'
        angles = f"  |  M1 {st['a1']:.1f}°  M2 {st['a2']:.1f}°" if st else ''
        ui_bt_live.set_text(f'Brake now: {lvl}{angles}')
        if duration > 0 and elapsed >= duration:
            await finish_brake_test()

    ui.page_title('Rollator Multi-Sensor Gait Analysis and adaptive braking')

    with ui.header().classes('bg-blue-900 text-white px-4 py-2'):
        ui.label('Rollator with walking gait analysis & adaptive braking').classes('text-xl font-bold')

    with ui.tabs().classes('w-full') as tabs:
        ui.tab('live', label='Live', icon='videocam')
        ui.tab('results', label='Results', icon='insights')
        ui.tab('braketest', label='Brake Test', icon='speed')

    with ui.tab_panels(tabs, value='live').classes('w-full bg-transparent'):

        with ui.tab_panel('live').classes('p-2'):
            with ui.row().classes('w-full gap-3 justify-center items-start'):

                with ui.column().classes('p-2 bg-white rounded-lg shadow-md gap-1'):
                    ui.label('Live View').classes('text-sm font-bold text-gray-800')
                    ui.element('img').props('src=/video').style(
                        'width: min(640px, 38vw, calc((100vh - 190px) * 1.333)); aspect-ratio: 4 / 3; '
                        'object-fit: contain; border-radius: 6px; background: #111;')

                with ui.column().classes('w-64 gap-2'):
                    with ui.column().classes('w-full p-3 bg-white rounded-lg shadow-md gap-1'):
                        ui.label('RealSense Foot Tracking').classes('text-sm font-bold text-gray-800')
                        ui_cam_status = ui.label('Camera: Checking...').classes('text-xs italic')
                        with ui.grid(columns=2).classes('w-full gap-x-2 gap-y-1'):
                            with ui.column().classes('gap-0'):
                                ui.label('Left Z').classes('text-xs text-gray-500')
                                ui_left_z = ui.label('--').classes('text-lg font-mono text-blue-600')
                            with ui.column().classes('gap-0'):
                                ui.label('Right Z').classes('text-xs text-gray-500')
                                ui_right_z = ui.label('--').classes('text-lg font-mono text-orange-600')
                            with ui.column().classes('gap-0'):
                                ui.label('Step Sep').classes('text-xs text-gray-500')
                                ui_sep = ui.label('--').classes('text-lg font-mono text-green-600')
                            with ui.column().classes('gap-0'):
                                ui.label('Step Width').classes('text-xs text-gray-500')
                                ui_width = ui.label('--').classes('text-lg font-mono text-purple-600')

                    with ui.column().classes('w-full p-3 bg-gray-50 rounded-lg shadow-md gap-2'):
                        ui.label('Recording').classes('text-sm font-bold text-gray-800')
                        duration_input = ui.number('Auto-stop (s, 0 = manual)', value=DEFAULT_DURATION_S,
                                                   min=0, max=600, step=1).props('dense').classes('w-full')
                        btn_record = ui.button('RECORD GAIT', on_click=on_record_click) \
                            .classes('w-full text-white font-bold shadow').props('color=red-7')
                        ui_timer = ui.label('Idle - Ready').classes('w-full text-center font-mono text-xs text-gray-500')

                with ui.column().classes('w-64 gap-2'):
                    with ui.column().classes('w-full p-3 bg-white rounded-lg shadow-md gap-1'):
                        ui.label('ESP32 #1 (Speed & distance)').classes('text-sm font-bold text-gray-800')
                        ui_esp1_status = ui.label('ESP32 #1: Checking...').classes('text-xs italic')
                        with ui.column().classes('gap-0'):
                            ui.label('Frame ToF Distance').classes('text-xs text-gray-500')
                            ui_esp1_dist = ui.label('--').classes('text-lg font-mono text-blue-700')
                        with ui.column().classes('gap-0'):
                            ui.label('Walking Speed').classes('text-xs text-gray-500')
                            ui_esp1_speed = ui.label('--').classes('text-sm font-mono text-blue-700')

                    with ui.column().classes('w-full p-3 bg-white rounded-lg shadow-md gap-1'):
                        ui.label('ESP32 #2 (ToF walking gait)').classes('text-sm font-bold text-gray-800')
                        ui_esp2_status = ui.label('ESP32 #2: Checking...').classes('text-xs italic')
                        with ui.grid(columns=2).classes('w-full gap-x-2 gap-y-1'):
                            with ui.column().classes('gap-0'):
                                ui.label('Left Leg').classes('text-xs text-gray-500')
                                ui_esp2_l = ui.label('--').classes('text-sm font-mono text-blue-600')
                            with ui.column().classes('gap-0'):
                                ui.label('Right Leg').classes('text-xs text-gray-500')
                                ui_esp2_r = ui.label('--').classes('text-sm font-mono text-orange-600')
                            with ui.column().classes('gap-0'):
                                ui.label('Step Separation').classes('text-xs text-gray-500')
                                ui_esp2_sep = ui.label('--').classes('text-sm font-mono text-green-600')

                with ui.column().classes('w-64 gap-2'):
                    with ui.column().classes('w-full p-3 bg-white rounded-lg shadow-md gap-1'):
                        ui.label('Electric Brakes (Mega)').classes('text-sm font-bold text-gray-800')
                        ui_mega_status = ui.label('Controller: Checking...').classes('text-xs italic')
                        ui_pattern_info = ui.label('Pattern: --').classes('text-xs text-gray-500')
                        ui_bstate = ui.label('BRAKES OFF (idle)').classes('text-lg font-bold text-gray-500')
                        ui_bnote = ui.label('').classes('text-xs text-gray-600')
                        with ui.grid(columns=2).classes('w-full gap-x-2 gap-y-1'):
                            with ui.column().classes('gap-0'):
                                ui.label('Brake M1').classes('text-xs text-gray-500')
                                ui_bm1 = ui.label('--').classes('text-lg font-mono text-blue-600')
                            with ui.column().classes('gap-0'):
                                ui.label('Brake M2').classes('text-xs text-gray-500')
                                ui_bm2 = ui.label('--').classes('text-lg font-mono text-orange-600')
                            with ui.column().classes('gap-0'):
                                ui.label('Target').classes('text-xs text-gray-500')
                                ui_btarget = ui.label('--').classes('text-sm font-mono text-gray-700')
                            with ui.column().classes('gap-0'):
                                ui.label('Pattern says').classes('text-xs text-gray-500')
                                ui_bpattern = ui.label('--').classes('text-sm font-mono text-purple-600')
                        ui_bhome = ui.label('').classes('text-xs text-gray-500')
                        btn_brake = ui.button('ENABLE BRAKES', on_click=toggle_brakes) \
                            .classes('w-full text-white font-bold shadow').props('color=green-7')
                        with ui.row().classes('w-full gap-2 no-wrap'):
                            btn_bhome = ui.button('HOME', on_click=home_brakes).props('dense').classes('grow')
                            ui.button('STOP', on_click=stop_brakes).props('dense color=red-7').classes('grow')

        with ui.tab_panel('results').classes('p-2'):
            with ui.column().classes('w-full items-center gap-1'):
                with ui.row().classes('w-full justify-center items-center gap-2'):
                    btn_dl_data = ui.button('Excel data', on_click=lambda: download_latest('data')).props('dense size=sm')
                    btn_dl_csv = ui.button('Camera CSV', on_click=lambda: download_latest('csv')).props('dense size=sm')
                    btn_dl_png = ui.button('This plot (PNG)', on_click=download_current_png).props('dense size=sm')
                    btn_dl_pdf = ui.button('All plots (PDF)', on_click=lambda: download_latest('pdf')).props('dense size=sm')
                    btn_use_pattern = ui.button('Use as brake pattern', on_click=use_as_pattern) \
                        .props('dense size=sm color=green-7')
                    for b in (btn_dl_csv, btn_dl_data, btn_dl_png, btn_dl_pdf):
                        b.disable()
                    if latest_recording['esp1'] is None:
                        btn_use_pattern.disable()
                    ui_results_info = ui.label('No recording yet').classes('text-xs text-gray-500')

                with ui.tabs().props('dense').classes('w-full') as result_tabs:
                    ui.tab('camera', label='Camera (RealSense)')
                    ui.tab('tof', label='ToF sensors (ESP32)')
                    ui.tab('compare', label='Camera vs ToF')
                    ui.tab('brake', label='Brake pattern')

                with ui.tab_panels(result_tabs, value='camera').classes('w-full bg-transparent'):
                    for key in ('camera', 'tof', 'compare', 'brake'):
                        with ui.tab_panel(key).classes('p-0'):
                            result_images[key] = ui.image(PLACEHOLDER_IMAGE).props('fit=contain') \
                                .classes('rounded border border-gray-200') \
                                .style('width: 100%; max-width: 1400px; height: calc(100vh - 250px);')

        with ui.tab_panel('braketest').classes('p-2'):
            with ui.column().classes('w-full items-center gap-2'):
                with ui.row().classes('w-full justify-center items-center gap-3'):
                    bt_duration = ui.number('Auto-stop (s, 0 = manual)', value=0, min=0, max=1800, step=1) \
                        .props('dense').classes('w-48')
                    btn_bt = ui.button('START BRAKE TEST', on_click=on_bt_click) \
                        .classes('text-white font-bold shadow').props('color=green-7')
                    ui_bt_timer = ui.label('Idle - press START, walk, then STOP').classes('font-mono text-sm text-gray-600')
                ui_bt_live = ui.label('').classes('font-mono text-sm text-gray-700')
                with ui.row().classes('w-full justify-center items-center gap-2'):
                    btn_bt_data = ui.button('Excel data', on_click=lambda: download_bt('data')).props('dense size=sm')
                    btn_bt_png = ui.button('Plot (PNG)', on_click=lambda: download_bt('png')).props('dense size=sm')
                    btn_bt_pdf = ui.button('Plot (PDF)', on_click=lambda: download_bt('pdf')).props('dense size=sm')
                    for b in (btn_bt_data, btn_bt_png, btn_bt_pdf):
                        b.disable()
                    ui_bt_info = ui.label('').classes('text-xs text-gray-500')
                with ui.row().classes('w-full no-wrap items-start gap-3'):
                    bt_image = ui.image(BT_PLACEHOLDER).props('fit=contain') \
                        .classes('rounded border border-gray-200 bg-white') \
                        .style('flex: 1 1 auto; min-width: 0; height: calc(100vh - 250px);')
                    with ui.column().classes('gap-1').style('flex: 0 0 340px;'):
                        ui.label('Brake test summary').classes('text-sm font-bold text-gray-800')
                        ui_bt_table = ui.table(
                            columns=[{'name': 'measure', 'label': 'Measure', 'field': 'measure', 'align': 'left'},
                                     {'name': 'value', 'label': 'Value', 'field': 'value', 'align': 'right'}],
                            rows=bt_table_rows(), row_key='measure',
                        ).props('dense flat bordered hide-bottom').classes('w-full')

    ui.timer(0.1, update_live_metrics)
    ui.timer(0.2, tick_recording)
    ui.timer(0.2, tick_brake_test)


if __name__ in {'__main__', '__mp_main__'}:
    ui.run(title='Rollator Multi-Sensor GUI', port=8080, host='0.0.0.0', reload=False)