# ================================================================
# SISTEM DETEKSI KANTUK REAL-TIME — PAPER 2
# Metode  : MediaPipe FaceLandmarker + EAR + MAR + Head Pose
#           + Adaptive Threshold + Drowsiness Score
# Library : MediaPipe 0.10+, OpenCV, NumPy, SciPy
# Versi   : FINAL + HEAD POSE
#
# CARA PAKAI:
# 1. Download model:
#    https://storage.googleapis.com/mediapipe-models/
#    face_landmarker/face_landmarker/float16/1/face_landmarker.task
# 2. Simpan 'face_landmarker.task' di folder yang sama
# 3. pip install mediapipe opencv-python scipy numpy
# 4. python deteksi_kantuk_v2.py
# ================================================================

import cv2
import numpy as np
import mediapipe as mp
from scipy.spatial import distance as dist
import time
import sys
import os

# ================================================================
# MEDIAPIPE TASKS API
# ================================================================

BaseOptions           = mp.tasks.BaseOptions
FaceLandmarker        = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode     = mp.tasks.vision.RunningMode

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    'face_landmarker.task'
)

if not os.path.exists(MODEL_PATH):
    print("=" * 60)
    print("[ERROR] File model tidak ditemukan!")
    print(f"        Path: {MODEL_PATH}")
    print()
    print("[INFO]  Download dari:")
    print("        https://storage.googleapis.com/mediapipe-models/"
          "face_landmarker/face_landmarker/float16/1/"
          "face_landmarker.task")
    print()
    print("[INFO]  Simpan sebagai 'face_landmarker.task'")
    print(f"        di: {os.path.dirname(os.path.abspath(__file__))}")
    print("=" * 60)
    sys.exit(1)

# ================================================================
# INDEKS LANDMARK MEDIAPIPE (478 titik)
# ================================================================

# EAR — 6 titik per mata
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

# MAR — 6 titik mulut
MOUTH = [61, 291, 39, 181, 0, 17]

# Head Pose — 6 titik wajah untuk solvePnP
HP_NOSE        = 1
HP_CHIN        = 152
HP_LEFT_EYE    = 263
HP_RIGHT_EYE   = 33
HP_LEFT_MOUTH  = 287
HP_RIGHT_MOUTH = 57

HEAD_POSE_IDX  = [
    HP_NOSE, HP_CHIN,
    HP_LEFT_EYE, HP_RIGHT_EYE,
    HP_LEFT_MOUTH, HP_RIGHT_MOUTH
]

# Titik 3D model wajah generik (dalam mm)
FACE_3D_MODEL = np.array([
    (0.0,     0.0,    0.0  ),  # Ujung hidung
    (0.0,   -330.0, -65.0  ),  # Dagu
    (-225.0,  170.0, -135.0),  # Sudut mata kiri
    (225.0,   170.0, -135.0),  # Sudut mata kanan
    (-150.0, -150.0, -125.0),  # Sudut mulut kiri
    (150.0,  -150.0, -125.0),  # Sudut mulut kanan
], dtype=np.float64)

# ================================================================
# PARAMETER SISTEM
# ================================================================

# EAR
EAR_CONSEC_FRAMES    = 30
EAR_SMOOTH_FRAMES    = 5
EAR_HYSTERESIS       = 0.02

# MAR
MAR_THRESHOLD_DEFAULT = 0.65
MAR_CONSEC_FRAMES     = 25
MAR_SMOOTH_FRAMES     = 5
MAR_HYSTERESIS        = 0.05

# Head Pose — threshold sudut menunduk (derajat)
PITCH_THRESHOLD       = 22.0   # Kepala menunduk > 22° = indikasi kantuk
PITCH_CONSEC_FRAMES   = 45     # Frame berturut sebelum alert head pose
PITCH_HYSTERESIS      = 5.0    # Derajat histeresis

# Kalibrasi
CALIB_DURATION        = 5
CALIB_MARGIN          = 0.80
CALIB_MIN_SAMPLES     = 20

# Dynamic threshold
THRESHOLD_STEP        = 0.01
EAR_THRESH_MAX        = 0.50
EAR_THRESH_MIN        = 0.05
MAR_THRESH_MAX        = 1.00
MAR_THRESH_MIN        = 0.30

# Drowsiness Score — bobot per indikator
W_EAR   = 0.50   # Bobot EAR
W_MAR   = 0.20   # Bobot MAR
W_PITCH = 0.30   # Bobot Head Pose

SCORE_ALERT = 0.70
SCORE_WARN  = 0.40

# ================================================================
# INISIALISASI FACE LANDMARKER
# ================================================================

_options = FaceLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionRunningMode.IMAGE,
    num_faces=1,
    min_face_detection_confidence=0.6,
    min_face_presence_confidence=0.6,
    min_tracking_confidence=0.6,
    output_face_blendshapes=False,
    output_facial_transformation_matrixes=False
)

landmarker = FaceLandmarker.create_from_options(_options)

# ================================================================
# FUNGSI KALKULASI EAR
# ================================================================

def calculate_ear(landmarks, indices, w, h):
    pts = [np.array([landmarks[i].x * w,
                     landmarks[i].y * h]) for i in indices]
    p1, p2, p3, p4, p5, p6 = pts
    v1 = dist.euclidean(p2, p6)
    v2 = dist.euclidean(p3, p5)
    hz = dist.euclidean(p1, p4)
    if hz < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * hz))

# ================================================================
# FUNGSI KALKULASI MAR
# ================================================================

def calculate_mar(landmarks, indices, w, h):
    pts = [np.array([landmarks[i].x * w,
                     landmarks[i].y * h]) for i in indices]
    p1, p2, p3, p4, p5, p6 = pts
    v1 = dist.euclidean(p3, p6)
    v2 = dist.euclidean(p4, p5)
    hz = dist.euclidean(p1, p2)
    if hz < 1e-6:
        return 0.0
    return float((v1 + v2) / (2.0 * hz))

# ================================================================
# FUNGSI KALKULASI HEAD POSE
# Menggunakan solvePnP untuk estimasi orientasi kepala
# Return: pitch (menunduk+/mendongak-), yaw (kiri/kanan), roll
# ================================================================

def calculate_head_pose(landmarks, w, h):
    """
    Estimasi orientasi kepala menggunakan OpenCV solvePnP.

    Return:
        pitch (float) — positif = menunduk, negatif = mendongak
        yaw   (float) — positif = kanan,    negatif = kiri
        roll  (float) — positif = miring kanan
        success (bool)
    """
    # Ambil koordinat 2D dari 6 titik landmark
    img_points = np.array([
        [landmarks[HP_NOSE].x       * w, landmarks[HP_NOSE].y       * h],
        [landmarks[HP_CHIN].x       * w, landmarks[HP_CHIN].y       * h],
        [landmarks[HP_LEFT_EYE].x   * w, landmarks[HP_LEFT_EYE].y   * h],
        [landmarks[HP_RIGHT_EYE].x  * w, landmarks[HP_RIGHT_EYE].y  * h],
        [landmarks[HP_LEFT_MOUTH].x * w, landmarks[HP_LEFT_MOUTH].y * h],
        [landmarks[HP_RIGHT_MOUTH].x* w, landmarks[HP_RIGHT_MOUTH].y* h],
    ], dtype=np.float64)

    # Camera matrix — estimasi dari resolusi frame
    focal  = w
    cam_mat = np.array([
        [focal, 0,     w / 2],
        [0,     focal, h / 2],
        [0,     0,     1    ]
    ], dtype=np.float64)

    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, tvec = cv2.solvePnP(
        FACE_3D_MODEL,
        img_points,
        cam_mat,
        dist_coeffs,
        flags=cv2.SOLVEPNP_ITERATIVE
    )

    if not success:
        return 0.0, 0.0, 0.0, False

    # Konversi rotation vector → rotation matrix
    rmat, _ = cv2.Rodrigues(rvec)

    # Ekstrak euler angles
    proj_mat = np.hstack((rmat, tvec))
    _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj_mat)

    pitch = float(euler[0][0])
    yaw   = float(euler[1][0])
    roll  = float(euler[2][0])

    # Normalisasi ke range [-180, 180]
    pitch = pitch - 360 if pitch > 180 else pitch
    yaw   = yaw   - 360 if yaw   > 180 else yaw
    roll  = roll  - 360 if roll  > 180 else roll

    return pitch, yaw, roll, True

# ================================================================
# FUNGSI GAMBAR GARIS ARAH KEPALA (Head Pose Axis)
# ================================================================

def draw_head_pose_axis(frame, landmarks, w, h,
                        pitch, yaw, roll):
    """
    Gambar tiga garis sumbu X/Y/Z pada wajah untuk
    visualisasi orientasi kepala.
    """
    nose = landmarks[HP_NOSE]
    nx   = int(nose.x * w)
    ny   = int(nose.y * h)

    # Panjang garis
    length = 80

    # Konversi euler ke radian
    p = np.radians(pitch)
    y = np.radians(yaw)
    r = np.radians(roll)

    # Hitung titik ujung sumbu
    # X — merah (roll / kiri-kanan)
    x_end = (
        int(nx + length * np.cos(y) * np.cos(r)),
        int(ny + length * np.sin(r))
    )
    # Y — hijau (pitch / atas-bawah)
    y_end = (
        int(nx - length * np.sin(r)),
        int(ny + length * np.cos(p) * np.cos(r))
    )
    # Z — biru (yaw / depan-belakang)
    z_end = (
        int(nx + length * np.sin(y)),
        int(ny - length * np.sin(p))
    )

    cv2.arrowedLine(frame, (nx, ny), x_end, (0, 0, 255),   2,
                    tipLength=0.2)
    cv2.arrowedLine(frame, (nx, ny), y_end, (0, 255, 0),   2,
                    tipLength=0.2)
    cv2.arrowedLine(frame, (nx, ny), z_end, (255, 100, 0), 2,
                    tipLength=0.2)

# ================================================================
# FUNGSI AMBIL LANDMARK
# ================================================================

def get_landmarks(frame_bgr):
    rgb    = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = landmarker.detect(mp_img)
    if not result.face_landmarks:
        return None
    return result.face_landmarks[0]

# ================================================================
# FUNGSI KALIBRASI ADAPTIVE THRESHOLD
# ================================================================

def run_calibration(cap):
    print("\n" + "=" * 60)
    print("  KALIBRASI ADAPTIVE THRESHOLD")
    print(f"  Buka mata normal, tatap kamera {CALIB_DURATION} detik")
    print("  Tekan 'S' untuk skip → default 0.25")
    print("=" * 60)

    ear_samples = []
    start_time  = time.time()
    default_thr = 0.25

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame     = cv2.flip(frame, 1)
        h, w      = frame.shape[:2]
        elapsed   = time.time() - start_time
        remaining = max(0.0, CALIB_DURATION - elapsed)

        landmarks = get_landmarks(frame)
        ear_now   = 0.0

        if landmarks:
            ear_l   = calculate_ear(landmarks, LEFT_EYE, w, h)
            ear_r   = calculate_ear(landmarks, RIGHT_EYE, w, h)
            ear_now = (ear_l + ear_r) / 2.0
            if 0.15 < ear_now < 0.60:
                ear_samples.append(ear_now)

            for idx in LEFT_EYE + RIGHT_EYE:
                lm = landmarks[idx]
                cv2.circle(frame,
                           (int(lm.x * w), int(lm.y * h)),
                           2, (0, 255, 255), -1)

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 90), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)

        cv2.putText(frame, "KALIBRASI — Buka mata normal",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX,
                    0.70, (0, 220, 220), 2)

        cv2.putText(frame,
                    f"Sisa: {remaining:.1f}s  |  "
                    f"Sampel: {len(ear_samples)}  |  "
                    f"EAR: {ear_now:.3f}",
                    (10, 52), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (200, 200, 200), 1)

        prog = min(int((elapsed / CALIB_DURATION) * (w - 20)), w - 20)
        cv2.rectangle(frame, (10, 62), (w - 10, 78), (40, 40, 40), -1)
        cv2.rectangle(frame, (10, 62), (10 + prog, 78),
                      (0, 200, 100), -1)

        s_txt = "Wajah terdeteksi" if landmarks \
                else "Posisikan wajah ke kamera"
        s_col = (0, 200, 0) if landmarks else (0, 80, 255)
        cv2.putText(frame, s_txt,
                    (10, h - 15), cv2.FONT_HERSHEY_SIMPLEX,
                    0.50, s_col, 1)

        cv2.imshow("Kalibrasi — Deteksi Kantuk v2.0", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in [ord('s'), ord('S')]:
            print(f"[KALIBRASI] Di-skip → default {default_thr}")
            return default_thr

        if elapsed >= CALIB_DURATION:
            break

    cv2.destroyWindow("Kalibrasi — Deteksi Kantuk v2.0")

    if len(ear_samples) < CALIB_MIN_SAMPLES:
        print(f"[KALIBRASI] Sampel kurang ({len(ear_samples)}) "
              f"→ default {default_thr}")
        return default_thr

    ear_mean = float(np.mean(ear_samples))
    ear_thr  = round(ear_mean * CALIB_MARGIN, 3)
    ear_thr  = max(EAR_THRESH_MIN, min(ear_thr, EAR_THRESH_MAX))

    print(f"[KALIBRASI] Sampel       : {len(ear_samples)}")
    print(f"[KALIBRASI] EAR rata-rata: {ear_mean:.3f}")
    print(f"[KALIBRASI] Threshold    : {ear_thr:.3f}")
    return ear_thr

# ================================================================
# FUNGSI AUDIO ALERT
# ================================================================

def play_alert(freq=1000, dur=400):
    try:
        import winsound
        winsound.Beep(int(freq), int(dur))
    except Exception:
        print('\a', end='', flush=True)

# ================================================================
# FUNGSI GAMBAR LANDMARK
# ================================================================

def draw_landmarks(frame, landmarks, w, h,
                   alert_drowsy, alert_yawn, alert_pose):
    eye_c   = (0, 0, 255) if alert_drowsy else (0, 255, 255)
    mouth_c = (0, 0, 255) if alert_yawn   else (255, 100, 0)
    pose_c  = (0, 0, 255) if alert_pose   else (180, 180, 180)

    for idx in LEFT_EYE + RIGHT_EYE:
        lm = landmarks[idx]
        cv2.circle(frame,
                   (int(lm.x * w), int(lm.y * h)),
                   2, eye_c, -1)

    for idx in MOUTH:
        lm = landmarks[idx]
        cv2.circle(frame,
                   (int(lm.x * w), int(lm.y * h)),
                   2, mouth_c, -1)

    for idx in HEAD_POSE_IDX:
        lm = landmarks[idx]
        cv2.circle(frame,
                   (int(lm.x * w), int(lm.y * h)),
                   3, pose_c, -1)

# ================================================================
# FUNGSI GAMBAR UI
# ================================================================

def draw_ui(frame, ear, mar, pitch, yaw, roll,
            eyes_detected, pose_ok,
            ctr_ear, ctr_mar, ctr_pose,
            fps, drowsy_total, yawn_total, pose_total,
            alert_drowsy, alert_yawn, alert_pose,
            ear_thr, mar_thr,
            subject_mode, d_score, ear_calib):

    h, w = frame.shape[:2]

    # Panel info
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (360, 265), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Warna per indikator
    if not eyes_detected:
        ear_c = mar_c = pose_c = (100, 100, 100)
    else:
        ear_c  = (0, 200, 0) if ear   >= ear_thr          else (0, 80, 255)
        mar_c  = (0, 80, 255) if mar  >= mar_thr           else (0, 200, 0)
        pose_c = (0, 80, 255) if pitch > PITCH_THRESHOLD   else (0, 200, 0)

    d_c = (0, 0, 255)   if d_score >= SCORE_ALERT else \
          (0, 165, 255) if d_score >= SCORE_WARN  else \
          (0, 200, 0)

    # ── Info teks ────────────────────────────────────────────
    ear_t  = f"{ear:.3f}"  if eyes_detected else "--"
    mar_t  = f"{mar:.3f}"  if eyes_detected else "--"
    pit_t  = f"{pitch:+.1f}°" if pose_ok    else "--"
    yaw_t  = f"{yaw:+.1f}°"   if pose_ok    else "--"
    roll_t = f"{roll:+.1f}°"  if pose_ok    else "--"

    cv2.putText(frame,
                f"EAR   : {ear_t}  (thr {ear_thr:.3f})",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.53, ear_c, 1)

    cv2.putText(frame,
                f"MAR   : {mar_t}  (thr {mar_thr:.2f})",
                (10, 42), cv2.FONT_HERSHEY_SIMPLEX,
                0.53, mar_c, 1)

    cv2.putText(frame,
                f"Pitch : {pit_t}  "
                f"(thr >{PITCH_THRESHOLD:.0f}°)  "
                f"Yaw:{yaw_t}  Roll:{roll_t}",
                (10, 62), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, pose_c, 1)

    cv2.putText(frame,
                f"Score : {d_score:.2f}  "
                f"(EAR×{W_EAR} MAR×{W_MAR} Pose×{W_PITCH})",
                (10, 82), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, d_c, 1)

    # ── Progress bar EAR ─────────────────────────────────────
    fill_e = min(int((ctr_ear  / EAR_CONSEC_FRAMES)   * 155), 155)
    cv2.rectangle(frame, (10, 92),  (165, 103), (40, 40, 40), -1)
    if fill_e > 0:
        cv2.rectangle(frame, (10, 92), (10 + fill_e, 103),
                      (0, 0, 220) if alert_drowsy else (0, 170, 70), -1)
    cv2.putText(frame, f"Kantuk:{ctr_ear}/{EAR_CONSEC_FRAMES}",
                (170, 102), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (200, 200, 200), 1)

    # ── Progress bar MAR ─────────────────────────────────────
    fill_m = min(int((ctr_mar  / MAR_CONSEC_FRAMES)   * 155), 155)
    cv2.rectangle(frame, (10, 108), (165, 119), (40, 40, 40), -1)
    if fill_m > 0:
        cv2.rectangle(frame, (10, 108), (10 + fill_m, 119),
                      (0, 0, 220) if alert_yawn else (180, 100, 0), -1)
    cv2.putText(frame, f"Menguap:{ctr_mar}/{MAR_CONSEC_FRAMES}",
                (170, 118), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (200, 200, 200), 1)

    # ── Progress bar Head Pose ───────────────────────────────
    fill_p = min(int((ctr_pose / PITCH_CONSEC_FRAMES) * 155), 155)
    cv2.rectangle(frame, (10, 124), (165, 135), (40, 40, 40), -1)
    if fill_p > 0:
        cv2.rectangle(frame, (10, 124), (10 + fill_p, 135),
                      (0, 0, 220) if alert_pose else (100, 0, 180), -1)
    cv2.putText(frame, f"Menunduk:{ctr_pose}/{PITCH_CONSEC_FRAMES}",
                (170, 134), cv2.FONT_HERSHEY_SIMPLEX,
                0.38, (200, 200, 200), 1)

    # ── Info lain ────────────────────────────────────────────
    cv2.putText(frame, f"FPS   : {fps}",
                (10, 152), cv2.FONT_HERSHEY_SIMPLEX,
                0.53, (200, 200, 200), 1)

    cv2.putText(frame,
                f"Kantuk:{drowsy_total}x  "
                f"Menguap:{yawn_total}x  "
                f"Menunduk:{pose_total}x",
                (10, 172), cv2.FONT_HERSHEY_SIMPLEX,
                0.48, (200, 200, 200), 1)

    cv2.putText(frame,
                f"Kalib : EAR_open ≈ {ear_calib:.3f}",
                (10, 192), cv2.FONT_HERSHEY_SIMPLEX,
                0.46, (140, 140, 140), 1)

    mode_c = (0, 180, 255) if subject_mode == "MATA SIPIT" \
             else (180, 180, 180)
    cv2.putText(frame, f"Mode  : {subject_mode}",
                (10, 212), cv2.FONT_HERSHEY_SIMPLEX,
                0.53, mode_c, 1)

    # ── Status utama ─────────────────────────────────────────
    alerts = []
    if alert_drowsy: alerts.append("KANTUK")
    if alert_yawn:   alerts.append("MENGUAP")
    if alert_pose:   alerts.append("MENUNDUK")

    if not eyes_detected:
        s_txt = "Wajah tidak terdeteksi"
        s_col = (80, 80, 80)
    elif alerts:
        s_txt = "!! " + " + ".join(alerts) + " !!"
        s_col = (0, 0, 255)
    else:
        s_txt = "Status : Normal"
        s_col = (0, 220, 0)

    cv2.putText(frame, s_txt,
                (10, 245), cv2.FONT_HERSHEY_SIMPLEX,
                0.62, s_col, 2)

    # ── Alert besar di tengah layar ───────────────────────────
    if alerts:
        label = "!! " + " + ".join(alerts) + " !!"
        a_ov  = frame.copy()
        cv2.rectangle(a_ov, (0, h - 110), (w, h),
                      (0, 0, 160), -1)
        cv2.addWeighted(a_ov, 0.45, frame, 0.55, 0, frame)

        ts   = cv2.getTextSize(label,
                               cv2.FONT_HERSHEY_SIMPLEX,
                               0.9, 3)[0]
        tx   = (w - ts[0]) // 2
        cv2.putText(frame, label, (tx + 2, h - 60),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 0), 5)
        cv2.putText(frame, label, (tx, h - 62),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 3)

        sub  = "Silakan istirahat!"
        ss   = cv2.getTextSize(sub,
                               cv2.FONT_HERSHEY_SIMPLEX,
                               0.7, 2)[0]
        sx   = (w - ss[0]) // 2
        cv2.putText(frame, sub, (sx + 1, h - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3)
        cv2.putText(frame, sub, (sx, h - 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (255, 255, 255), 2)

    # ── Panduan keyboard ─────────────────────────────────────
    guide = [
        "+/- : EAR threshold",
        "]/[ : MAR threshold",
        "p/o : Pitch threshold",
        "m   : Ganti mode",
        "c   : Kalibrasi ulang",
        "r   : Reset counter",
        "q   : Keluar"
    ]
    for i, ln in enumerate(guide):
        cv2.putText(frame, ln,
                    (w - 200, h - 130 + (i * 19)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.37, (130, 130, 130), 1)

    return frame

# ================================================================
# FUNGSI UTAMA
# ================================================================

def run():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("[ERROR] Kamera tidak dapat dibuka.")
        sys.exit(1)

    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    cap.set(cv2.CAP_PROP_FPS, 30)

    # Kalibrasi
    ear_thr   = run_calibration(cap)
    ear_calib = ear_thr / CALIB_MARGIN
    mar_thr   = MAR_THRESHOLD_DEFAULT
    pitch_thr = PITCH_THRESHOLD

    # State
    ctr_ear      = 0
    ctr_mar      = 0
    ctr_pose     = 0
    drowsy_total = 0
    yawn_total   = 0
    pose_total   = 0
    alert_drowsy = False
    alert_yawn   = False
    alert_pose   = False
    subject_mode = "MATA NORMAL"
    session_log  = []
    ear_buf      = []
    mar_buf      = []
    pitch_buf    = []

    fps_ctr   = 0
    fps_start = time.time()
    fps_disp  = 0

    print("\n" + "=" * 60)
    print("  DETEKSI KANTUK v2.0 — EAR + MAR + HEAD POSE")
    print("=" * 60)
    print(f"  EAR Threshold   : {ear_thr:.3f}")
    print(f"  MAR Threshold   : {mar_thr:.2f}")
    print(f"  Pitch Threshold : >{pitch_thr:.1f}°")
    print(f"  Bobot Score     : EAR×{W_EAR} MAR×{W_MAR} Pose×{W_PITCH}")
    print("-" * 60)
    print("  +/-  EAR thr    ]/[ MAR thr    p/o Pitch thr")
    print("  m    Mode       c   Kalibrasi  r   Reset")
    print("  q    Keluar")
    print("=" * 60)

    while True:
        ret, frame = cap.read()
        if not ret:
            print("[ERROR] Gagal baca frame.")
            break

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        fps_ctr += 1
        if time.time() - fps_start >= 1.0:
            fps_disp  = fps_ctr
            fps_ctr   = 0
            fps_start = time.time()

        # ── Deteksi landmark ─────────────────────────────────
        landmarks     = get_landmarks(frame)
        eyes_detected = landmarks is not None
        ear   = 0.0
        mar   = 0.0
        pitch = 0.0
        yaw   = 0.0
        roll  = 0.0
        pose_ok  = False
        d_score  = 0.0

        if landmarks:
            # EAR
            ear_l   = calculate_ear(landmarks, LEFT_EYE,  w, h)
            ear_r   = calculate_ear(landmarks, RIGHT_EYE, w, h)
            ear_raw = (ear_l + ear_r) / 2.0

            # MAR
            mar_raw = calculate_mar(landmarks, MOUTH, w, h)

            # Head Pose
            pitch_raw, yaw_raw, roll_raw, pose_ok = \
                calculate_head_pose(landmarks, w, h)

            # Smoothing
            ear_buf.append(ear_raw)
            mar_buf.append(mar_raw)
            pitch_buf.append(pitch_raw)

            if len(ear_buf)   > EAR_SMOOTH_FRAMES:  ear_buf.pop(0)
            if len(mar_buf)   > MAR_SMOOTH_FRAMES:  mar_buf.pop(0)
            if len(pitch_buf) > EAR_SMOOTH_FRAMES:  pitch_buf.pop(0)

            ear   = float(np.mean(ear_buf))
            mar   = float(np.mean(mar_buf))
            pitch = float(np.mean(pitch_buf))
            yaw   = yaw_raw
            roll  = roll_raw

            # Drowsiness Score — 3 indikator
            ear_norm   = max(0.0, 1.0 - (ear / ear_thr)) \
                         if ear_thr > 0 else 0.0
            mar_norm   = min(mar / MAR_THRESHOLD_DEFAULT, 1.0)
            pitch_norm = min(
                max(0.0, (pitch - pitch_thr) / pitch_thr), 1.0
            ) if pitch > pitch_thr else 0.0

            d_score = round(
                W_EAR * ear_norm +
                W_MAR * mar_norm +
                W_PITCH * pitch_norm, 3
            )

            # ── Logika EAR ───────────────────────────────────
            if ear < ear_thr:
                ctr_ear += 1
                if ctr_ear >= EAR_CONSEC_FRAMES:
                    alert_drowsy = True
                    if ctr_ear == EAR_CONSEC_FRAMES:
                        drowsy_total += 1
                        play_alert(1000, 400)
                        session_log.append({
                            "waktu"   : time.strftime("%H:%M:%S"),
                            "mode"    : subject_mode,
                            "thr_ear" : round(ear_thr, 3),
                            "thr_mar" : round(mar_thr, 2),
                            "thr_pit" : round(pitch_thr, 1),
                            "ear"     : round(ear, 3),
                            "mar"     : round(mar, 3),
                            "pitch"   : round(pitch, 1),
                            "score"   : d_score,
                            "kejadian": "KANTUK"
                        })
                    elif ctr_ear % 30 == 0:
                        play_alert(1000, 300)
            else:
                if ear > ear_thr + EAR_HYSTERESIS:
                    ctr_ear      = 0
                    alert_drowsy = False

            # ── Logika MAR ───────────────────────────────────
            if mar > mar_thr:
                ctr_mar += 1
                if ctr_mar >= MAR_CONSEC_FRAMES:
                    alert_yawn = True
                    if ctr_mar == MAR_CONSEC_FRAMES:
                        yawn_total += 1
                        play_alert(800, 300)
                        session_log.append({
                            "waktu"   : time.strftime("%H:%M:%S"),
                            "mode"    : subject_mode,
                            "thr_ear" : round(ear_thr, 3),
                            "thr_mar" : round(mar_thr, 2),
                            "thr_pit" : round(pitch_thr, 1),
                            "ear"     : round(ear, 3),
                            "mar"     : round(mar, 3),
                            "pitch"   : round(pitch, 1),
                            "score"   : d_score,
                            "kejadian": "MENGUAP"
                        })
            else:
                if mar < mar_thr - MAR_HYSTERESIS:
                    ctr_mar    = 0
                    alert_yawn = False

            # ── Logika Head Pose ─────────────────────────────
            if pose_ok and pitch > pitch_thr:
                ctr_pose += 1
                if ctr_pose >= PITCH_CONSEC_FRAMES:
                    alert_pose = True
                    if ctr_pose == PITCH_CONSEC_FRAMES:
                        pose_total += 1
                        play_alert(600, 300)
                        session_log.append({
                            "waktu"   : time.strftime("%H:%M:%S"),
                            "mode"    : subject_mode,
                            "thr_ear" : round(ear_thr, 3),
                            "thr_mar" : round(mar_thr, 2),
                            "thr_pit" : round(pitch_thr, 1),
                            "ear"     : round(ear, 3),
                            "mar"     : round(mar, 3),
                            "pitch"   : round(pitch, 1),
                            "score"   : d_score,
                            "kejadian": "MENUNDUK"
                        })
            else:
                if pitch < pitch_thr - PITCH_HYSTERESIS:
                    ctr_pose   = 0
                    alert_pose = False

            # Gambar landmark & head pose axis
            draw_landmarks(frame, landmarks, w, h,
                           alert_drowsy, alert_yawn, alert_pose)

            if pose_ok:
                draw_head_pose_axis(frame, landmarks, w, h,
                                    pitch, yaw, roll)

            # Label dekat wajah
            nose   = landmarks[HP_NOSE]
            nx, ny = int(nose.x * w), int(nose.y * h)
            any_alert = alert_drowsy or alert_yawn or alert_pose
            lbl_c  = (0, 0, 255) if any_alert else (0, 255, 0)
            cv2.putText(frame,
                        f"EAR:{ear:.2f} MAR:{mar:.2f} P:{pitch:+.1f}°",
                        (nx - 90, ny - 18),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45, lbl_c, 1)

        else:
            ear_buf.clear()
            mar_buf.clear()
            pitch_buf.clear()
            ctr_ear  = max(0, ctr_ear  - 1)
            ctr_mar  = max(0, ctr_mar  - 1)
            ctr_pose = max(0, ctr_pose - 1)
            if ctr_ear  == 0: alert_drowsy = False
            if ctr_mar  == 0: alert_yawn   = False
            if ctr_pose == 0: alert_pose   = False

        # ── Gambar UI ────────────────────────────────────────
        frame = draw_ui(
            frame, ear, mar, pitch, yaw, roll,
            eyes_detected, pose_ok,
            ctr_ear, ctr_mar, ctr_pose,
            fps_disp, drowsy_total, yawn_total, pose_total,
            alert_drowsy, alert_yawn, alert_pose,
            ear_thr, mar_thr,
            subject_mode, d_score, ear_calib
        )

        cv2.imshow(
            "Deteksi Kantuk v2.0 — EAR + MAR + Head Pose",
            frame
        )

        # ── Keyboard ─────────────────────────────────────────
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break

        elif key in [ord('+'), ord('=')]:
            if ear_thr < EAR_THRESH_MAX:
                ear_thr = round(ear_thr + THRESHOLD_STEP, 3)
                print(f"[EAR THR] Naik  → {ear_thr:.3f}")

        elif key == ord('-'):
            if ear_thr > EAR_THRESH_MIN:
                ear_thr = round(ear_thr - THRESHOLD_STEP, 3)
                print(f"[EAR THR] Turun → {ear_thr:.3f}")

        elif key == ord(']'):
            if mar_thr < MAR_THRESH_MAX:
                mar_thr = round(mar_thr + THRESHOLD_STEP, 3)
                print(f"[MAR THR] Naik  → {mar_thr:.3f}")

        elif key == ord('['):
            if mar_thr > MAR_THRESH_MIN:
                mar_thr = round(mar_thr - THRESHOLD_STEP, 3)
                print(f"[MAR THR] Turun → {mar_thr:.3f}")

        elif key == ord('p'):
            pitch_thr = round(min(pitch_thr + 1.0, 45.0), 1)
            print(f"[PITCH THR] Naik  → {pitch_thr:.1f}°")

        elif key == ord('o'):
            pitch_thr = round(max(pitch_thr - 1.0, 5.0), 1)
            print(f"[PITCH THR] Turun → {pitch_thr:.1f}°")

        elif key == ord('m'):
            subject_mode = "MATA SIPIT" \
                if subject_mode == "MATA NORMAL" else "MATA NORMAL"
            ctr_ear = ctr_mar = ctr_pose = 0
            alert_drowsy = alert_yawn = alert_pose = False
            ear_buf.clear()
            mar_buf.clear()
            pitch_buf.clear()
            print(f"[MODE] → {subject_mode}")
            session_log.append({
                "waktu": time.strftime("%H:%M:%S"),
                "mode": subject_mode,
                "thr_ear": ear_thr, "thr_mar": mar_thr,
                "thr_pit": pitch_thr,
                "ear": "-", "mar": "-", "pitch": "-",
                "score": "-",
                "kejadian": f"GANTI MODE → {subject_mode}"
            })

        elif key == ord('c'):
            print("[INFO] Kalibrasi ulang...")
            ear_thr   = run_calibration(cap)
            ear_calib = ear_thr / CALIB_MARGIN
            ctr_ear = ctr_mar = ctr_pose = 0
            alert_drowsy = alert_yawn = alert_pose = False
            ear_buf.clear()
            mar_buf.clear()
            pitch_buf.clear()
            session_log.append({
                "waktu": time.strftime("%H:%M:%S"),
                "mode": subject_mode,
                "thr_ear": ear_thr, "thr_mar": mar_thr,
                "thr_pit": pitch_thr,
                "ear": "-", "mar": "-", "pitch": "-",
                "score": "-",
                "kejadian": f"KALIBRASI → EAR {ear_thr:.3f}"
            })

        elif key == ord('r'):
            ctr_ear = ctr_mar = ctr_pose = 0
            alert_drowsy = alert_yawn = alert_pose = False
            ear_buf.clear()
            mar_buf.clear()
            pitch_buf.clear()
            print("[RESET] Semua counter direset.")

    # ── Cleanup ──────────────────────────────────────────────
    cap.release()
    cv2.destroyAllWindows()
    landmarker.close()

    # ── Laporan Sesi ─────────────────────────────────────────
    print("\n" + "=" * 70)
    print("  LAPORAN SESI AKHIR")
    print("=" * 70)
    print(f"  Total kantuk    : {drowsy_total}x")
    print(f"  Total menguap   : {yawn_total}x")
    print(f"  Total menunduk  : {pose_total}x")
    print(f"  EAR threshold   : {ear_thr:.3f}")
    print(f"  MAR threshold   : {mar_thr:.3f}")
    print(f"  Pitch threshold : {pitch_thr:.1f}°")
    print(f"  FPS terakhir    : {fps_disp}")
    print("-" * 70)

    if session_log:
        print(f"  {'Waktu':<10} {'Mode':<12} {'EAR':<7} "
              f"{'MAR':<7} {'Pitch':<8} {'Score':<7} Kejadian")
        print("  " + "-" * 65)
        for lg in session_log:
            print(f"  {lg['waktu']:<10} {lg['mode']:<12} "
                  f"{str(lg['ear']):<7} {str(lg['mar']):<7} "
                  f"{str(lg['pitch']):<8} {str(lg['score']):<7} "
                  f"{lg['kejadian']}")
    else:
        print("  Tidak ada kejadian yang tercatat.")

    print("=" * 70)


# ================================================================
# ENTRY POINT
# ================================================================

if __name__ == "__main__":
    run()