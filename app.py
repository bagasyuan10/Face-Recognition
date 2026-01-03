from flask import Flask, render_template, Response, jsonify, request
import cv2
import os
import datetime
import time
import numpy as np
from deepface import DeepFace
from dotenv import load_dotenv
import mysql.connector
from PIL import Image

# --- LOAD CONFIG ---
load_dotenv()

app = Flask(__name__)

# --- CONFIG HARDWARE & AI ---
camera = cv2.VideoCapture(0) # Ubah ke 1 jika webcam eksternal

# [MODIFIKASI] FORCE MAX RESOLUTION
camera.set(cv2.CAP_PROP_FRAME_WIDTH, 10000)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 10000)

width = camera.get(cv2.CAP_PROP_FRAME_WIDTH)
height = camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
print(f"[INIT] Camera Resolution set to: {int(width)}x{int(height)}")

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
recognizer = cv2.face.LBPHFaceRecognizer_create()

DATASET_PATH = "dataset"
TRAINER_PATH = "trainer/trainer.yml"
TRAINER_FOLDER = "trainer"

if not os.path.exists(DATASET_PATH): os.makedirs(DATASET_PATH)
if not os.path.exists(TRAINER_FOLDER): os.makedirs(TRAINER_FOLDER)

# --- GLOBAL VARIABLES ---
current_mode = "STANDBY"
logs = []
last_emotion = "SCANNING..." 
user_map = {} 

capture_name = "UNKNOWN"
capture_id = 0
capture_count = 0
capture_limit = 50 

last_db_log_time = 0
db_log_interval = 5 

# --- FUNGSI DATABASE ---
def get_db_connection():
    try:
        conn = mysql.connector.connect(
            host=os.getenv("DB_HOST", "localhost"),
            user=os.getenv("DB_USER", "root"),
            password=os.getenv("DB_PASS", ""),
            database=os.getenv("DB_NAME", "jarvis_security")
        )
        return conn
    except mysql.connector.Error as err:
        add_log(f"DB ERROR: {err}")
        return None

def refresh_user_map():
    global user_map
    conn = get_db_connection()
    if conn:
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT id, name FROM users")
            rows = cursor.fetchall()
            user_map = {row[0]: row[1] for row in rows}
            print(f"[SYSTEM] User Map Loaded: {len(user_map)} users.")
            cursor.close()
            conn.close()
        except: pass

def register_user_to_db(user_id, name):
    conn = get_db_connection()
    if conn:
        try:
            cursor = conn.cursor()
            cursor.execute("SELECT id FROM users WHERE id = %s", (user_id,))
            if not cursor.fetchone():
                sql = "INSERT INTO users (id, name) VALUES (%s, %s)"
                cursor.execute(sql, (user_id, name))
                conn.commit()
                add_log(f"DATABASE: NEW USER REGISTERED -> {name}")
                refresh_user_map()
            cursor.close()
            conn.close()
        except Exception as e:
            add_log(f"DB ERROR: {e}")

def log_attendance(user_id, name, emotion):
    global last_db_log_time
    if time.time() - last_db_log_time < db_log_interval: return

    conn = get_db_connection()
    if conn:
        try:
            cursor = conn.cursor()
            sql = "INSERT INTO attendance_logs (user_id, user_name, emotion, confidence) VALUES (%s, %s, %s, 'MATCH')"
            cursor.execute(sql, (user_id, name, emotion))
            conn.commit()
            add_log(f"ACCESS LOG: {name} [{emotion}]")
            last_db_log_time = time.time()
            cursor.close()
            conn.close()
        except: pass

# --- TRAINING ---
def train_model():
    add_log("SYSTEM: STARTING RETRAINING PROTOCOL...")
    detector = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    imagePaths = [os.path.join(DATASET_PATH, f) for f in os.listdir(DATASET_PATH)]
    
    faceSamples = []
    ids = []

    for imagePath in imagePaths:
        try:
            PIL_img = Image.open(imagePath).convert('L')
            img_numpy = np.array(PIL_img, 'uint8')
            id = int(os.path.split(imagePath)[-1].split(".")[1])
            faces = detector.detectMultiScale(img_numpy)
            for (x, y, w, h) in faces:
                faceSamples.append(img_numpy[y:y+h, x:x+w])
                ids.append(id)
        except: pass

    if len(faceSamples) > 0:
        recognizer.train(faceSamples, np.array(ids))
        recognizer.save(TRAINER_PATH)
        add_log(f"SYSTEM: RETRAINING COMPLETE. {len(np.unique(ids))} SUBJECTS LEARNED.")
    else:
        add_log("SYSTEM: DATASET EMPTY. CANNOT TRAIN.")

if os.path.exists(TRAINER_PATH):
    recognizer.read(TRAINER_PATH)
else:
    print("[INIT] No Trainer Found.")

def add_log(msg):
    global logs
    t = datetime.datetime.now().strftime("%H:%M:%S")
    logs.append(f"[{t}] {msg}")
    if len(logs) > 50: logs.pop(0)

# --- FUNGSI GAMBAR HUD FUTURISTIK (PENGGANTI KOTAK BIASA) ---
def draw_tech_hud(img, x, y, w, h, color, name, emotion):
    # Warna & Ketebalan
    line_len = int(w / 4)
    thick = 2
    
    # 1. Gambar 4 Siku (Corner Brackets)
    # Top-Left
    cv2.line(img, (x, y), (x + line_len, y), color, thick)
    cv2.line(img, (x, y), (x, y + line_len), color, thick)
    # Top-Right
    cv2.line(img, (x + w, y), (x + w - line_len, y), color, thick)
    cv2.line(img, (x + w, y), (x + w, y + line_len), color, thick)
    # Bottom-Left
    cv2.line(img, (x, y + h), (x + line_len, y + h), color, thick)
    cv2.line(img, (x, y + h), (x, y + h - line_len), color, thick)
    # Bottom-Right
    cv2.line(img, (x + w, y + h), (x + w - line_len, y + h), color, thick)
    cv2.line(img, (x + w, y + h), (x + w, y + h - line_len), color, thick)

    # 2. Dekorasi Tambahan (Titik di tengah sisi)
    cv2.circle(img, (x + int(w/2), y), 2, color, -1) # Atas
    cv2.circle(img, (x + int(w/2), y + h), 2, color, -1) # Bawah
    cv2.circle(img, (x, y + int(h/2)), 2, color, -1) # Kiri
    cv2.circle(img, (x + w, y + int(h/2)), 2, color, -1) # Kanan

    # 3. Text Label (Di atas kotak)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(img, name, (x + 5, y - 10), font, 0.7, color, 2)
    
    # 4. Info Emosi (Di bawah kotak)
    cv2.putText(img, f"MOOD: {emotion}", (x, y + h + 20), cv2.FONT_HERSHEY_PLAIN, 1.2, (255, 255, 255), 1)
    
    # 5. Garis Scan Vertikal (Efek animasi scanning wajah)
    scan_y = y + int((time.time() * 250) % h)
    cv2.line(img, (x, scan_y), (x + w, scan_y), (0, 255, 255), 1)

# --- VIDEO GENERATOR ---
def generate_frames():
    global current_mode, last_emotion, capture_count, capture_name, capture_id
    
    while True:
        success, frame = camera.read()
        if not success: break

        frame = cv2.flip(frame, 1)

        # --- EFEK WARNA FILTER (CYAN TINT) ---
        # Membuat video sedikit kebiruan agar seperti film Sci-Fi
        b, g, r = cv2.split(frame)
        b = cv2.add(b, 30) # Tambah elemen biru
        frame = cv2.merge((b, g, r))

        # Resize untuk deteksi (biar cepat)
        small_frame = cv2.resize(frame, (0, 0), fx=0.5, fy=0.5)
        gray_small = cv2.cvtColor(small_frame, cv2.COLOR_BGR2GRAY)
        
        # Deteksi di gambar kecil
        faces = face_cascade.detectMultiScale(gray_small, 1.3, 5)

        for (x_small, y_small, w_small, h_small) in faces:
            # Kembalikan koordinat ke ukuran ASLI
            x = int(x_small * 2)
            y = int(y_small * 2)
            w = int(w_small * 2)
            h = int(h_small * 2)

            roi_gray = cv2.cvtColor(frame[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
            
            # Default Color: Cyan (Biru Langit Neon)
            color = (255, 255, 0) 
            name_label = "TARGET"

            # === MODE SENTRY ===
            if current_mode == "SENTRY":
                try:
                    # 1. Face Recog
                    id_num, conf = recognizer.predict(roi_gray)
                    
                    if conf < 65: 
                        real_name = user_map.get(id_num, "UNKNOWN")
                        color = (0, 255, 0) # Hijau
                        name_label = f"{real_name}"
                        log_attendance(id_num, real_name, last_emotion)
                    else:
                        color = (0, 0, 255) # Merah
                        name_label = "UNKNOWN"
                    
                    # 2. Emotion Analysis (Random sample)
                    if np.random.random() < 0.2:
                        try:
                            objs = DeepFace.analyze(frame[y:y+h, x:x+w], actions=['emotion'], enforce_detection=False, silent=True)
                            last_emotion = objs[0]['dominant_emotion'].upper()
                        except: pass

                except: pass

            # === MODE CAPTURE ===
            elif current_mode == "CAPTURE":
                color = (0, 165, 255) # Orange
                name_label = "RECORDING"
                if capture_count < capture_limit:
                    capture_count += 1
                    file_name = f"{capture_name}.{capture_id}.{capture_count}.jpg"
                    cv2.imwrite(os.path.join(DATASET_PATH, file_name), roi_gray)
                    
                    # Info tambahan saat capture
                    cv2.putText(frame, f"REC: {capture_count}/{capture_limit}", (x, y-30), cv2.FONT_HERSHEY_PLAIN, 1.5, (0,0,255), 2)
                    
                    if capture_count % 10 == 0: add_log(f"CAPTURING... {capture_count}")
                else:
                    current_mode = "STANDBY"
                    add_log(f"CAPTURE DONE. TRAINING...")
                    train_model()

            # --- PANGGIL FUNGSI HUD FUTURISTIK ---
            draw_tech_hud(frame, x, y, w, h, color, name_label, last_emotion)

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index(): return render_template('index.html')

@app.route('/video_feed')
def video_feed(): return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/toggle_mode', methods=['POST'])
def toggle_mode():
    global current_mode, capture_name, capture_id, capture_count
    data = request.json
    new_mode = data.get('mode')
    user_name = data.get('name', 'USER').upper()

    if new_mode == "CAPTURE":
        capture_name = user_name
        capture_count = 0
        existing_ids = []
        try:
            for f in os.listdir(DATASET_PATH):
                parts = f.split('.')
                if len(parts) >= 2: existing_ids.append(int(parts[1]))
            capture_id = (max(existing_ids) + 1) if existing_ids else 1
        except: capture_id = 1
        register_user_to_db(capture_id, capture_name)
        add_log(f"SCANNING SUBJECT: {capture_name}")
    else:
        add_log(f"MODE: {new_mode}")

    current_mode = new_mode
    return jsonify({"status": "success", "mode": current_mode})

@app.route('/api/get_logs')
def get_logs(): return jsonify({"logs": logs, "emotion": last_emotion})

if __name__ == '__main__':
    refresh_user_map()
    add_log("SYSTEM ONLINE.")
    app.run(debug=True, port=5000)