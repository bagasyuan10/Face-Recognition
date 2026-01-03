import cv2
import os
import numpy as np
import dlib
import json  # [BARU] Untuk menyimpan peta nama

# --- KONFIGURASI ---
DATASET_PATH = "dataset"
MODEL_FILE = "face_recognizer.yml"
LABEL_FILE = "labels.json"
DLIB_DAT_FILE = "shape_predictor_68_face_landmarks.dat"

# Cek Folder Dataset
if not os.path.exists(DATASET_PATH):
    os.makedirs(DATASET_PATH)

# Inisialisasi Haar Cascade
face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

# [PERBAIKAN] Cek apakah file dlib ada sebelum di-load
predictor = None
try:
    if os.path.exists(DLIB_DAT_FILE):
        predictor = dlib.shape_predictor(DLIB_DAT_FILE)
    else:
        print(f"\n[PERINGATAN] File '{DLIB_DAT_FILE}' tidak ditemukan!")
        print("Fitur landmark wajah (titik hijau) tidak akan aktif.")
        print("Silakan download file tersebut dari internet jika ingin fitur ini aktif.\n")
except Exception as e:
    print(f"Error loading dlib: {e}")

def draw_landmarks(image, landmarks):
    for n in range(0, 68):
        x = landmarks.part(n).x
        y = landmarks.part(n).y
        cv2.circle(image, (x, y), 2, (0, 255, 0), -1)
    return image

def capture_faces(label, num_samples=20):
    cap = cv2.VideoCapture(0)
    print(f"Mulai menangkap wajah untuk label '{label}'...")
    
    count = 0
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1) # Mirror effect biar natural
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.3, 5)
        
        for (x, y, w, h) in faces:
            # Simpan wajah hanya jika count belum terpenuhi
            if count < num_samples:
                face = gray[y:y+h, x:x+w]
                face_resized = cv2.resize(face, (200, 200))
                file_name = os.path.join(DATASET_PATH, f"{label}_{count}.jpg")
                cv2.imwrite(file_name, face_resized)
                count += 1
            
            cv2.rectangle(frame, (x, y), (x+w, y+h), (255, 0, 0), 2)
            cv2.putText(frame, f"Captured: {count}/{num_samples}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 0), 2)

        cv2.imshow("Capture Faces", frame)
        
        # Keluar jika sudah cukup sampel ATAU tekan 'q'
        if cv2.waitKey(1) & 0xFF == ord('q') or count >= num_samples:
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"Selesai! {count} foto tersimpan untuk '{label}'.")

def train_model():
    print("Sedang melatih model...")
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    
    faces = []
    ids = []
    label_map = {}
    current_id = 0

    # Mendapatkan semua file gambar
    image_paths = [os.path.join(DATASET_PATH, f) for f in os.listdir(DATASET_PATH) if f.endswith(".jpg")]

    if not image_paths:
        print("Dataset kosong! Jalankan opsi 1 terlebih dahulu.")
        return

    for image_path in image_paths:
        # Ekstrak nama label dari nama file (format: nama_angka.jpg)
        filename = os.path.split(image_path)[-1]
        label_name = filename.split("_")[0]

        # Mapping nama ke angka ID
        if label_name not in label_map:
            label_map[label_name] = current_id
            current_id += 1
        
        pil_image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        faces.append(pil_image)
        ids.append(label_map[label_name])

    # Konversi ke numpy array
    ids = np.array(ids)

    # Training
    recognizer.train(faces, ids)
    recognizer.save(MODEL_FILE) # save() lebih baru daripada write()

    # [PENTING] Simpan mapping Nama ke JSON agar tidak perlu train ulang
    # Kita balik key-value nya agar mudah dicari saat recognize (ID -> Nama)
    id_to_label = {v: k for k, v in label_map.items()}
    with open(LABEL_FILE, 'w') as f:
        json.dump(id_to_label, f)
    
    print(f"Model dilatih pada {len(np.unique(ids))} wajah.")
    print(f"Model disimpan ke '{MODEL_FILE}' dan label ke '{LABEL_FILE}'.")

def recognize_faces():
    # Cek ketersediaan model
    if not os.path.exists(MODEL_FILE) or not os.path.exists(LABEL_FILE):
        print("Model atau Label belum ada. Lakukan Training (Opsi 2) dulu.")
        return

    # Load Model
    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.read(MODEL_FILE)

    # Load Label (ID ke Nama)
    with open(LABEL_FILE, 'r') as f:
        label_map = json.load(f)
        # Convert keys from string to int (JSON stores keys as strings)
        label_map = {int(k): v for k, v in label_map.items()}

    cap = cv2.VideoCapture(0)
    print("Tekan 'q' untuk keluar.")

    while True:
        ret, frame = cap.read()
        if not ret: break
        
        frame = cv2.flip(frame, 1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = face_cascade.detectMultiScale(gray, 1.2, 5, minSize=(50,50))

        for (x, y, w, h) in faces:
            # 1. Gambar Kotak Wajah
            face_roi = gray[y:y+h, x:x+w]
            face_resized = cv2.resize(face_roi, (200, 200))

            # 2. Gambar Landmark (Jika dlib tersedia)
            if predictor:
                rect = dlib.rectangle(x, y, x+w, y+h)
                try:
                    landmarks = predictor(gray, rect)
                    draw_landmarks(frame, landmarks)
                except: pass

            # 3. Prediksi Siapa
            id_pred, confidence = recognizer.predict(face_resized)
            
            # Confidence: 0 = Perfect Match, >100 = No Match. 
            # Biasanya threshold aman di sekitar 50-80.
            if confidence < 70: 
                name = label_map.get(id_pred, "Unknown")
                confidence_text = f"{round(100 - confidence)}%"
                color = (0, 255, 0) # Hijau
            else:
                name = "Unknown"
                confidence_text = f"{round(100 - confidence)}%"
                color = (0, 0, 255) # Merah

            cv2.rectangle(frame, (x, y), (x+w, y+h), color, 2)
            cv2.putText(frame, f"{name}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, confidence_text, (x, y+h+25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 1)

        cv2.imshow("Face Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

# --- MAIN MENU ---
if __name__ == "__main__":
    while True:
        print("\n--- SISTEM PENGENALAN WAJAH ---")
        print("1. Ambil Data Wajah Baru")
        print("2. Latih Model (Training)")
        print("3. Mulai Pengenalan Wajah")
        print("4. Keluar")

        choice = input("Pilih menu (1-4): ")

        if choice == "1":
            label = input("Masukkan nama orang: ").strip()
            if label:
                capture_faces(label)
            else:
                print("Nama tidak boleh kosong.")
        elif choice == "2":
            train_model()
        elif choice == "3":
            recognize_faces()
        elif choice == "4":
            print("Keluar program.")
            break
        else:
            print("Pilihan tidak valid.")