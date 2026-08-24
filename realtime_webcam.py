# =============================================================================
# BAGIAN 2: SIMULASI REAL-TIME DENGAN WEBCAM
# Klasifikasi Sampah: Botol Plastik vs Kardus
# -----------------------------------------------------------------------------
# File ini MENJALANKAN model yang sudah dilatih di train.py.
# Webcam dinyalakan, setiap frame diprediksi, lalu hasilnya ditampilkan
# langsung di layar. Tekan tombol 'q' untuk keluar dengan aman.
# =============================================================================

# --- Import library ---
import sys                                 # untuk membaca argumen (nomor kamera)
import cv2                                 # OpenCV: untuk akses webcam & tampilkan gambar
import torch                               # PyTorch: menjalankan model
import torch.nn as nn                      # untuk mendefinisikan ulang layer terakhir
import torch.nn.functional as F            # untuk softmax (mengubah skor jadi persentase)
from torchvision import transforms, models # preproses & arsitektur model
from PIL import Image                      # untuk mengubah frame webcam jadi format gambar PIL


# =============================================================================
# 1. PENGATURAN DASAR
# =============================================================================
MODEL_PATH = "model_sampah.pth"   # file model hasil dari train.py
IMG_SIZE = 224                    # ukuran input model (sama seperti saat training)

# Nomor kamera. Default 0 (kamera utama). Kalau pakai iPhone (Continuity Camera),
# biasanya ada di index 1 -> jalankan: python realtime_webcam.py 1
CAM_INDEX = int(sys.argv[1]) if len(sys.argv) > 1 else 0

# Pakai GPU kalau ada, kalau tidak pakai CPU
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Perangkat yang dipakai: {device}")


# =============================================================================
# 2. MEMUAT MODEL YANG SUDAH DILATIH
# =============================================================================
# Buka file model. Isinya: bobot model + daftar nama kelas.
checkpoint = torch.load(MODEL_PATH, map_location=device)
class_names = checkpoint["class_names"]   # mis. ['botol_plastik', 'kardus']
print(f"Kelas yang dikenali model: {class_names}")

# Bangun ulang arsitektur MobileNetV2 (harus SAMA persis seperti saat training).
model = models.mobilenet_v2(weights=None)  # weights=None karena bobot akan kita isi sendiri
num_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_features, len(class_names))  # sesuaikan jumlah kelas

# Masukkan bobot hasil training ke dalam arsitektur
model.load_state_dict(checkpoint["model_state"])
model = model.to(device)
model.eval()   # mode evaluasi (bukan mode latih)


# =============================================================================
# 3. PREPROSES FRAME (harus sama seperti val_transform di train.py)
# =============================================================================
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),   # resize ke 224x224
    transforms.ToTensor(),                     # ubah jadi Tensor
    transforms.Normalize(mean, std),           # normalisasi RGB
])

# Nama kelas biar tampilan lebih rapi (opsional). Kalau tidak ada, pakai nama asli.
label_cantik = {
    "botol_plastik": "Plastik",
    "kardus": "Kardus",
}


# =============================================================================
# 4. NYALAKAN WEBCAM
# =============================================================================
cap = cv2.VideoCapture(CAM_INDEX)   # buka kamera sesuai index (default 0)

# Cek dulu apakah kamera berhasil dibuka
if not cap.isOpened():
    print(f"ERROR: Kamera index {CAM_INDEX} tidak bisa dibuka.")
    print("Coba nomor lain, mis: python realtime_webcam.py 1")
    print("(Untuk iPhone: pastikan Continuity Camera aktif & izin Kamera sudah diberikan.)")
    exit()

print(f"Kamera (index {CAM_INDEX}) menyala. Arahkan objek ke kamera. Tekan 'q' untuk keluar.")


# =============================================================================
# 5. LOOP UTAMA: baca frame -> prediksi -> tampilkan
# =============================================================================
while True:
    ret, frame = cap.read()   # baca satu frame dari webcam. ret=True kalau berhasil
    if not ret:
        print("Gagal membaca frame dari webcam.")
        break

    # --- a) Preproses frame agar bisa masuk ke model ---
    # OpenCV membaca gambar dalam format BGR, sedangkan model butuh RGB. Kita balik dulu.
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(rgb_frame)             # ubah array jadi gambar PIL
    input_tensor = transform(pil_image)                # terapkan preproses
    input_batch = input_tensor.unsqueeze(0).to(device) # tambah dimensi batch -> [1, 3, 224, 224]

    # --- b) Prediksi ---
    with torch.no_grad():                       # tanpa hitung gradien -> lebih cepat
        output = model(input_batch)             # skor mentah untuk tiap kelas
        probs = F.softmax(output, dim=1)        # ubah skor jadi probabilitas (0..1)
        confidence, pred_idx = torch.max(probs, 1)  # ambil kelas dengan probabilitas tertinggi

    # Ambil nama kelas & tingkat keyakinan (dalam persen)
    kelas = class_names[pred_idx.item()]
    nama_tampil = label_cantik.get(kelas, kelas)     # pakai nama cantik kalau ada
    persen = confidence.item() * 100

    # --- c) Susun teks hasil, mis. "Plastik (92%)" ---
    teks = f"{nama_tampil} ({persen:.0f}%)"

    # Warna kotak & teks: hijau kalau yakin (>70%), kuning kalau ragu
    warna = (0, 200, 0) if persen > 70 else (0, 200, 200)

    # --- d) Gambar kotak latar + teks di pojok kiri atas layar ---
    cv2.rectangle(frame, (10, 10), (330, 60), warna, -1)   # kotak berisi (background teks)
    cv2.putText(
        frame, teks, (20, 45),                 # posisi teks
        cv2.FONT_HERSHEY_SIMPLEX, 1.0,         # jenis font & ukuran
        (0, 0, 0), 2                           # warna teks (hitam) & ketebalan
    )

    # --- e) Tampilkan frame ke layar ---
    cv2.imshow("Klasifikasi Sampah - Tekan 'q' untuk keluar", frame)

    # --- f) Cek tombol keyboard: kalau 'q' ditekan, keluar dari loop ---
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# =============================================================================
# 6. TUTUP WEBCAM DENGAN AMAN
# =============================================================================
cap.release()             # lepaskan akses ke webcam
cv2.destroyAllWindows()   # tutup semua jendela OpenCV
print("Webcam ditutup. Program selesai.")
