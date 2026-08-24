# =============================================================================
# UJI MODEL PAKAI FILE GAMBAR (TANPA WEBCAM)
# -----------------------------------------------------------------------------
# Ini "pengganti" realtime_webcam.py untuk yang belum punya webcam.
# Logika model & preprocessing SAMA PERSIS dengan versi webcam, bedanya
# gambar diambil dari FILE di folder, bukan dari kamera.
#
# CARA PAKAI:
#   .venv/bin/python test_gambar.py                 -> baca folder 'test_images/'
#   .venv/bin/python test_gambar.py folder_lain/    -> baca folder lain
#
# Hasilnya: gambar dengan tulisan prediksi disimpan di folder 'hasil_test/'.
# =============================================================================

import sys, os, glob                        # untuk baca argumen & cari file
import torch, torch.nn as nn                # PyTorch
import torch.nn.functional as F             # untuk softmax
from torchvision import transforms, models  # preproses & arsitektur
from PIL import Image                       # ubah gambar jadi format PIL
import cv2                                  # baca/tulis gambar & gambar teks

# --- Pengaturan ---
MODEL_PATH = "model_sampah.pth"
IMG_SIZE = 224
input_dir = sys.argv[1] if len(sys.argv) > 1 else "test_images"  # folder gambar uji
output_dir = "hasil_test"                                        # folder hasil
os.makedirs(output_dir, exist_ok=True)
device = torch.device("cpu")

# --- Muat model (sama seperti di realtime_webcam.py) ---
checkpoint = torch.load(MODEL_PATH, map_location=device)
class_names = checkpoint["class_names"]
model = models.mobilenet_v2(weights=None)
num_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(num_features, len(class_names))
model.load_state_dict(checkpoint["model_state"])
model.eval()

# --- Preproses (sama seperti val_transform saat training) ---
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
label_cantik = {"botol_plastik": "Plastik", "kardus": "Kardus"}

# --- Kumpulkan semua file gambar di folder input ---
paths = []
for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.PNG"):
    paths += glob.glob(os.path.join(input_dir, ext))

if not paths:
    print(f"Tidak ada gambar di folder '{input_dir}'. Taruh dulu file .jpg/.png di sana.")
    sys.exit()

print(f"Menguji {len(paths)} gambar dari folder '{input_dir}'...\n")

# --- Proses tiap gambar ---
for path in sorted(paths):
    frame = cv2.imread(path)                          # baca gambar (format BGR, seperti webcam)
    if frame is None:
        print(f"Lewati (gagal dibaca): {path}")
        continue

    # Preproses -> prediksi (identik dengan alur webcam)
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb)
    batch = transform(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(batch), dim=1)
        confidence, idx = torch.max(probs, 1)

    kelas = class_names[idx.item()]
    nama = label_cantik.get(kelas, kelas)
    persen = confidence.item() * 100
    teks = f"{nama} ({persen:.0f}%)"

    # Gambar overlay yang SAMA seperti tampilan webcam
    warna = (0, 200, 0) if persen > 70 else (0, 200, 200)
    cv2.rectangle(frame, (10, 10), (330, 60), warna, -1)
    cv2.putText(frame, teks, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 2)

    # Simpan hasilnya
    out_path = os.path.join(output_dir, "hasil_" + os.path.basename(path))
    cv2.imwrite(out_path, frame)
    print(f"{os.path.basename(path):25s} -> {teks}")

print(f"\nSelesai. Gambar hasil (ada tulisan prediksinya) tersimpan di folder '{output_dir}/'.")
