# =============================================================================
# BAGIAN 1: TRAINING MODEL + CONFUSION MATRIX
# Klasifikasi Sampah: Botol Plastik vs Kardus
# -----------------------------------------------------------------------------
# File ini bertugas MELATIH model, lalu mengevaluasinya dengan Confusion Matrix.
# Jalankan sekali saja: hasilnya adalah file model 'model_sampah.pth'
# yang nanti dipakai oleh program webcam (realtime_webcam.py).
# =============================================================================

# --- Import library yang kita butuhkan ---
import random                                  # untuk mengacak urutan data
import torch                                   # library utama deep learning (PyTorch)
import torch.nn as nn                          # berisi layer & loss function
import torch.optim as optim                    # berisi optimizer (Adam, dll)
from torch.utils.data import DataLoader, Subset  # untuk memuat data secara batch
from torchvision import datasets, transforms, models  # dataset, preproses, & arsitektur model

from sklearn.metrics import confusion_matrix, classification_report  # untuk evaluasi
import matplotlib.pyplot as plt                # untuk menggambar grafik
import seaborn as sns                          # untuk membuat heatmap yang cantik


# =============================================================================
# 1. PENGATURAN DASAR (silakan diubah sesuai kebutuhan)
# =============================================================================
DATA_DIR = "dataset"        # folder berisi subfolder 'botol_plastik' dan 'kardus'
BATCH_SIZE = 16             # jumlah gambar yang diproses sekaligus per langkah
EPOCHS = 5                  # berapa kali model "membaca" seluruh data (kita buat sedikit biar cepat)
LEARNING_RATE = 0.001       # seberapa besar langkah belajar model
IMG_SIZE = 224              # ukuran gambar (224x224 = standar MobileNetV2)
MODEL_PATH = "model_sampah.pth"  # nama file untuk menyimpan model hasil training

# Pilih pakai GPU kalau ada, kalau tidak ya pakai CPU (laptop biasa)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Perangkat yang dipakai: {device}")


# =============================================================================
# 2. PREPROSES & AUGMENTASI GAMBAR
# =============================================================================
# Angka mean & std di bawah ini adalah standar ImageNet, dipakai karena
# MobileNetV2 kita adalah model pre-trained yang dulu dilatih di ImageNet.
mean = [0.485, 0.456, 0.406]
std = [0.229, 0.224, 0.225]

# Transformasi untuk DATA LATIH (pakai augmentasi supaya variasinya banyak)
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),   # samakan ukuran jadi 224x224
    transforms.RandomHorizontalFlip(),         # AUGMENTASI: balik gambar kiri-kanan secara acak
    transforms.RandomRotation(15),             # AUGMENTASI: putar gambar acak sampai +-15 derajat
    transforms.ToTensor(),                     # ubah gambar jadi Tensor (nilai piksel 0..1)
    transforms.Normalize(mean, std),           # normalisasi tiap channel RGB
])

# Transformasi untuk DATA VALIDASI (TANPA augmentasi, biar evaluasinya adil)
val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),   # samakan ukuran
    transforms.ToTensor(),                     # ubah jadi Tensor
    transforms.Normalize(mean, std),           # normalisasi
])


# =============================================================================
# 3. MEMUAT DATASET (pakai ImageFolder)
# =============================================================================
# ImageFolder otomatis membaca nama subfolder sebagai label kelas.
# Karena train & val butuh transform berbeda, kita muat foldernya DUA KALI.
dataset_train_full = datasets.ImageFolder(DATA_DIR, transform=train_transform)
dataset_val_full = datasets.ImageFolder(DATA_DIR, transform=val_transform)

# Ambil daftar nama kelas (urut alfabet): ['botol_plastik', 'kardus']
class_names = dataset_train_full.classes
print(f"Kelas yang terdeteksi: {class_names}")

# Bagi data jadi 80% latih dan 20% validasi.
# Kita acak indeksnya dulu supaya pembagiannya tidak berat sebelah.
n_total = len(dataset_train_full)
indices = list(range(n_total))
random.seed(42)               # seed dikunci supaya hasil pembagian selalu sama tiap dijalankan
random.shuffle(indices)
split = int(0.8 * n_total)    # titik potong 80%
train_idx = indices[:split]   # indeks untuk data latih
val_idx = indices[split:]     # indeks untuk data validasi

# Subset = "potongan" dari dataset penuh berdasarkan indeks tadi
train_set = Subset(dataset_train_full, train_idx)   # pakai versi dengan augmentasi
val_set = Subset(dataset_val_full, val_idx)         # pakai versi tanpa augmentasi

# DataLoader = pembungkus yang menyuapkan data ke model per batch
train_loader = DataLoader(train_set, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

print(f"Jumlah data latih: {len(train_set)} | data validasi: {len(val_set)}")


# =============================================================================
# 4. MEMBANGUN MODEL (MobileNetV2 pre-trained)
# =============================================================================
# Ambil MobileNetV2 lengkap dengan bobot hasil training di ImageNet.
model = models.mobilenet_v2(weights="IMAGENET1K_V1")

# BEKUKAN (freeze) semua layer feature extractor supaya tidak ikut dilatih.
# Efeknya: training jauh lebih cepat & cocok untuk dataset kecil.
for param in model.parameters():
    param.requires_grad = False

# Ganti layer klasifikasi terakhir: dari 1000 kelas (ImageNet) -> 2 kelas (kita).
num_features = model.classifier[1].in_features        # jumlah fitur input ke layer terakhir
model.classifier[1] = nn.Linear(num_features, 2)      # layer baru: output 2 kelas

model = model.to(device)   # pindahkan model ke GPU/CPU


# =============================================================================
# 5. PERSIAPAN TRAINING (loss & optimizer)
# =============================================================================
criterion = nn.CrossEntropyLoss()   # loss standar untuk klasifikasi

# Optimizer Adam. Kita hanya optimalkan parameter yang masih "bisa dilatih"
# (yaitu layer terakhir yang tadi kita ganti).
optimizer = optim.Adam(model.classifier[1].parameters(), lr=LEARNING_RATE)


# =============================================================================
# 6. PROSES TRAINING (loop per epoch)
# =============================================================================
print("\n=== MULAI TRAINING ===")
for epoch in range(EPOCHS):
    model.train()             # set model ke mode latih
    running_loss = 0.0        # penampung total loss dalam satu epoch
    correct = 0               # penghitung tebakan benar
    total = 0                 # penghitung total gambar

    for images, labels in train_loader:                 # ambil satu batch data
        images, labels = images.to(device), labels.to(device)  # pindah ke GPU/CPU

        optimizer.zero_grad()          # nolkan gradien dari langkah sebelumnya
        outputs = model(images)        # prediksi model untuk batch ini
        loss = criterion(outputs, labels)  # hitung seberapa jauh salahnya
        loss.backward()                # hitung gradien (backpropagation)
        optimizer.step()               # perbarui bobot model

        running_loss += loss.item()                     # jumlahkan loss
        _, predicted = torch.max(outputs, 1)            # ambil kelas dengan skor tertinggi
        total += labels.size(0)                         # tambah jumlah gambar
        correct += (predicted == labels).sum().item()   # hitung yang tebakannya benar

    # Tampilkan ringkasan per epoch
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    print(f"Epoch [{epoch+1}/{EPOCHS}] - Loss: {epoch_loss:.4f} - Akurasi Latih: {epoch_acc:.2f}%")

print("=== TRAINING SELESAI ===\n")


# =============================================================================
# 7. EVALUASI + CONFUSION MATRIX
# =============================================================================
model.eval()          # set model ke mode evaluasi (matikan dropout dll)
all_preds = []        # menampung semua tebakan model
all_labels = []       # menampung semua jawaban asli

with torch.no_grad():                       # tanpa hitung gradien -> lebih cepat & hemat memori
    for images, labels in val_loader:
        images = images.to(device)
        outputs = model(images)             # prediksi
        _, predicted = torch.max(outputs, 1)  # ambil kelas tertinggi
        all_preds.extend(predicted.cpu().numpy())   # simpan tebakan
        all_labels.extend(labels.numpy())           # simpan jawaban asli

# Hitung Confusion Matrix pakai sklearn
cm = confusion_matrix(all_labels, all_preds)
print("Confusion Matrix (angka):")
print(cm)

# Cetak laporan lengkap (precision, recall, f1-score) di terminal
print("\nLaporan Klasifikasi:")
print(classification_report(all_labels, all_preds, target_names=class_names))

# --- Gambar Confusion Matrix sebagai heatmap ---
plt.figure(figsize=(6, 5))
sns.heatmap(
    cm,
    annot=True,            # tampilkan angka di dalam kotak
    fmt="d",               # format angka: bilangan bulat
    cmap="Blues",          # skema warna biru
    xticklabels=class_names,   # label sumbu X = prediksi
    yticklabels=class_names,   # label sumbu Y = label asli
)
plt.xlabel("Prediksi Model")
plt.ylabel("Label Sebenarnya")
plt.title("Confusion Matrix - Klasifikasi Sampah")
plt.tight_layout()
plt.savefig("confusion_matrix.png")   # simpan sebagai gambar (buat dilampirkan di laporan)
print("\nGambar confusion matrix disimpan sebagai 'confusion_matrix.png'")
plt.show()                            # tampilkan grafiknya


# =============================================================================
# 8. SIMPAN MODEL
# =============================================================================
# Kita simpan bobot model DAN nama kelasnya sekaligus, supaya program webcam
# nanti tahu urutan kelas yang benar (tidak salah tebak nama).
torch.save({
    "model_state": model.state_dict(),   # bobot model hasil training
    "class_names": class_names,          # ['botol_plastik', 'kardus']
}, MODEL_PATH)

print(f"Model berhasil disimpan ke '{MODEL_PATH}'")
