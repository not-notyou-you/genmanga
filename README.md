# README.md

## Kebutuhan

- Python 3.10, 3.11, atau 3.12 (3.13 belum didukung oleh PyTorch 2.4 dan mediapipe)
- GPU NVIDIA: VRAM ≥16 GB untuk training LoRA SDXL di resolusi 768, ≥12 GB untuk generasi; driver yang mendukung CUDA 12.1
- Ruang disk ±40 GB untuk model (Animagine XL, 2 ControlNet, VAE, CLIP, DINOv2, WD Tagger) dan hasil
- Koneksi ke huggingface.co dan storage.googleapis.com (model MediaPipe) saat pertama kali dijalankan

## Instalasi

```
python -m venv .venv
.venv\Scripts\activate            (Windows)
source .venv/bin/activate          (Linux/macOS)
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
pip install jupyter
```

PyTorch dipasang terpisah karena `pip install torch` biasa di Windows memasang versi CPU.

## Struktur folder

```
genmanga/
  data_raw/dataset_style/       taruh 160 gambar background di sini
  data_raw/dataset_character/   taruh 100 gambar karakter di sini
  examples/cases.json           daftar kasus uji (deskripsi panel, referensi pose, dialog)
  examples/refs/                gambar referensi pose untuk cases.json
  notebooks/GenManga_Experiments.ipynb
  runs/                         semua hasil (dibuat otomatis)
```

## Menjalankan

1. Salin dataset ke `data_raw/`.
2. Isi `examples/cases.json` dan taruh gambar referensinya di `examples/refs/`. Path referensi relatif terhadap lokasi `cases.json`.
3. `jupyter notebook`, buka `notebooks/GenManga_Experiments.ipynb`, jalankan sel dari atas ke bawah.
4. Sel smoke test harus mencetak `SMOKE TEST PASSED` sebelum lanjut. Sel ini jalan di CPU dalam ±1 menit dan tidak mengunduh model.

## Bila VRAM tidak cukup

- Training: di `TrainConfig`, turunkan `resolution` ke 640 atau `rank` ke 8. `gradient_checkpointing` dan `use_8bit_adam` sudah aktif.
- Generasi: biarkan `gen_batch=1`.
