# Prompt untuk Claude Code — melanjutkan proyek GenManga

Salin seluruh isi di bawah garis ini ke Claude Code, dijalankan dari folder proyek `C:\Users\BigData\Downloads\GenManga_revised\genmanga`.

---

Kamu melanjutkan proyek **GenManga**: pipeline text-to-manga berbasis SDXL (Animagine XL 3.0) + ControlNet (OpenPose + Canny) + tiga LoRA (style, karakter, detailer). Kode sudah dirombak besar untuk menjawab revisi editor jurnal. Tugasmu: memasang paket update, memverifikasi, lalu membantu saya menjalankan dan memperbaiki kode bila ada error. **Saya yang menjalankan notebook di Jupyter; kamu fokus memperbaiki kode.**

## 1. Memasang paket update

Di folder proyek ada `GenManga_update.zip`. Isinya:
- `notebooks/GenManga_Experiments.ipynb`, `genmanga/*.py`, `tests/*.py`, `requirements.txt`: kode terbaru, timpa versi lama.
- `examples/cases_eval.json`, `examples/refs_synthetic/` (30 PNG), `examples/pose_library/` (85 PNG + `index.json`): data uji dan pustaka pose.
- `docs/DRAFT_PAPER.docx`: draft paper (hanya konteks, **jangan diedit**).
- `docs/From_Reviewers.docx`: catatan revisi editor (acuan apa yang harus dipenuhi kode).
- `docs/CLAUDE_CODE_PROMPT.md`: dokumen ini.

Langkah:
1. Ekstrak zip ke folder proyek, timpa file yang sama. **Jangan sentuh** `data_raw/`, `runs/`, `examples/refs/badmin.png`, `examples/cases.json`, dan venv.
2. Tampilkan pohon folder hasilnya dan daftar file yang tertimpa.
3. Baca `docs/From_Reviewers.docx` (pakai python-docx atau pandoc) dan buat ringkasan: butir revisi mana yang dijawab oleh kode/tahap notebook mana, dan butir mana yang di luar cakupan kode (penulisan, etika data, studi literatur).
4. Jalankan `python tests/smoke_test.py data_raw/dataset_style data_raw/dataset_character` dengan venv saya. Harus berakhir `SMOKE TEST PASSED` (CPU, ±1–2 menit, tidak mengunduh model).

## 2. Lingkungan saya

- Windows, Jupyter dari Anaconda, kernel memakai venv `C:\Users\BigData\.venvs\notyou` (Python dari env conda `tf_baru`).
- GPU RTX 4060 Ti 16 GB, PyTorch 2.11 + CUDA 12.8.
- Venv ini berisi TensorFlow yang rusak (konflik protobuf). Notebook sel 2 memasang `sys.modules['tensorflow'] = None` sebelum import apa pun. Pertahankan pola ini di skrip baru.
- bitsandbytes terpasang tanpa dukungan GPU; `train_lora.bnb_adam_works()` otomatis jatuh ke AdamW biasa.
- Setelah zip dipasang: `pip install -r requirements.txt` (ada paket baru `sentencepiece`, `sacremoses` untuk penerjemah).

## 3. Status eksperimen (sudah ada di `runs/`)

- Tahap 1–4 selesai: dataset diproses (`runs/data/style`, `runs/data/character`), caption WD Tagger, LoRA style 1000 step dan karakter 2000 step, checkpoint terpilih **step 800** untuk keduanya (`checkpoint_selection.csv`).
- Run lama 1 kasus (`runs/gen`, `runs/eval`) sudah selesai: pipeline berfungsi, tapi n terlalu kecil untuk statistik dan ditemukan warna pudar akibat Canny.
- **Belum dijalankan** dengan kode terbaru: 3b (LoRA gabungan), 4b (uji bobot Canny multi-referensi), 5 (grid 11 kasus → `runs/gen10`), 5b (pembanding SOTA), 5c (kurva kekuatan ControlNet), 6 (ekspor DiffSensei), 7–8 (evaluasi/statistik → `runs/eval10`), 9 (paket rating manusia), 10 (naskah → halaman).

## 4. Peta modul

| Modul | Fungsi |
|---|---|
| `config.py` | Dataclass konfigurasi, `save_environment` (jejak audit) |
| `data_prep.py` | Audit dataset (duplikat, outlier PCA, SSIM/PSNR), split, provenance, merge dataset |
| `caption.py` | WD Tagger v3, caption per gambar |
| `train_lora.py` | Training LoRA SDXL (latent cache, Min-SNR, validasi) |
| `select_checkpoint.py` | Seleksi checkpoint berbasis DINOv2 + CLIP |
| `generate.py` | Pipeline generasi (ControlNet offload, text encoder di CPU), varian ablation, balon dialog multibahasa, `run_cases` yang bisa dilanjutkan |
| `sweep.py` | Uji bobot Canny × LoRA karakter |
| `strength.py` | Kurva kekuatan ControlNet |
| `baselines.py` | Pembanding SOTA: T2I-Adapter, IP-Adapter, Animagine XL 4.0 |
| `external.py` | Ekspor tugas & registrasi output DiffSensei |
| `story.py` | Naskah teks → halaman (terjemahan, pemilihan pose dari pustaka) |
| `synthetic_refs.py` | Pembuat figur pose sintetis (butuh cairocffi; PNG sudah disertakan, tidak perlu dijalankan) |
| `evaluate.py` | Metrik: pose, edge, estetika, CLIP, DINOv2, FID/KID, LPIPS, ketajaman, warna |
| `stats.py` | Statistik per unit panel, Wilcoxon + Holm, Friedman, trade-off, kalibrasi bobot |
| `rating.py` | Paket rating manusia anonim |
| `report.py` | Semua tabel/gambar/grafik yang tampil di notebook |

## 5. Aturan kerja (wajib)

1. Di file kode: **tanpa komentar, catatan, atau emoji** di badan kode. Hanya satu baris header di paling atas berisi path file, misalnya `# genmanga/generate.py`.
2. Kode dan notebook **tidak boleh menyinggung penulisan paper**, reviewer, jurnal, atau apa yang harus ditulis. Bahasa teks di notebook netral-teknis.
3. Sel pertama notebook (instalasi `requirements.txt` dengan env var `USE_TF` dll.) **jangan diubah**.
4. Kalau ada perubahan, beri saya daftar file yang berubah dan lokasinya. Uji dulu dengan smoke test sebelum bilang selesai.
5. Jangan menjalankan tahap berat (training, generasi, evaluasi) sendiri. Saya yang menjalankannya. Kamu boleh menjalankan smoke test dan pengecekan ringan.
6. Hasil yang sudah ada di `runs/` jangan dihapus atau ditimpa tanpa izin.
7. Jawab dalam Bahasa Indonesia.
8. Tes tidak boleh mengganti fungsi atau variabel modul secara global (monkeypatch), karena notebook menjalankan smoke test di kernel yang sama. Semua penyesuaian untuk tes lewat field `GenConfig` (misalnya `gen_area`, `min_gen_side`).
9. Semua `open()` file teks wajib memakai `encoding="utf-8"` (Windows default cp1252).
10. Alur kerja: kode diubah di laptop, user commit/push sendiri, lalu pull dan menjalankan notebook di PC kantor (Jupyter). Claude tidak commit/push.

## 5b. Riwayat insiden

- 20 Des 2026: smoke test mengganti `generate.gen_size` menjadi ±128 px secara global. Run lengkap sesudahnya (4b, 5, 5b, 5c, 7–9) menghasilkan gambar gumpalan warna dan tidak valid. Diperbaiki: ukuran lewat `GenConfig.gen_area`, pagar `min_gen_side=512` di `panel_size`, resume di `run_cases`/`strength`/`baselines` hanya memakai ulang gambar dengan fingerprint dan ukuran yang cocok, smoke test memuat uji regresinya. Checkpoint terpilih run itu: style 1000, karakter 1400, gabungan 200.
- 20 Des 2026 siang: "Restart & Run All" tanpa sengaja menjalankan ulang sel training; checkpoint LoRA style terhapus (karakter dan gabungan selamat). Diperbaiki: `train()` melewati run yang sudah selesai dengan konfigurasi sama, menolak (FileExistsError) bila konfigurasi berbeda, dan hanya menghapus dengan `overwrite=True`. `write_provenance` mempertahankan isian manual `source_url/creator/license/notes`. Sejak itu "Run All" aman.
- 20 Des 2026 malam (run v3, arsip `notebooks/GenManga_Experiments_v3.ipynb`): OpenPose (controlnet_aux) tidak mendeteksi 30/31 figur sintetis sehingga ControlNet pose menerima gambar kosong; 4b tanpa setelan pose ≥95% lalu memilih Canny 0; Animagine XL 4.0 memakai setelan Animagine 3. Diperbaiki: `GenConfig.pose_fallback="mediapipe"` menggambar skeleton OpenPose dari keypoint MediaPipe (`pose_source` tercatat di meta), `sweep.summarize` mengutamakan pose efektif tertinggi bila ambang tidak tercapai, baseline Animagine 4 memakai VAE bawaan, Euler a, CFG 5, 28 step, tanpa clip skip, tag kualitas dan negative prompt resmi. Tahap 4b–10 perlu dijalankan ulang.

## 6. Risiko yang belum teruji di GPU (perhatikan bila error)

- `baselines.py`: unduhan & pemuatan T2I-Adapter SDXL, IP-Adapter Plus (ViT-H), Animagine XL 4.0; jalur T2I dan IP belum pernah dijalankan.
- `story.Translator` (Helsinki-NLP/opus-mt-mul-en); bila gagal, kode memakai teks asli.
- `evaluate.AnimeAestheticScorer` (cafeai/cafe_aesthetic); bila gagal, kolom `anime_aesthetic` kosong.
- Pemakaian VRAM tahap 5 diperkirakan 11–13 GB; tercatat di kolom `peak_vram_gb`.
- Segmentasi orang (MediaPipe pose) pada figur close-up wajah tidak mendeteksi tubuh; mask jatuh ke seluruh gambar (perilaku yang disengaja).

## 7. Urutan menjalankan notebook (perkiraan total ±12 jam)

Restart kernel → sel 1, 2, cek dataset → sel tampilan tahap 1–4 (tanpa mengulang prep/caption/train/select) → 3b (±2 jam) → seleksi checkpoint LoRA gabungan → 4b (±25 menit, periksa setelan terpilih) → 5 (±6 jam) → 5b (±2 jam) → 5c (±1 jam) → 6 → 7–8 (±40 menit) → 9 (opsional) → 10 (±5 menit). Semua tahap generasi bisa dilanjutkan bila terputus.

Mulailah dari bagian 1 dan laporkan hasilnya.
