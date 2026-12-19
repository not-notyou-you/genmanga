# CHANGES.md

## A. Bug di Prototype.ipynb yang membuat hasil di paper tidak valid

| # | Lokasi lama | Masalah | Perbaikan |
|---|---|---|---|
| 1 | Pose Accuracy (`approx_controlnet_order`) | Keypoint "referensi" adalah template koordinat yang diketik manual, bukan diekstrak dari skeleton referensi. Angka 74.42% / 60.74% mengukur jarak ke figur generik, bukan ke pose input. | `evaluate.PoseScorer`: MediaPipe dijalankan pada gambar referensi dan hasil generasi, 17 sendi COCO, hanya sendi visible, dinormalisasi diagonal bbox orang (versi diagonal gambar tetap dilaporkan), ditambah PCK@0.1 dan detection rate. |
| 2 | Pose Accuracy (indeks `[0..16]`) | Indeks MediaPipe 0–16 hanyalah wajah + lengan; pinggul, lutut, dan pergelangan kaki tidak ikut dihitung, padahal paper menyebut 17 sendi COCO. | Mapping COCO17 → MediaPipe `[0,2,5,7,8,11,12,13,14,15,16,23,24,25,26,27,28]`. |
| 3 | `train_lora` | Style dan character dilatih berurutan pada objek `pipe` yang sama tanpa reset. Akibatnya "LoRA karakter" sebenarnya berisi style + karakter, sehingga klaim pemisahan LoRA tidak terpenuhi. | UNet di-load ulang dan adapter baru dibuat untuk setiap run. |
| 4 | `fix_lora_keys` + `set_peft_model_state_dict` | Key diubah namanya menjadi `lora_down/lora_up` sementara PEFT mengharapkan `lora_A/lora_B`, jadi bobot kemungkinan besar tidak ter-load (tanpa error). Ditambah `ties` dengan `density=0.1` yang memangkas 90% bobot. | LoRA disimpan dalam format diffusers (`save_lora_weights`), lalu dimuat dengan `load_lora_weights(adapter_name=…)` + `set_adapters` dengan bobot eksplisit. |
| 5 | Pipeline "But Better" | Hasil akhir hanya memakai LoRA publik (Pastel Anime XL + Anime Detailer). LoRA style dan karakter hasil training tidak dipakai, padahal paper mengklaim ketiganya. `fuse_lora` dipanggil dua kali sehingga LoRA pertama berisiko ter-fuse ganda. | `GenMangaPipeline` memuat style + char (hasil training) + detailer sebagai adapter terpisah tanpa fuse, sehingga setiap komponen bisa dinyalakan atau dimatikan untuk ablation. |
| 6 | Inference `denoising_end=0.95` | Tanpa refiner, 5% noise terakhir tidak pernah dibuang. Ini sumber "grain/noise" yang selama ini dilawan lewat negative prompt. `denoising_strength` bukan argumen yang valid untuk pipeline ini. | Kedua argumen dihapus. |
| 7 | Text encoder di training | Encoder kedua menerima token dari tokenizer pertama; dipakai `last_hidden_state`, padahal SDXL memakai hidden state kedua dari belakang (`[-2]`); LoRA text encoder dibungkus `no_grad` sehingga tidak pernah terlatih, tetapi tetap disimpan dan di-load. | `tokenizer_2` dipakai untuk encoder kedua, `hidden_states[-2]` sesuai inference, dan text encoder dibekukan secara jujur (LoRA hanya di UNet). |
| 8 | `time_ids` | Selalu `[1024,1024,0,0,1024,1024]`, padahal gambar training berukuran 512 dan di-resize paksa. | `time_ids` diisi ukuran asli dan koordinat crop yang sebenarnya. |
| 9 | Presisi | Parameter LoRA dilatih langsung dalam fp16 dengan AdamW biasa (rawan NaN/underflow). Training memakai VAE SDXL asli dalam fp16 (rawan NaN). | Parameter LoRA fp32 + autocast + GradScaler, gradient clipping, dan VAE fp16-fix. |
| 10 | Logging loss | Loss sudah dibagi `grad_accum` lalu dibagi lagi 200. Log step 1 dibagi 200. Skala Fig. 11 salah. | Loss dicatat per optimizer step, tanpa pembagian ganda. |
| 11 | Validasi | Tidak ada data validasi, padahal paper mengklaim split 90/10 dan monitoring validation loss. | Split 90/10 berbasis grup kemiripan (mencegah leakage); validation loss dengan timestep dan noise tetap; checkpoint `best` dipilih dari validation loss terendah. |
| 12 | Preprocessing | `Resize((512,512))` merusak rasio aspek (background 736×420 menjadi gepeng). Autocontrast, blur, sharpen, dan PCA yang dideskripsikan di paper tidak ada di notebook. | `data_prep.py` mengimplementasikan seluruh langkah dengan parameter tercatat; rasio aspek dijaga; crop dilakukan saat training. |
| 13 | Caption | Caption style "black and white, screen tones" padahal dataset style berupa background berwarna. Caption karakter "badminton player" padahal karakternya pemain voli. Tidak ada trigger token. | Trigger token `gmstyle` / `gmchar` + caption yang sesuai isi data, disimpan sebagai `.txt` per gambar. |
| 14 | Aesthetic score | `np.var(edges)/255` pada peta Canny biner hanyalah fungsi dari kepadatan edge, bukan "variasi ketebalan garis", sehingga komponen D_e × Var_e redundan. | Ditambah `aes_stroke_cv` (variasi lebar goresan via distance transform), komponen dilaporkan terpisah, dan skor lama tetap dihitung untuk perbandingan. |
| 15 | Edge fidelity | SSIM dihitung antara Canny hasil vs Canny foto asli dengan threshold berbeda dari yang dipakai sebagai kontrol. SSIM pada peta biner yang jarang juga tidak stabil. | Pembanding diganti menjadi peta Canny kontrol yang sama persis. Ditambah edge F1 (toleransi 3 px) dan Chamfer distance. SSIM tetap dilaporkan. |
| 16 | Evaluasi per gambar via `files.upload()` | Satu gambar, satu seed, dipilih manual: tidak bisa direproduksi dan tidak ada statistik. | Grid kasus × panel × seed × varian, otomatis, dengan semua metadata tersimpan. |
| 17 | Lain-lain | `patches` tidak di-import; variabel `pose` tertimpa objek MediaPipe; versi library di-pin lalu di-upgrade tanpa pin; panel selalu 1024² meski bentuk panel berbeda; panel tidak pernah disusun ke halaman. | Semua versi di-pin di `requirements.txt`; ukuran generasi mengikuti aspek panel (~1 MP, kelipatan 64); halaman komik disusun beserta balon dialog. |

## A2. Temuan review putaran kedua (pada kode revisi pertama) dan perbaikannya

| # | Masalah | Perbaikan |
|---|---|---|
| 18 | VAE meng-encode ulang gambar yang sama setiap step | `LatentCache`: latent (mean, std) di-encode sekali, termasuk versi flip; crop dilakukan di ruang latent dengan koordinat `time_ids` yang benar; VAE dilepas dari GPU sebelum training |
| 19 | Checkpoint dipilih hanya dari validation loss, yang pada diffusion lemah berkorelasi dengan kualitas | `select_checkpoint.py`: tiap checkpoint dipakai men-generate dari prompt uji di luar data, lalu dinilai dengan z(identitas DINOv2 ke set validasi) + z(CLIP score) |
| 20 | Satu caption tetap untuk semua gambar sehingga token pemicu ikut menyerap pose, ekspresi, dan latar | `caption.py`: WD Tagger v3 per gambar; tag yang muncul di ≥80% gambar diserap token, tag variabel dipertahankan |
| 21 | Detailer berjalan bersamaan dengan LoRA lain, padahal paper menyebut *second pass* | `detail_mode="second_pass"`: img2img strength 0.3 dengan adapter detailer; mode `joint` tetap tersedia |
| 22 | OpenPose diekstrak ulang untuk setiap varian dan seed | Cache kontrol per (referensi, ukuran) |
| 23 | Seed dijalankan satu per satu | `gen_batch`: beberapa seed dalam satu panggilan dengan generator per seed (hasil tetap deterministik) |
| 24 | Device di-hardcode ke CUDA | Deteksi otomatis CUDA/CPU (CPU fp32) |
| 25 | Training diulang di folder yang sama mencampur checkpoint lama | Folder checkpoint dibersihkan di awal training |
| 26 | Pose gagal terdeteksi dihitung 0 dan dicampur ke rata-rata | `pose_acc_bbox` = NaN saat gagal + `pose_gen_detected` (detection rate) + versi `_fail0` terpisah |
| 27 | Friedman dan Spearman menghasilkan NaN pada input konstan | Dijaga; Wilcoxon kini melaporkan `min_attainable_p`; `required_pairs()` untuk perencanaan ukuran sampel |
| 28 | Strength second pass × jumlah step bisa menghasilkan 0 step (crash) | Jumlah step img2img dijamin ≥ 1 langkah efektif |
| 29 | `mediapipe==0.10.14` sudah tidak ada di PyPI; `controlnet-aux==0.0.9` konflik dengan `timm` versi baru | Versi di-pin ulang dan diverifikasi dengan resolver pip (`pip check` bersih): mediapipe 0.10.21, controlnet-aux 0.0.10, timm 1.0.32, numpy < 2 |

## Verifikasi

`tests/smoke_test.py` membuat SDXL mini (UNet, 2 text encoder, VAE, 2 ControlNet) lalu menjalankan seluruh rantai: data_prep → caption → train 2 LoRA → seleksi checkpoint → generasi 6 varian → evaluasi → statistik. Assertion yang dicek:

- LoRA benar-benar mengubah output.
- Varian base identik persis sebelum dan sesudah varian LoRA dijalankan (tidak ada kebocoran adapter).
- Caption per gambar terbaca.
- Checkpoint terpilih ada di disk.

Bug #4 dibuktikan langsung pada format lama: 64 key LoRA, 0 dari 32 bobot `lora_B` berubah setelah load, 64 *unexpected keys*.

Belum diverifikasi di sini (tidak ada GPU dan akses unduh model): bobot asli Animagine/ControlNet/CLIP/DINOv2/Inception/LPIPS/WD Tagger, model MediaPipe complexity 2, kualitas visual, dan hyperparameter optimal.

## B. Pemetaan ke catatan reviewer (bagian kode)

| Catatan reviewer | Jawaban di kode | Output |
|---|---|---|
| Duplikat / near-duplicate | MD5 + dHash (Hamming ≤ 6) yang dikonfirmasi korelasi thumbnail ≥ 0.95 | `report.json → near_duplicate_pairs, removed` |
| Kriteria seleksi, kualitas gambar | Short side minimum 384 px, outlier ketajaman via IQR log-Laplacian | `report.json → sharpness, removed.low_resolution` |
| Blur dan sharpen yang terkesan kontradiktif | Gaussian σ = 0.6 hanya sebelum downscale (anti-aliasing), lalu unsharp mask (r = 1.0, 60%, threshold 3) setelah resize untuk mengembalikan ketajaman yang hilang karena resampling. Tujuan dan urutannya berbeda. | `PrepConfig` |
| Parameter PCA, threshold, jumlah outlier | Histogram RGB 16 bin × 3, distandarkan; PCA 95% varians; jarak Mahalanobis; ambang Q3 + 1.5·IQR | `report.json → pca` |
| Verifikasi kuantitatif (SSIM/PSNR) | SSIM/PSNR hasil preprocessing dibandingkan resize polos | `report.json → quality_vs_plain_resize`, `manifest.csv` |
| Augmentasi data | Random crop + horizontal flip (dimatikan untuk karakter) | `TrainConfig` |
| Hyperparameter LoRA | rank 16, α 16, lr 1e-4 cosine, warmup 100, AdamW8bit (β 0.9/0.999, wd 1e-2), batch 1 × accum 4, Min-SNR γ = 5, noise offset 0.0357, 1000/2000 step, resolusi 768 | `train_config.json`, `summary.json` |
| Kriteria pemilihan checkpoint | Skor gabungan identitas (DINOv2) + kepatuhan prompt (CLIP) pada prompt uji; validation loss tetap dicatat | `checkpoint_selection.csv`, `log.csv` |
| Fungsi dan konfigurasi Detailer, kombinasi LoRA | Adapter `detail` dengan bobot 0.6; kombinasi lewat `set_adapters` dengan bobot style 0.8 / char 1.0 / detail 0.6 | `gen_config.json` |
| Konfigurasi ControlNet | Skala pose 0.85 / canny 0.45, guidance start/end (0, 0)/(0.9, 0.6), Canny 80/160, CFG 6.0, 30 step | `gen_config.json` |
| FID / LPIPS / KID | FID dan KID per varian vs dataset referensi; LPIPS ke referensi; LPIPS keragaman antar-seed | `distribution.csv`, `diversity.csv` |
| Ablation per komponen | 9 varian: base, base_cn, full, dan 6 varian leave-one-out | `generations.csv` |
| Signifikansi statistik | Bootstrap CI 95%, Wilcoxon berpasangan + Holm, Friedman, effect size rank-biserial | `summary.csv`, `paired_tests.csv`, `friedman.csv` |
| Konsistensi karakter lintas panel (sebelumnya hanya visual) | DINOv2 CLS cosine ke centroid dataset karakter + antar-panel | `per_image.csv`, `cross_panel.csv` |
| Trade-off struktur vs estetika | Spearman edge F1 / pose vs komponen estetika | `tradeoff.csv` |
| Bobot aesthetic score arbitrer | `aesthetic_weight_fit`: NNLS + Spearman validasi silang 5-fold jika ada rating manusia | — |
| Perbandingan dengan DiffSensei dan model sejenis | `external.register` memasukkan output model lain ke evaluasi dan uji statistik yang sama | — |
| Klaim end-to-end | Teks → panel sesuai aspek layout → halaman tersusun dengan balon dialog | `*_page_s*.png` |
