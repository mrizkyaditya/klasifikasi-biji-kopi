# Klasifikasi Kualitas Biji Kopi (Streamlit)

Aplikasi web untuk menguji model MobileNetV3 hasil training. Satu foto biji kopi
diklasifikasikan menjadi **Good Beans** (normal) atau **Defect Beans** (retak / berlubang).

## Struktur folder

```
aplikasi-biji-kopi/
├── app.py                      # aplikasi utama
├── requirements.txt            # paket Python (versi TensorFlow = versi di Colab)
├── uji_paritas.py              # uji kesesuaian hasil web vs Colab
├── .streamlit/config.toml      # tema terang dan batas ukuran unggahan
├── .gitignore
└── model/
    ├── model_biji_kopi.keras   # salin dari Drive: hasil-training
    ├── class_names.json        # salin dari Drive: hasil-training
    └── konfigurasi.json        # salin dari Drive: hasil-training
```

`terbaik_tahap1.keras` dan `terbaik_tahap2.keras` tidak dipakai.

## Menjalankan di komputer

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows   (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Gunakan Python 3.11 sampai 3.13. Di Mac dengan chip Apple, ganti `tensorflow-cpu`
di `requirements.txt` dengan `tensorflow==2.21.0`.

## Uji penerimaan (wajib)

1. Pilih 3 sampai 5 foto, lalu jalankan `python uji_paritas.py foto1.jpg foto2.jpg ...`
2. Di Colab, jalankan `prediksi(path)` pada foto yang sama.
3. Kelas harus sama dan selisih probabilitas harus di bawah 1 poin persen.
   Bila berbeda, periksa `konfigurasi.json` (nilai `crop_objek`, `crop_margin`)
   dan versi TensorFlow.

## Deploy gratis (Streamlit Community Cloud)

1. Unggah folder ini ke repositori GitHub, termasuk folder `model/` (file model sekitar beberapa MB).
2. Di share.streamlit.io, pilih repositori dan atur *Main file path* ke `app.py`.
3. Pada Advanced settings, pilih Python 3.12 atau 3.13.

## Catatan

- Foto diproses di memori dan tidak disimpan.
- Nilai `crop_objek` dan `crop_margin` dibaca dari `konfigurasi.json`. Jangan diubah manual,
  karena harus sama dengan saat training.
- Model lama tanpa `crop_objek` di konfigurasi otomatis memakai resize biasa.
- Kategori Good/Defect adalah penjumlahan probabilitas kelas dari model 3 kelas.
