"""Uji penerimaan: bandingkan hasil web dengan hasil Colab untuk foto yang sama.

Pemakaian:
    python uji_paritas.py foto1.jpg foto2.jpg ...

Di Colab, jalankan fungsi prediksi(path) pada foto yang sama, lalu bandingkan.
Hasil dianggap sesuai bila kelas sama dan selisih probabilitas < 1 poin persen.
"""
import sys
from pathlib import Path

import app


def main(daftar_foto: list[str]) -> None:
    if not daftar_foto:
        print(__doc__)
        return
    model, konfig = app.muat_model_dan_konfigurasi()
    print(f"Model: {konfig['model_name']} | crop_objek={konfig['crop_objek']} "
          f"| crop_margin={konfig['crop_margin']} | kelas={konfig['class_names']}\n")
    for nama in daftar_foto:
        data = Path(nama).read_bytes()
        _, arr, crop_gagal = app.praproses_gambar(data, nama, konfig)
        hasil = app.prediksi_gambar(model, arr, konfig)
        print(f"File     : {nama}" + ("   [crop gagal, dipakai potongan tengah]" if crop_gagal else ""))
        print(f"Kategori : {hasil['ringkasan_teks']}")
        for item in hasil["daftar_kelas"]:
            print(f"  {item['nama_mentah']:<24s} {item['probabilitas'] * 100:7.3f}%")
        print()


if __name__ == "__main__":
    main(sys.argv[1:])
