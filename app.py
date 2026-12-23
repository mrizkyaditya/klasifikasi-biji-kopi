from __future__ import annotations

import hashlib
import html
import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageDraw, ImageFont, ImageOps, UnidentifiedImageError
from scipy import ndimage as ndi

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_TERSEDIA = True
except ImportError:
    HEIF_TERSEDIA = False


STATUS_GOOD, STATUS_DEFECT, STATUS_RAGU = "Good", "Defect", "Ragu"
BATAS_KEYAKINAN_RENDAH = 0.80   # bawaan zona "Ragu"; dapat diubah lewat sidebar
UKURAN_BIJI_MIN_PX = 150        # biji lebih kecil dari ini (piksel) dianggap terlalu jauh
MAKS_BIJI = 40                  # batas aman jumlah biji yang diproses per foto


def _cari_file(nama_file: str, folder_kandidat: tuple[str, ...] = ("model", "class")) -> Path:
    """Mencari file konfigurasi di folder model/ lalu fallback ke class/."""
    dasar = Path(__file__).resolve().parent
    for folder in folder_kandidat:
        kandidat = dasar / folder / nama_file
        if kandidat.is_file():
            return kandidat
    daftar = ", ".join(f"{folder}/{nama_file}" for folder in folder_kandidat)
    raise FileNotFoundError(f"File '{nama_file}' tidak ditemukan (dicari di: {daftar}).")


def _baca_json(path: Path) -> object:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _format_nama_kelas(nama_mentah: str) -> str:
    return nama_mentah.replace("_", " ").strip().title()


def _validasi_dan_ekstrak_konfigurasi(cfg: object, class_names: object, output_dim: int) -> dict:
    if not isinstance(cfg, dict):
        raise ValueError("Format konfigurasi.json harus berupa objek JSON.")
    if not isinstance(class_names, list) or not class_names:
        raise ValueError("Format class_names.json harus berupa daftar nama kelas yang tidak kosong.")
    if not all(isinstance(c, str) and c.strip() for c in class_names):
        raise ValueError("Semua elemen pada class_names.json harus berupa teks nama kelas.")
    if len(class_names) != output_dim:
        raise ValueError(
            f"Jumlah kelas di class_names.json ({len(class_names)}) "
            f"tidak cocok dengan keluaran model ({output_dim})."
        )

    img_size_raw = cfg.get("img_size")
    if not isinstance(img_size_raw, list) or len(img_size_raw) != 2:
        raise ValueError("Field 'img_size' pada konfigurasi.json harus berupa [tinggi, lebar].")
    img_size = (int(img_size_raw[0]), int(img_size_raw[1]))
    if img_size[0] <= 0 or img_size[1] <= 0:
        raise ValueError("Nilai 'img_size' pada konfigurasi.json harus bilangan bulat positif.")

    return {
        "model_name": str(cfg.get("model", "")),
        "img_size": img_size,
        "crop_objek": bool(cfg.get("crop_objek", False)),
        "crop_margin": float(cfg.get("crop_margin", 0.10)),
        "ambang_good": min(max(float(cfg.get("ambang_good", 0.5)), 0.30), 0.90),
        "class_names": list(class_names),
    }


@st.cache_resource(show_spinner=False)
def muat_model_dan_konfigurasi() -> tuple[tf.keras.Model, dict]:
    """Memuat model Keras, daftar kelas, dan konfigurasi inferensi satu kali."""
    model_path = Path(__file__).resolve().parent / "model" / "model_biji_kopi.keras"
    if not model_path.is_file():
        raise FileNotFoundError(
            "File model tidak ditemukan di 'model/model_biji_kopi.keras'."
        )

    class_path = _cari_file("class_names.json")
    cfg_path = _cari_file("konfigurasi.json")

    class_names = _baca_json(class_path)
    cfg = _baca_json(cfg_path)

    try:
        model = tf.keras.models.load_model(model_path, compile=False)
    except TypeError as err:
        if "input_axes" in str(err):
            raise RuntimeError(
                "Model dibuat dengan TensorFlow/Keras yang lebih baru (TensorFlow 2.21.0). "
                f"Lingkungan saat ini memakai TensorFlow {tf.__version__}. "
                "Pasang paket sesuai requirements.txt untuk memuat model."
            ) from err
        raise

    output_dim = int(model.output_shape[-1])
    konfig = _validasi_dan_ekstrak_konfigurasi(cfg, class_names, output_dim)
    return model, konfig


# Fungsi pra-pemrosesan dipertahankan identik dengan pipeline training di Colab.
# Jika detektor di notebook diubah, salin ulang fungsi ini dan latih ulang model.
def cari_bbox_objek(im: Image.Image):
    """Mencari kotak (x0, y0, x1, y1) yang membungkus biji pada foto latar polos.
    Deteksi memakai selisih KROMATISITAS (warna tanpa kecerahan) dari latar, sehingga bayangan
    abu-abu dan gelap di sudut foto tidak terbaca sebagai biji. Komponen yang berada dalam ~3% dari tepi foto diabaikan (sudut gelap, bayangan), dan biji dipilih
    dari selisih warna saja, bukan kecerahan, dan harus berbentuk kompak (bukan pita memanjang). Mengembalikan None bila gagal."""
    W, H = im.size
    skala = max(1, min(W, H) // 300)                       # analisis pada citra kecil agar cepat
    kecil = np.asarray(im.reduce(skala), dtype=np.float32)
    h, w, _ = kecil.shape
    kroma = kecil / (kecil.sum(-1, keepdims=True) + 1e-3) * 765.0      # warna tanpa kecerahan
    lum = kecil.mean(-1, keepdims=True)
    fitur = np.concatenate([kroma[..., :2], 0.35 * lum], -1).reshape(-1, 3)
    yy, xx = np.mgrid[0:h, 0:w]
    xx = xx / max(w - 1, 1) * 2 - 1
    yy = yy / max(h - 1, 1) * 2 - 1
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], -1).reshape(-1, 6).astype(np.float32)
    pakai = np.ones(len(A), bool)
    batas = 6.0
    for _ in range(4):                                     # regresi robust: buang piksel yang jauh dari latar
        koef, *_ = np.linalg.lstsq(A[pakai], fitur[pakai], rcond=None)
        d = np.linalg.norm(fitur - A @ koef, axis=1)       # jarak tiap piksel dari perkiraan latar
        batas = max(6.0, 6.0 * float(np.median(d[pakai])))
        baru = d < batas
        if baru.sum() < 0.3 * len(A):
            break
        pakai = baru
    mask = (d > batas).reshape(h, w)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))     # buang bintik kecil
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5)))     # sambung bagian biji yang terputus
    lab, n = ndi.label(mask)
    if n == 0:
        return None
    idx = range(1, n + 1)
    luas = np.asarray(ndi.sum(mask, lab, index=idx))
    dk = np.linalg.norm(fitur[:, :2] - (A @ koef)[:, :2], axis=1).reshape(h, w)   # selisih warna saja (tanpa kecerahan)
    kuat = np.asarray(ndi.sum(dk, lab, index=idx))                 # luas x kekuatan warna
    rata = kuat / np.maximum(luas, 1)                              # rata-rata selisih warna per piksel
    m = max(3, int(round(0.03 * min(h, w))))                       # toleransi tepi: sekitar 3% sisi pendek foto
    tepi = np.array([(s[0].start <= m or s[1].start <= m or s[0].stop >= h - m or s[1].stop >= w - m)
                     for s in ndi.find_objects(lab)])              # dekat/menyentuh tepi foto = bayangan/sudut
    layak = (luas >= 0.0005 * mask.size) & (luas <= 0.5 * mask.size) & (rata >= 12.0)   # bayangan = beda terang saja, warnanya sama
    kotak = ndi.find_objects(lab)
    lebar  = np.array([s[1].stop - s[1].start for s in kotak], dtype=np.float32)
    tinggi = np.array([s[0].stop - s[0].start for s in kotak], dtype=np.float32)
    kompak = (np.maximum(lebar, tinggi) / np.maximum(np.minimum(lebar, tinggi), 1) <= 3.0) \
             & (luas / (lebar * tinggi) >= 0.35)                   # biji itu kompak, bukan pita/garis memanjang
    kandidat = layak & kompak & ~tepi
    if not kandidat.any():
        return None
    k = int(np.argmax(np.where(kandidat, kuat, -1.0))) + 1
    ys, xs = np.where(lab == k)
    return (int(xs.min() * skala), int(ys.min() * skala),
            int((xs.max() + 1) * skala), int((ys.max() + 1) * skala))


def _kotak_potong(W: int, H: int, bbox, crop_margin: float) -> tuple[int, int, int]:
    """Hitung (kiri, atas, sisi) kotak persegi di sekitar biji. Tanpa bbox: persegi di tengah foto."""
    if bbox is None:
        s, cx, cy = min(W, H), W / 2, H / 2
    else:
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        s = max(x1 - x0, y1 - y0) * (1 + 2 * crop_margin)
    s = int(min(max(s, 64), min(W, H)))
    left = int(round(min(max(cx - s / 2, 0), W - s)))
    top = int(round(min(max(cy - s / 2, 0), H - s)))
    return left, top, s


def potong_persegi(im: Image.Image, bbox, crop_margin: float) -> Image.Image:
    """Memotong kotak persegi di sekitar biji (ditambah margin). Tanpa bbox: persegi di tengah foto."""
    left, top, s = _kotak_potong(im.size[0], im.size[1], bbox, crop_margin)
    return im.crop((left, top, left + s, top + s))


def _pisahkan_gabungan(komponen: np.ndarray, n_perkiraan: int, jari_jari: float) -> list[np.ndarray]:
    """Memecah satu komponen yang tampaknya gabungan beberapa biji, memakai puncak transformasi jarak sebagai pusat biji."""
    jarak = ndi.gaussian_filter(ndi.distance_transform_edt(komponen), 1.0)
    puncak = (jarak == ndi.maximum_filter(jarak, size=5)) & komponen & (jarak > 0.3 * jarak.max())
    lab_p, n_p = ndi.label(puncak)
    if n_p < 2:
        return [komponen]
    pusat = []
    for j in range(1, n_p + 1):
        ys, xs = np.nonzero(lab_p == j)
        pusat.append((float(jarak[lab_p == j].max()), float(ys.mean()), float(xs.mean())))
    pusat.sort(reverse=True)
    terpilih: list[tuple[float, float, float]] = []
    for kuat, y, x in pusat:                              # puncak berdekatan dianggap satu biji
        if all(np.hypot(y - y2, x - x2) >= 0.8 * jari_jari for _, y2, x2 in terpilih):
            terpilih.append((kuat, y, x))
        if len(terpilih) == n_perkiraan:
            break
    if len(terpilih) < 2:
        return [komponen]
    # Tiap piksel diberikan ke puncak terdekat, dibobot ukuran biji (jarak dibagi jari-jari puncak).
    ys, xs = np.nonzero(komponen)
    biaya = np.stack([np.hypot(ys - y, xs - x) / max(kuat, 1.0) for kuat, y, x in terpilih], axis=1)
    pemilik = biaya.argmin(axis=1)
    bagian = []
    for j in range(len(terpilih)):
        m = np.zeros(komponen.shape, bool)
        m[ys[pemilik == j], xs[pemilik == j]] = True
        bagian.append(m)
    return bagian


def cari_semua_bbox(im: Image.Image) -> tuple[list[tuple[int, int, int, int]], dict]:
    """Mencari kotak semua biji pada foto latar polos (beberapa biji tersebar).
    Memakai pemodelan latar yang sama dengan cari_bbox_objek (selisih kromatisitas dari latar).
    Komponen yang menyentuh tepi foto dan bintik kecil diabaikan; komponen yang terlalu besar
    dibandingkan biji lain dipecah per pusat biji. Kotak diurutkan dari atas ke bawah, kiri ke kanan."""
    W, H = im.size
    skala = max(1, min(W, H) // 300)
    kecil = np.asarray(im.reduce(skala), dtype=np.float32)
    h, w, _ = kecil.shape
    kroma = kecil / (kecil.sum(-1, keepdims=True) + 1e-3) * 765.0
    lum = kecil.mean(-1, keepdims=True)
    fitur = np.concatenate([kroma[..., :2], 0.35 * lum], -1).reshape(-1, 3)
    yy, xx = np.mgrid[0:h, 0:w]
    xx = xx / max(w - 1, 1) * 2 - 1
    yy = yy / max(h - 1, 1) * 2 - 1
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], -1).reshape(-1, 6).astype(np.float32)
    pakai = np.ones(len(A), bool)
    batas = 6.0
    for _ in range(4):
        koef, *_ = np.linalg.lstsq(A[pakai], fitur[pakai], rcond=None)
        d = np.linalg.norm(fitur - A @ koef, axis=1)
        batas = max(6.0, 6.0 * float(np.median(d[pakai])))
        baru = d < batas
        if baru.sum() < 0.3 * len(A):
            break
        pakai = baru
    mask = (d > batas).reshape(h, w)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5)))
    lab, n = ndi.label(mask)
    info = {"dipisah": 0, "tepi_diabaikan": 0, "ukuran_median_px": 0.0}
    if n == 0:
        return [], info

    idx = range(1, n + 1)
    luas = np.asarray(ndi.sum(mask, lab, index=idx))
    dk = np.linalg.norm(fitur[:, :2] - (A @ koef)[:, :2], axis=1).reshape(h, w)
    rata = np.asarray(ndi.sum(dk, lab, index=idx)) / np.maximum(luas, 1)
    kotak = ndi.find_objects(lab)
    m = max(3, int(round(0.03 * min(h, w))))
    tepi = np.array([(s[0].start <= m or s[1].start <= m or s[0].stop >= h - m or s[1].stop >= w - m)
                     for s in kotak])
    lebar = np.array([s[1].stop - s[1].start for s in kotak], dtype=np.float32)
    tinggi = np.array([s[0].stop - s[0].start for s in kotak], dtype=np.float32)
    rasio = np.maximum(lebar, tinggi) / np.maximum(np.minimum(lebar, tinggi), 1)
    isi = luas / np.maximum(lebar * tinggi, 1)

    layak = (luas >= 0.0005 * mask.size) & (luas <= 0.5 * mask.size) & (rata >= 12.0)
    info["tepi_diabaikan"] = int((layak & tepi).sum())
    dasar = layak & ~tepi
    if not dasar.any():
        return [], info

    padat = dasar & (rasio <= 2.0) & (isi >= 0.6)
    acuan = float(np.median(luas[padat if padat.any() else dasar]))    # luas biji "tipikal"
    jari = float(np.sqrt(acuan / np.pi))

    hasil: list[tuple[int, int, int, int]] = []
    for i in np.flatnonzero(dasar):
        if luas[i] < 0.3 * acuan or luas[i] > 12 * acuan:
            continue                                                    # bintik atau objek raksasa (tepi kertas)
        s = kotak[i]
        if luas[i] > 1.7 * acuan:                                       # kemungkinan beberapa biji bersentuhan
            komponen = (lab[s] == i + 1)
            n_est = int(min(6, max(2, round(luas[i] / acuan))))
            bagian = _pisahkan_gabungan(komponen, n_est, jari)
            if len(bagian) > 1:
                info["dipisah"] += len(bagian) - 1
            for b in bagian:
                if b.sum() < 0.3 * acuan:
                    continue
                ys, xs = np.nonzero(b)
                hasil.append((int((xs.min() + s[1].start) * skala), int((ys.min() + s[0].start) * skala),
                              int((xs.max() + 1 + s[1].start) * skala), int((ys.max() + 1 + s[0].start) * skala)))
        elif rasio[i] <= 3.0 and isi[i] >= 0.35:                        # biji itu kompak, bukan pita memanjang
            hasil.append((int(s[1].start * skala), int(s[0].start * skala),
                          int(s[1].stop * skala), int(s[0].stop * skala)))

    if hasil:                                                           # urut baca: baris dari atas, lalu kiri ke kanan
        tinggi_med = float(np.median([b[3] - b[1] for b in hasil]))
        hasil.sort(key=lambda b: (b[1] + b[3]) / 2)
        baris, terakhir_y = [], None
        for b in hasil:
            cy = (b[1] + b[3]) / 2
            if terakhir_y is None or cy - terakhir_y > 0.6 * tinggi_med:
                baris.append([])
            baris[-1].append(b)
            terakhir_y = cy if terakhir_y is None or cy - terakhir_y > 0.6 * tinggi_med else terakhir_y
        hasil = [b for r in baris for b in sorted(r, key=lambda b: (b[0] + b[2]) / 2)]
        info["ukuran_median_px"] = float(np.median([max(b[2] - b[0], b[3] - b[1]) for b in hasil]))
    return hasil, info


def normalize(img: tf.Tensor, model_name: str) -> tf.Tensor:
    if model_name.startswith("MobileNetV3"):
        return tf.cast(img, tf.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(img, tf.float32))

def _buka_gambar(data_bytes: bytes, nama_file: str, konfig: dict) -> tuple[Image.Image, Image.Image]:
    """Membuka foto dari memori. Mengembalikan (foto tegak untuk tampilan dan crop, foto untuk model)."""
    ekstensi = Path(nama_file).suffix.lower()
    if ekstensi in {".heic", ".heif"} and not HEIF_TERSEDIA:
        raise RuntimeError(
            "Dukungan format HEIC belum tersedia. Pasang paket 'pillow-heif' sesuai requirements.txt."
        )
    try:
        with Image.open(io.BytesIO(data_bytes)) as im_mentah:
            im_tegak = ImageOps.exif_transpose(im_mentah).convert("RGB")
            # Mode crop dilatih dengan exif_transpose. Mode tanpa crop dilatih dengan
            # tf.io.decode_image yang tidak membaca EXIF, jadi foto dipakai apa adanya.
            im_model = im_tegak if konfig["crop_objek"] else im_mentah.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as err:
        raise ValueError(
            "File gambar tidak dapat dibaca atau rusak. Pastikan file adalah foto JPG, JPEG, PNG, WEBP, atau HEIC yang valid."
        ) from err
    return im_tegak, im_model


def _prediksi_batch(model: tf.keras.Model, larik: np.ndarray, konfig: dict) -> np.ndarray:
    """Probabilitas semua kelas untuk setiap potongan biji. Bentuk keluaran: (jumlah_biji, jumlah_kelas)."""
    hasil = []
    for awal in range(0, len(larik), 16):
        masukan = normalize(tf.constant(larik[awal:awal + 16]), konfig["model_name"])
        hasil.append(model(masukan, training=False).numpy().astype(float))
    return np.concatenate(hasil, axis=0) if hasil else np.zeros((0, len(konfig["class_names"])))


def analisis_foto(data_bytes: bytes, nama_file: str, model: tf.keras.Model, konfig: dict) -> dict:
    """Mendeteksi semua biji pada satu foto, memotong tiap biji seperti pipeline training, lalu memprediksinya."""
    im_tegak, im_model = _buka_gambar(data_bytes, nama_file, konfig)
    img_size = konfig["img_size"]

    # Foto asli untuk tampilan saja: diperkecil agar halaman ringan (foto 12 MP tidak dikirim utuh).
    im_tampil = im_tegak.copy()
    im_tampil.thumbnail((1000, 1000))
    faktor = im_tampil.size[0] / im_tegak.size[0]

    info = {"dipisah": 0, "tepi_diabaikan": 0, "ukuran_median_px": 0.0}
    bbox_list: list = []
    bersinggungan: list[bool] = []
    if konfig["crop_objek"]:
        bbox_list, info = cari_semua_bbox(im_tegak)
        terpotong = len(bbox_list) > MAKS_BIJI
        bbox_list = bbox_list[:MAKS_BIJI]
        W, H = im_tegak.size
        crops = []
        for k, bb in enumerate(bbox_list):
            crops.append(np.asarray(
                potong_persegi(im_tegak, bb, konfig["crop_margin"]).resize(
                    (img_size[1], img_size[0]), Image.BICUBIC, reducing_gap=3.0), dtype=np.uint8))
            kiri, atas, s = _kotak_potong(W, H, bb, konfig["crop_margin"])
            bersinggungan.append(any(
                j != k and b[0] < kiri + s and b[2] > kiri and b[1] < atas + s and b[3] > atas
                for j, b in enumerate(bbox_list)))
    else:
        terpotong = False
        img_t = tf.image.resize(np.asarray(im_model, dtype=np.uint8), img_size, method="bilinear", antialias=True)
        crops = [tf.cast(tf.round(img_t), tf.uint8).numpy()]
        bbox_list, bersinggungan = [None], [False]

    larik = np.stack(crops) if crops else np.zeros((0, img_size[0], img_size[1], 3), np.uint8)
    return {
        "im_tampil": im_tampil,
        "faktor_tampil": faktor,
        "bbox": bbox_list,
        "crops": larik,
        "probs": _prediksi_batch(model, larik, konfig),
        "bersinggungan": bersinggungan,
        "terpotong": terpotong,
        "info": info,
    }


def putuskan(probs: np.ndarray, class_names: list[str], ambang_good: float, ambang_yakin: float) -> list[dict]:
    """Keputusan per biji: Good, Defect, atau Ragu (keyakinan di bawah ambang_yakin)."""
    idx_normal = [i for i, n in enumerate(class_names) if "normal" in n.lower()]
    idx_cacat = [i for i in range(len(class_names)) if i not in idx_normal]
    keputusan = []
    for no, p in enumerate(probs, start=1):
        p_good = float(p[idx_normal].sum())
        yakin = max(p_good, 1.0 - p_good)
        sementara_good = p_good >= ambang_good
        if yakin < ambang_yakin:
            status = STATUS_RAGU
        else:
            status = STATUS_GOOD if sementara_good else STATUS_DEFECT
        jenis_cacat = ""
        if idx_cacat:
            i_cacat = max(idx_cacat, key=lambda i: p[i])
            jenis_cacat = _label_ringkas_kelas(class_names[i_cacat])
        if status == STATUS_GOOD:
            jenis = "Normal"
        elif status == STATUS_DEFECT:
            jenis = jenis_cacat
        else:
            jenis = "Normal?" if sementara_good else f"{jenis_cacat}?"
        keputusan.append({"no": no, "status": status, "jenis": jenis, "p_good": p_good, "yakin": yakin,
                          "kunci_jenis": _kunci_kelas(class_names[i_cacat]) if (status == STATUS_DEFECT and idx_cacat) else
                                         ("normal" if status == STATUS_GOOD else "")})
    return keputusan


def ringkas_keputusan(keputusan: list[dict]) -> dict:
    ringkas = {"total": len(keputusan), "good": 0, "defect": 0, "ragu": 0, "normal": 0, "berlubang": 0, "retak": 0}
    for k in keputusan:
        if k["status"] == STATUS_GOOD:
            ringkas["good"] += 1
            ringkas["normal"] += 1
        elif k["status"] == STATUS_DEFECT:
            ringkas["defect"] += 1
            if k["kunci_jenis"] in ringkas:
                ringkas[k["kunci_jenis"]] += 1
        else:
            ringkas["ragu"] += 1
    return ringkas


WARNA_STATUS = {STATUS_GOOD: "#15803D", STATUS_DEFECT: "#B91C1C", STATUS_RAGU: "#6B7280"}


def gambar_anotasi(hasil_analisis: dict, keputusan: list[dict]) -> Image.Image:
    """Menggambar kotak dan nomor tiap biji pada foto tampilan."""
    gambar = hasil_analisis["im_tampil"].copy()
    gambar_draw = ImageDraw.Draw(gambar)
    try:
        huruf = ImageFont.load_default(size=max(14, gambar.size[0] // 45))
    except TypeError:
        huruf = ImageFont.load_default()
    f = hasil_analisis["faktor_tampil"]
    for bb, k in zip(hasil_analisis["bbox"], keputusan):
        if bb is None:
            continue
        warna = WARNA_STATUS[k["status"]]
        kotak = tuple(int(v * f) for v in bb)
        gambar_draw.rectangle(kotak, outline=warna, width=max(3, gambar.size[0] // 300))
        gambar_draw.text((kotak[0] + 4, max(kotak[1] - 2 - max(14, gambar.size[0] // 45), 0)),
                         str(k["no"]), fill=warna, font=huruf, stroke_width=2, stroke_fill="#FFFFFF")
    return gambar


def _kunci_kelas(nama_mentah: str) -> str:
    nama = nama_mentah.lower()
    if "normal" in nama:
        return "normal"
    if "berlubang" in nama:
        return "berlubang"
    if "retak" in nama:
        return "retak"
    return "lainnya"


def _label_ringkas_kelas(nama_mentah: str) -> str:
    peta = {
        "normal": "Normal",
        "berlubang": "Berlubang",
        "retak": "Retak",
    }
    kunci = _kunci_kelas(nama_mentah)
    return peta.get(kunci, _format_nama_kelas(nama_mentah))


def _terapkan_gaya_antarmuka() -> None:
    """CSS modern untuk tampilan inspeksi biji kopi yang bersih, responsif, dan kontras tinggi."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700&display=swap');

        :root {
            --ui-font: 'Plus Jakarta Sans', 'Segoe UI', system-ui, -apple-system, BlinkMacSystemFont, sans-serif;
            --ui-bg: #F6F7FB;
            --ui-card: #FFFFFF;
            --ui-border: #E2E6F0;
            --ui-control-border: #8891A5;
            --ui-ink: #14161E;
            --ui-muted: #525866;
            --ui-accent: #3F3585;
            --ui-hero-bg: #E9E6FD;
            --ui-hero-ink: #231B59;
            --norm-bg: #D8F5DF;
            --norm-fg: #114724;
            --norm-bar: #15803D;
            --hole-bg: #D9EEFF;
            --hole-fg: #0F3B5E;
            --hole-bar: #1D4ED8;
            --crack-bg: #FFE5C4;
            --crack-fg: #592D05;
            --crack-bar: #B45309;
        }

        html, body, .stApp, [class*="css"] {
            font-family: var(--ui-font);
            margin: 0;
        }

        .stApp {
            background-color: var(--ui-bg);
            color: var(--ui-ink);
        }

        .block-container,
        [data-testid="stMainBlockContainer"] {
            max-inline-size: 760px;
            padding-block-start: clamp(3.5rem, 6vw, 5rem) !important;
            padding-block-end: 2.5rem;
            padding-inline: clamp(0.9rem, 3vw, 1.5rem);
        }

        [data-testid="stHeader"] {
            background: transparent;
        }

        .stMarkdown, label {
            color: var(--ui-ink);
            font-family: var(--ui-font);
            overflow-wrap: break-word;
        }

        .app-header {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.4rem 1rem;
            margin-block-end: 1rem;
        }

        .app-header h1 {
            margin: 0;
            padding: 0;
            font-size: clamp(1.4rem, 1.1rem + 1.2vw, 1.9rem);
            font-weight: 700;
            line-height: 1.2;
            letter-spacing: -0.02em;
            color: var(--ui-ink);
            text-wrap: balance;
        }

        .app-subtitle {
            margin: 0.25rem 0 0 0;
            font-size: 0.92rem;
            font-weight: 500;
            line-height: 1.45;
            color: var(--ui-muted);
            text-wrap: pretty;
        }

        .sesi-panel {
            container: sesi / inline-size;
            margin-block-end: 1.15rem;
        }

        .sesi-total-card {
            background-color: var(--ui-hero-bg);
            color: var(--ui-hero-ink);
            border-radius: 18px;
            padding: 1rem 1.15rem;
            margin-block-end: 0.7rem;
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 0.5rem 1rem;
            font-variant-numeric: tabular-nums;
        }

        .sesi-total-label {
            font-size: 0.85rem;
            font-weight: 600;
            line-height: 1.35;
            color: var(--ui-hero-ink);
            margin: 0;
        }

        .sesi-total-catatan {
            font-size: 0.8rem;
            font-weight: 500;
            line-height: 1.35;
            color: var(--ui-hero-ink);
            margin: 0.15rem 0 0 0;
            opacity: 0.9;
        }

        .sesi-total-angka {
            font-size: clamp(1.5rem, 1.2rem + 1.1vw, 2rem);
            font-weight: 700;
            line-height: 1.1;
            letter-spacing: -0.02em;
            color: var(--ui-hero-ink);
            margin: 0;
        }

        .sesi-grid {
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 0.65rem;
        }

        .sesi-pill {
            border-radius: 16px;
            padding: 0.85rem 0.9rem;
            min-inline-size: 0;
            font-variant-numeric: tabular-nums;
        }

        .sesi-pill-normal {
            background-color: var(--norm-bg);
            color: var(--norm-fg);
        }

        .sesi-pill-berlubang {
            background-color: var(--hole-bg);
            color: var(--hole-fg);
        }

        .sesi-pill-retak {
            background-color: var(--crack-bg);
            color: var(--crack-fg);
        }

        .sesi-pill-label {
            display: block;
            font-size: 0.8125rem;
            font-weight: 600;
            line-height: 1.3;
            margin-block-end: 0.35rem;
        }

        .sesi-pill-angka {
            display: block;
            font-size: clamp(1.3rem, 1.05rem + 0.9vw, 1.65rem);
            font-weight: 700;
            line-height: 1.15;
            letter-spacing: -0.02em;
        }

        @container sesi (inline-size < 310px) {
            .sesi-grid {
                grid-template-columns: 1fr;
            }
        }

        [data-testid="stFileUploader"] {
            background-color: var(--ui-card);
            border: 1px solid var(--ui-border);
            border-radius: 18px;
            padding: 0.95rem 1rem;
        }

        [data-testid="stFileUploader"] label p {
            font-size: 0.95rem;
            font-weight: 600;
            color: var(--ui-ink);
        }

        [data-testid="stFileUploaderDropzone"] {
            background-color: var(--ui-bg);
            border: 1.5px dashed var(--ui-control-border);
            border-radius: 14px;
            padding: 0.9rem;
        }

        [data-testid="stFileUploaderDropzoneInstructions"] {
            color: var(--ui-ink);
        }

        [data-testid="stFileUploaderDropzoneInstructions"] small {
            color: var(--ui-muted);
        }

        [data-testid="stFileUploaderDropzone"] button,
        [data-testid="stBaseButton-secondary"] {
            min-block-size: 44px;
            border-radius: 10px;
            font-family: var(--ui-font);
            font-weight: 600;
            font-size: 0.92rem;
            background-color: #2563EB;
            color: #FFFFFF !important;
            border: 1px solid #1D4ED8;
            box-shadow: 0 1px 2px rgba(20, 22, 30, 0.08);
            cursor: pointer;
            padding-inline: 1.15rem;
            padding-block: 0.5rem;
        }

        [data-testid="stFileUploaderDropzone"] button *,
        [data-testid="stBaseButton-secondary"] * {
            color: #FFFFFF !important;
        }

        [data-testid="stFileUploaderDropzone"] button:hover,
        [data-testid="stBaseButton-secondary"]:hover {
            background-color: #1D4ED8;
            color: #FFFFFF !important;
            border-color: #1E40AF;
        }

        [data-testid="stFileUploaderDropzone"] button:active,
        [data-testid="stBaseButton-secondary"]:active {
            background-color: #1E40AF;
            color: #FFFFFF !important;
            border-color: #1E40AF;
        }

        [data-testid="stFileUploaderDeleteBtn"] button {
            min-block-size: 44px;
            min-inline-size: 44px;
            color: var(--ui-ink);
            background-color: transparent;
            border: none;
            box-shadow: none;
        }

        [data-testid="stFileUploader"] button:focus-visible,
        button:focus-visible,
        [tabindex]:focus-visible {
            outline: 3px solid var(--ui-accent) !important;
            outline-offset: 2px !important;
        }

        .kosong-box {
            background-color: var(--ui-card);
            border: 1px solid var(--ui-border);
            border-radius: 18px;
            padding: 1.15rem 1.2rem;
            margin-block-start: 0.9rem;
            color: var(--ui-ink);
        }

        .kosong-box strong {
            display: block;
            font-size: 1rem;
            font-weight: 700;
            line-height: 1.3;
            margin-block-end: 0.25rem;
            color: var(--ui-ink);
        }

        .kosong-box p {
            margin: 0;
            font-size: 0.9rem;
            line-height: 1.45;
            color: var(--ui-muted);
            text-wrap: pretty;
        }

        .hasil-kartu {
            border-radius: 18px;
            padding: 1.15rem 1.25rem;
            margin: 0.9rem 0 1rem 0;
            font-variant-numeric: tabular-nums;
        }

        .hasil-good {
            background-color: var(--norm-bg);
            color: var(--norm-fg);
        }

        .hasil-defect {
            background-color: var(--crack-bg);
            color: var(--crack-fg);
        }

        .hasil-label-status {
            display: inline-block;
            font-size: 0.78rem;
            font-weight: 700;
            line-height: 1.2;
            padding: 0.25rem 0.65rem;
            border-radius: 10px;
            background-color: rgba(255, 255, 255, 0.72);
            color: inherit;
            margin-block-end: 0.5rem;
        }

        .hasil-judul {
            font-size: clamp(1.35rem, 1.05rem + 1.2vw, 1.85rem);
            font-weight: 700;
            line-height: 1.2;
            letter-spacing: -0.02em;
            margin: 0 0 0.3rem 0;
            text-wrap: balance;
        }

        .hasil-rincian {
            font-size: 0.94rem;
            font-weight: 500;
            color: inherit;
            margin: 0;
            line-height: 1.45;
            text-wrap: pretty;
        }

        [data-testid="stImage"] {
            background-color: var(--ui-card);
            border: 1px solid var(--ui-border);
            border-radius: 16px;
            padding: 0.65rem;
        }

        [data-testid="stImage"] img {
            border-radius: 10px;
            max-inline-size: 100%;
            block-size: auto;
            display: block;
        }

        [data-testid="stImageCaption"] {
            font-size: 0.82rem;
            font-weight: 600;
            color: var(--ui-muted);
            padding-block-start: 0.45rem;
        }

        .rincian-card {
            background-color: var(--ui-card);
            border: 1px solid var(--ui-border);
            border-radius: 18px;
            padding: 1.05rem 1.15rem;
            margin-block-start: 0.9rem;
            font-variant-numeric: tabular-nums;
        }

        .rincian-heading {
            display: flex;
            flex-wrap: wrap;
            align-items: baseline;
            justify-content: space-between;
            gap: 0.35rem 0.75rem;
            margin-block-end: 0.85rem;
        }

        .rincian-heading h2 {
            margin: 0;
            font-size: 1.08rem;
            font-weight: 700;
            line-height: 1.25;
            color: var(--ui-ink);
        }

        .rincian-top {
            font-size: 0.84rem;
            font-weight: 600;
            color: var(--ui-muted);
        }

        .rincian-list {
            list-style: none;
            margin: 0;
            padding: 0;
            display: flex;
            flex-direction: column;
            gap: 0.75rem;
        }

        .rincian-item {
            padding-block-start: 0.75rem;
            border-block-start: 1px solid var(--ui-border);
        }

        .rincian-item:first-child {
            padding-block-start: 0;
            border-block-start: none;
        }

        .rincian-row {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 0.75rem;
            margin-block-end: 0.4rem;
        }

        .rincian-nama-grup {
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            gap: 0.45rem;
            min-inline-size: 0;
        }

        .rincian-nama {
            font-size: 0.94rem;
            font-weight: 600;
            color: var(--ui-ink);
        }

        .rincian-tag {
            font-size: 0.76rem;
            font-weight: 600;
            padding: 0.15rem 0.5rem;
            border-radius: 8px;
        }

        .tag-good {
            background-color: var(--norm-bg);
            color: var(--norm-fg);
        }

        .tag-berlubang {
            background-color: var(--hole-bg);
            color: var(--hole-fg);
        }

        .tag-retak {
            background-color: var(--crack-bg);
            color: var(--crack-fg);
        }

        .rincian-persen {
            font-size: 0.94rem;
            font-weight: 700;
            color: var(--ui-ink);
            white-space: nowrap;
        }

        .bar-track {
            inline-size: 100%;
            block-size: 8px;
            background-color: var(--ui-bg);
            border-radius: 999px;
            overflow: clip;
        }

        .bar-fill {
            block-size: 100%;
            border-radius: 999px;
        }

        .bar-normal { background-color: var(--norm-bar); }
        .bar-berlubang { background-color: var(--hole-bar); }
        .bar-retak { background-color: var(--crack-bar); }

        @media (max-width: 520px) {
            .sesi-total-card {
                padding: 0.9rem 1rem;
            }
            .sesi-pill {
                padding: 0.75rem 0.7rem;
            }
            .hasil-kartu,
            .rincian-card,
            [data-testid="stFileUploader"] {
                padding: 0.9rem 0.95rem;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.001ms !important;
                transition-duration: 0.001ms !important;
            }
        }

        @media (forced-colors: active) {
            .sesi-total-card,
            .sesi-pill,
            .hasil-kartu,
            .rincian-card,
            .kosong-box {
                border: 1px solid CanvasText;
            }
            .bar-track {
                border: 1px solid CanvasText;
            }
            .bar-fill {
                background-color: Highlight;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _inisialisasi_statistik_sesi() -> None:
    # riwayat: {id_berkas: probabilitas semua biji pada foto itu}. Hitungan sesi dihitung ulang dari sini
    # setiap kali ambang diubah, sehingga angka di ringkasan selalu sama dengan keputusan yang ditampilkan.
    if "riwayat" not in st.session_state:
        st.session_state["riwayat"] = {}
    if "analisis_terakhir" not in st.session_state:
        st.session_state["analisis_terakhir"] = None
    if "id_diabaikan" not in st.session_state:
        st.session_state["id_diabaikan"] = set()    # foto yang sudah ada saat hitungan diatur ulang


def _hitung_statistik_sesi(konfig: dict, ambang_good: float, ambang_yakin: float) -> dict:
    semua = []
    for probs in st.session_state["riwayat"].values():
        semua.extend(putuskan(probs, konfig["class_names"], ambang_good, ambang_yakin))
    return ringkas_keputusan(semua)


def _render_statistik_sesi(slot: st.delta_generator.DeltaGenerator, statistik: dict) -> None:
    catatan = f'<p class="sesi-total-catatan">Ragu (periksa manual): {statistik["ragu"]} biji</p>'
    slot.markdown(
        f"""
        <section class="sesi-panel" aria-label="Ringkasan pengujian sesi ini">
            <div class="sesi-total-card">
                <div>
                    <p class="sesi-total-label">Total Pengujian</p>
                    {catatan}
                </div>
                <p class="sesi-total-angka">{statistik['total']} biji</p>
            </div>
            <div class="sesi-grid">
                <article class="sesi-pill sesi-pill-normal">
                    <span class="sesi-pill-label">Normal</span>
                    <span class="sesi-pill-angka">{statistik['normal']}</span>
                </article>
                <article class="sesi-pill sesi-pill-berlubang">
                    <span class="sesi-pill-label">Berlubang</span>
                    <span class="sesi-pill-angka">{statistik['berlubang']}</span>
                </article>
                <article class="sesi-pill sesi-pill-retak">
                    <span class="sesi-pill-label">Retak</span>
                    <span class="sesi-pill-angka">{statistik['retak']}</span>
                </article>
            </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _tampilkan_hasil_foto(hasil_analisis: dict, keputusan: list[dict]) -> None:
    ringkas = ringkas_keputusan(keputusan)
    n = ringkas["total"]

    if n == 0:
        kelas_kartu, label_status = "hasil-defect", "OBJEK TIDAK TERDETEKSI"
        judul = "Tidak ada biji terdeteksi"
        rincian = "Gunakan latar polos terang dengan cahaya merata, beri jarak antarbiji, dan jauhkan biji dari tepi foto."
    else:
        bersih = ringkas["defect"] == 0 and ringkas["ragu"] == 0
        kelas_kartu = "hasil-good" if bersih else "hasil-defect"
        label_status = "✓ SEMUA MUTU BAIK" if bersih else "! ADA BIJI CACAT ATAU RAGU"
        judul = f"{n} biji terdeteksi"
        rincian = f"Good {ringkas['good']} | Defect {ringkas['defect']} | Ragu {ringkas['ragu']}"
    st.markdown(
        f"""
        <section class="hasil-kartu {kelas_kartu}" role="status">
            <div class="hasil-label-status">{label_status}</div>
            <div class="hasil-judul">{html.escape(judul)}</div>
            <p class="hasil-rincian">{html.escape(rincian)}</p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    info = hasil_analisis["info"]
    if hasil_analisis["terpotong"]:
        st.warning(f"Biji terlalu banyak; hanya {MAKS_BIJI} biji pertama yang diproses.")
    if n and 0 < info["ukuran_median_px"] < UKURAN_BIJI_MIN_PX:
        st.warning(
            f"Biji tampak kecil di foto (sekitar {info['ukuran_median_px']:.0f} piksel). "
            "Dekatkan kamera atau unggah foto resolusi penuh, karena model dilatih dengan biji yang lebih besar."
        )
    if info["dipisah"]:
        st.info(f"{info['dipisah']} biji yang bersentuhan dipisahkan otomatis. Beri jarak antarbiji agar hitungan lebih andal.")
    if info["tepi_diabaikan"]:
        st.info(f"{info['tepi_diabaikan']} objek di tepi foto diabaikan karena terpotong. Geser biji ke tengah bila itu biji.")
    if any(hasil_analisis["bersinggungan"]):
        nomor = ", ".join(str(i + 1) for i, b in enumerate(hasil_analisis["bersinggungan"]) if b)
        st.info(f"Biji nomor {nomor} sangat dekat dengan biji lain, sehingga potongannya memuat bagian biji tetangga. "
                "Prediksinya kurang andal.")
    if not n:
        return

    st.image(gambar_anotasi(hasil_analisis, keputusan),
             caption="Hasil deteksi: hijau Good, merah Defect, abu-abu Ragu", width="stretch")

    import pandas as pd
    tabel = pd.DataFrame([{
        "No": k["no"], "Status": k["status"], "Jenis": k["jenis"],
        "Keyakinan": f"{k['yakin'] * 100:.0f}%", "Peluang Good": f"{k['p_good'] * 100:.0f}%",
        "Dekat biji lain": "ya" if b else "",
    } for k, b in zip(keputusan, hasil_analisis["bersinggungan"])])
    st.dataframe(tabel, hide_index=True, width="stretch")

    with st.expander("Lihat potongan tiap biji (masukan model)"):
        kolom = st.columns(4)
        for i, (arr, k) in enumerate(zip(hasil_analisis["crops"], keputusan)):
            with kolom[i % 4]:
                st.image(arr, caption=f"{k['no']}. {k['status']} ({k['yakin'] * 100:.0f}%)", width="stretch")


def main() -> None:
    st.set_page_config(
        page_title="Klasifikasi Kualitas Biji Kopi",
        layout="centered",
    )
    _terapkan_gaya_antarmuka()
    _inisialisasi_statistik_sesi()

    st.markdown(
        """
        <header class="app-header">
            <div>
                <h1>Klasifikasi Biji Kopi</h1>
                <p class="app-subtitle">Hitung dan uji mutu beberapa biji kopi dari satu foto</p>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    slot_statistik = st.empty()

    try:
        with st.spinner("Memuat model dan konfigurasi..."):
            model, konfig = muat_model_dan_konfigurasi()
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as err:
        st.error(f"Gagal memuat model: {err}")
        return
    except Exception as err:
        st.error(f"Terjadi kesalahan saat menyiapkan model: {err}")
        return

    with st.sidebar:
        st.header("Pengaturan keputusan")
        ambang_good = st.slider(
            "Ambang Good (peluang Good minimal)", 0.30, 0.90, float(konfig["ambang_good"]), 0.05,
            help="Biji dinyatakan Good bila peluang Good minimal sebesar ini. Nilai 0,50 dipakai saat validasi.")
        ambang_yakin = st.slider(
            "Ambang keyakinan (di bawahnya: Ragu)", 0.50, 0.99, float(BATAS_KEYAKINAN_RENDAH), 0.01,
            help="Biji dengan keyakinan di bawah ambang ini tidak diputuskan otomatis dan perlu diperiksa manual. "
                 "Pada validasi silang, ambang 0,80 menahan sekitar 9% biji dan menurunkan cacat yang lolos dari 7,8% menjadi 4,5%.")
        if st.button("Atur ulang hitungan sesi"):
            terakhir = st.session_state["analisis_terakhir"]
            st.session_state["riwayat"] = {}
            if terakhir is not None:                 # foto yang sedang tampil tidak dihitung ulang
                st.session_state["id_diabaikan"].add(terakhir[0])

    def segarkan_statistik() -> None:
        _render_statistik_sesi(slot_statistik, _hitung_statistik_sesi(konfig, ambang_good, ambang_yakin))

    tab_unggah, tab_kamera = st.tabs(["Unggah foto", "Kamera"])
    with tab_unggah:
        berkas = st.file_uploader(
            "Unggah atau ambil foto biji kopi",
            type=["jpg", "jpeg", "png", "webp", "heic"],
            help="Format JPG, JPEG, PNG, WEBP, atau HEIC. Di ponsel, pilih kamera bawaan agar resolusi penuh. Foto tidak disimpan.",
        )
    with tab_kamera:
        foto_kamera = st.camera_input(
            "Potret langsung", help="Resolusi kamera peramban biasanya lebih rendah. Untuk hasil terbaik, unggah foto dari kamera bawaan.")
    sumber = berkas or foto_kamera

    if sumber is None:
        segarkan_statistik()
        st.markdown(
            """
            <div class="kosong-box">
                <strong>Belum ada foto diuji</strong>
                <p>Sebar beberapa biji kopi (sekitar 4 sampai 13) di atas kertas polos terang. Beri jarak antarbiji,
                jauhkan dari tepi foto, lalu potret tegak lurus dari atas dengan cahaya merata.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    try:
        data_bytes = sumber.getvalue()
        if not data_bytes:
            raise ValueError("File yang diunggah kosong.")
        id_berkas = getattr(sumber, "file_id", None) or (
            f"{sumber.name}:{len(data_bytes)}:{hashlib.blake2b(data_bytes, digest_size=8).hexdigest()}"
        )
        terakhir = st.session_state["analisis_terakhir"]
        if terakhir is not None and terakhir[0] == id_berkas:
            hasil_analisis = terakhir[1]
        else:
            with st.spinner("Mendeteksi biji dan menjalankan prediksi..."):
                hasil_analisis = analisis_foto(data_bytes, getattr(sumber, "name", "kamera.jpg"), model, konfig)
            st.session_state["analisis_terakhir"] = (id_berkas, hasil_analisis)
        if id_berkas not in st.session_state["id_diabaikan"]:
            st.session_state["riwayat"][id_berkas] = hasil_analisis["probs"]
    except (ValueError, RuntimeError) as err:
        segarkan_statistik()
        st.error(str(err))
        return
    except Exception as err:
        segarkan_statistik()
        st.error(f"Terjadi kesalahan saat memproses foto: {err}")
        return

    segarkan_statistik()
    keputusan = putuskan(hasil_analisis["probs"], konfig["class_names"], ambang_good, ambang_yakin)
    _tampilkan_hasil_foto(hasil_analisis, keputusan)


if __name__ == "__main__":
    main()
