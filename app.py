from __future__ import annotations

import hashlib
import html
import io
import json
from pathlib import Path

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image, ImageOps, UnidentifiedImageError
from scipy import ndimage as ndi

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
    HEIF_TERSEDIA = True
except ImportError:
    HEIF_TERSEDIA = False


KATEGORI_GOOD = "Good Beans"
KATEGORI_DEFECT = "Defect Beans"
BATAS_KEYAKINAN_RENDAH = 0.90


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
        "crop_margin": float(cfg.get("crop_margin", 0.25)),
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


def potong_persegi(im: Image.Image, bbox, crop_margin: float) -> Image.Image:
    """Memotong kotak persegi di sekitar biji (ditambah margin). Tanpa bbox: persegi di tengah foto."""
    W, H = im.size
    if bbox is None:
        s, cx, cy = min(W, H), W / 2, H / 2
    else:
        x0, y0, x1, y1 = bbox
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        s = max(x1 - x0, y1 - y0) * (1 + 2 * crop_margin)
    s = int(min(max(s, 64), min(W, H)))
    left = int(round(min(max(cx - s / 2, 0), W - s)))
    top = int(round(min(max(cy - s / 2, 0), H - s)))
    return im.crop((left, top, left + s, top + s))


def muat_dan_potong(im: Image.Image, img_size: tuple[int, int], crop_margin: float) -> tuple[np.ndarray, bool]:
    """Menjalankan crop objek dan resize BICUBIC sesuai pipeline training."""
    bbox = cari_bbox_objek(im)
    im_potong = potong_persegi(im, bbox, crop_margin)
    im_resize = im_potong.resize((img_size[1], img_size[0]), Image.BICUBIC, reducing_gap=3.0)
    return np.asarray(im_resize, dtype=np.uint8), (bbox is None)

def normalize(img: tf.Tensor, model_name: str) -> tf.Tensor:
    if model_name.startswith("MobileNetV3"):
        return tf.cast(img, tf.float32)
    return tf.keras.applications.mobilenet_v2.preprocess_input(tf.cast(img, tf.float32))

def praproses_gambar(
    data_bytes: bytes,
    nama_file: str,
    konfig: dict,
) -> tuple[Image.Image, np.ndarray, bool]:
    """Membuka foto dari memori, EXIF transpose, RGB, crop bila aktif, dan resize."""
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

    img_size = konfig["img_size"]
    if konfig["crop_objek"]:
        arr_uint8, crop_gagal = muat_dan_potong(im_model, img_size, konfig["crop_margin"])
    else:
        img_t = tf.image.resize(
            np.asarray(im_model, dtype=np.uint8),
            img_size,
            method="bilinear",
            antialias=True,
        )
        arr_uint8 = tf.cast(tf.round(img_t), tf.uint8).numpy()
        crop_gagal = False

    # Foto asli untuk tampilan saja: diperkecil agar halaman ringan (foto 12 MP tidak dikirim utuh).
    im_tampil = im_tegak.copy()
    im_tampil.thumbnail((1000, 1000))
    return im_tampil, arr_uint8, crop_gagal


def prediksi_gambar(
    model: tf.keras.Model,
    arr_uint8: np.ndarray,
    konfig: dict,
) -> dict:
    """Menjalankan inferensi dan mengelompokkan probabilitas ke Good Beans vs Defect Beans."""
    batch = tf.expand_dims(arr_uint8, axis=0)
    masukan = normalize(batch, konfig["model_name"])
    probs = model(masukan, training=False).numpy()[0].astype(float)

    class_names = konfig["class_names"]
    daftar_kelas = []
    prob_good = 0.0
    prob_defect = 0.0

    for nama_mentah, prob in zip(class_names, probs):
        adalah_normal = "normal" in nama_mentah.lower()
        kategori_kelas = KATEGORI_GOOD if adalah_normal else KATEGORI_DEFECT
        if adalah_normal:
            prob_good += prob
        else:
            prob_defect += prob
        daftar_kelas.append(
            {
                "nama_mentah": nama_mentah,
                "nama_tampil": _format_nama_kelas(nama_mentah),
                "kategori": kategori_kelas,
                "probabilitas": prob,
            }
        )

    adalah_good = prob_good >= prob_defect
    kategori_utama = KATEGORI_GOOD if adalah_good else KATEGORI_DEFECT
    prob_utama = prob_good if adalah_good else prob_defect

    kontributor = sorted(
        [item for item in daftar_kelas if item["kategori"] == kategori_utama],
        key=lambda x: x["probabilitas"],
        reverse=True,
    )
    rincian_teks = ", ".join(
        f"{item['nama_tampil']} {item['probabilitas'] * 100:.0f}%"
        for item in kontributor
    )

    return {
        "kategori": kategori_utama,
        "adalah_good": adalah_good,
        "prob_kategori": prob_utama,
        "prob_good": prob_good,
        "prob_defect": prob_defect,
        "ringkasan_teks": f"{kategori_utama} {prob_utama * 100:.0f}% ({rincian_teks})",
        "daftar_kelas": daftar_kelas,
    }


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


def _inisialisasi_statistik_sesi() -> None:
    if "statistik_sesi" not in st.session_state:
        st.session_state["statistik_sesi"] = {
            "total": 0,
            "normal": 0,
            "berlubang": 0,
            "retak": 0,
        }
    if "berkas_tercatat" not in st.session_state:
        st.session_state["berkas_tercatat"] = set()

    if "id_berkas_terakhir" not in st.session_state:
        st.session_state["id_berkas_terakhir"] = None


def _catat_hasil_sesi(id_berkas: str, hasil: dict) -> None:
    tercatat = st.session_state["berkas_tercatat"]

    if id_berkas in tercatat:
        return

    statistik = st.session_state["statistik_sesi"]
    statistik["total"] += 1

    kelas = max(
        hasil["daftar_kelas"],
        key=lambda x: x["probabilitas"]
    )

    kunci = _kunci_kelas(kelas["nama_mentah"])

    if kunci in statistik:
        statistik[kunci] += 1

    tercatat.add(id_berkas)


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


def _render_statistik_sesi(slot: st.delta_generator.DeltaGenerator, statistik: dict) -> None:
    slot.markdown(
        f"""
        <section class="sesi-panel" aria-label="Ringkasan pengujian sesi ini">
            <div class="sesi-total-card">
                <div>
                    <p class="sesi-total-label">Total Pengujian</p>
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


def _tampilkan_rincian_probabilitas(daftar_kelas: list[dict]) -> None:
    urut = sorted(daftar_kelas, key=lambda x: x["probabilitas"], reverse=True)
    teratas = urut[0]
    label_teratas = _label_ringkas_kelas(teratas["nama_mentah"])

    item_html = []
    for item in urut:
        kunci = _kunci_kelas(item["nama_mentah"])
        nama_ringkas = html.escape(_label_ringkas_kelas(item["nama_mentah"]))
        kategori = html.escape(item["kategori"])
        persen = max(0.0, min(100.0, item["probabilitas"] * 100.0))

        if kunci == "normal":
            tag_cls, bar_cls = "tag-good", "bar-normal"
        elif kunci == "berlubang":
            tag_cls, bar_cls = "tag-berlubang", "bar-berlubang"
        else:
            tag_cls, bar_cls = "tag-retak", "bar-retak"

        item_html.append(
            f'<li class="rincian-item">'
            f'<div class="rincian-row">'
            f'<div class="rincian-nama-grup">'
            f'<span class="rincian-nama">{nama_ringkas}</span>'
            f'<span class="rincian-tag {tag_cls}">{kategori}</span>'
            f'</div>'
            f'<span class="rincian-persen">{persen:.2f}%</span>'
            f'</div>'
            f'<div class="bar-track" role="progressbar" aria-label="{nama_ringkas}" '
            f'aria-valuenow="{persen:.1f}" aria-valuemin="0" aria-valuemax="100">'
            f'<div class="bar-fill {bar_cls}" style="width: {persen:.2f}%;"></div>'
            f'</div>'
            f'</li>'
        )

    st.markdown(
        f"""
        <section class="rincian-card" aria-label="Rincian probabilitas kelas">
            <div class="rincian-heading">
                <h2>Rincian kelas</h2>
                <span class="rincian-top">Tertinggi: {html.escape(label_teratas)} ({teratas['probabilitas'] * 100:.2f}%)</span>
            </div>
            <ul class="rincian-list">
                {"".join(item_html)}
            </ul>
        </section>
        """,
        unsafe_allow_html=True,
    )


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
                <p class="app-subtitle">Uji mutu satu biji kopi dari foto</p>
            </div>
        </header>
        """,
        unsafe_allow_html=True,
    )

    slot_statistik = st.empty()
    _render_statistik_sesi(slot_statistik, st.session_state["statistik_sesi"])

    try:
        with st.spinner("Memuat model dan konfigurasi..."):
            model, konfig = muat_model_dan_konfigurasi()
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as err:
        st.error(f"Gagal memuat model: {err}")
        return
    except Exception as err:
        st.error(f"Terjadi kesalahan saat menyiapkan model: {err}")
        return

    berkas = st.file_uploader(
        "Unggah atau ambil foto biji kopi",
        type=["jpg", "jpeg", "png", "webp", "heic"],
        help="Format JPG, JPEG, PNG, WEBP, atau HEIC. Di ponsel, pilih kamera bawaan. Foto tidak disimpan.",
    )

    if berkas is None:
        st.session_state["id_berkas_terakhir"] = None
        st.markdown(
            """
            <div class="kosong-box">
                <strong>Belum ada foto diuji</strong>
                <p>Pilih satu foto biji kopi dengan latar polos dan cahaya merata.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        return

    try:
        with st.spinner("Memproses foto dan menjalankan prediksi..."):
            data_bytes = berkas.getvalue()
            if not data_bytes:
                raise ValueError("File yang diunggah kosong.")
            im_asli, arr_model, crop_gagal = praproses_gambar(data_bytes, berkas.name, konfig)
            hasil = prediksi_gambar(model, arr_model, konfig)
            id_berkas = getattr(berkas, "file_id", None) or (
                f"{berkas.name}:{len(data_bytes)}:{hashlib.blake2b(data_bytes, digest_size=8).hexdigest()}"
            )
            _catat_hasil_sesi(id_berkas, hasil)
            _render_statistik_sesi(slot_statistik, st.session_state["statistik_sesi"])
    except (ValueError, RuntimeError) as err:
        st.error(str(err))
        return
    except Exception as err:
        st.error(f"Terjadi kesalahan saat memproses foto: {err}")
        return


    ambang = BATAS_KEYAKINAN_RENDAH
    crop_berhasil = not (konfig["crop_objek"] and crop_gagal)

    diterima = (
        hasil["prob_kategori"] >= ambang
        and crop_berhasil
    )

    if diterima:
        kelas_kartu = "hasil-good" if hasil["adalah_good"] else "hasil-defect"
        label_status = "✓ MUTU BAIK" if hasil["adalah_good"] else "! CACAT MUTU"
        judul = f"{hasil['kategori']} {hasil['prob_kategori'] * 100:.1f}%"
        rincian = hasil["ringkasan_teks"]

    else:
        kelas_kartu = "hasil-defect"
        label_status = "PERLU PEMERIKSAAN ULANG"

        if crop_gagal:
            judul = "Objek tidak terdeteksi"
            rincian = "Silakan unggah ulang foto dengan biji kopi terlihat jelas."
        else:
            judul = "Keyakinan prediksi rendah"
            rincian = (
                f"Prediksi sementara: {hasil['kategori']} "
                f"({hasil['prob_kategori'] * 100:.1f}%). "
                "Silakan foto ulang atau periksa secara manual."
            )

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

    if not diterima:
        st.warning(
            "Hasil belum diterima sebagai klasifikasi final. "
            "Lakukan pemeriksaan ulang."
        )


    tinggi, lebar = konfig["img_size"]
    kol_asli, kol_model = st.columns(2)
    with kol_asli:
        st.image(im_asli, caption="Foto asli", width="stretch")
    with kol_model:
        st.image(
            arr_model,
            caption=f"Masukan model ({tinggi}x{lebar})",
            width="stretch",
        )

    _tampilkan_rincian_probabilitas(hasil["daftar_kelas"])


if __name__ == "__main__":
    main()
