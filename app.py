from __future__ import annotations

import html
import io
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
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
BATAS_KEYAKINAN_RENDAH = 0.60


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
def cari_bbox_objek(im: Image.Image):
    """Mencari kotak (x0, y0, x1, y1) yang membungkus biji pada foto latar polos.
    Mengembalikan None bila biji tidak ditemukan."""
    W, H = im.size
    skala = max(1, min(W, H) // 300)
    kecil = np.asarray(im.reduce(skala), dtype=np.float32)
    h, w, _ = kecil.shape
    yy, xx = np.mgrid[0:h, 0:w]
    xx = xx / max(w - 1, 1) * 2 - 1
    yy = yy / max(h - 1, 1) * 2 - 1
    A = np.stack([np.ones_like(xx), xx, yy, xx * xx, xx * yy, yy * yy], -1).reshape(-1, 6).astype(np.float32)
    Y = kecil.reshape(-1, 3)
    pakai = np.ones(len(A), bool)
    batas = 20.0
    for _ in range(4):
        koef, *_ = np.linalg.lstsq(A[pakai], Y[pakai], rcond=None)
        d = np.linalg.norm(Y - A @ koef, axis=1)
        batas = max(20.0, 6.0 * float(np.median(d[pakai])))
        baru = d < batas
        if baru.sum() < 0.3 * len(A):
            break
        pakai = baru
    mask = (d > batas).reshape(h, w)
    mask = ndi.binary_opening(mask, structure=np.ones((3, 3)))
    mask = ndi.binary_closing(mask, structure=np.ones((5, 5)))
    lab, n = ndi.label(mask)
    if n == 0:
        return None
    luas = ndi.sum(mask, lab, index=range(1, n + 1))
    k = int(np.argmax(luas)) + 1
    if luas[k - 1] < 0.0005 * mask.size or luas[k - 1] > 0.5 * mask.size:
        return None
    ys, xs = np.where(lab == k)
    return (
        int(xs.min() * skala),
        int(ys.min() * skala),
        int((xs.max() + 1) * skala),
        int((ys.max() + 1) * skala),
    )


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


def _terapkan_gaya_antarmuka() -> None:
    """CSS ringkas untuk tampilan inspeksi kopi yang hangat, responsif, dan kontras tinggi."""
    st.markdown(
        """
        <style>
        :root {
            --kopi-bg: #FAF7F2;
            --kopi-surface: #F3EDE2;
            --kopi-border: #DED3C3;
            --kopi-ink: #1F1813;
            --kopi-muted: #5A4A3F;
            --kopi-accent: #7C4A21;
            --good-fg: #1B5E20;
            --good-bg: #E8F5E9;
            --good-border: #2E7D32;
            --defect-fg: #9B1C1C;
            --defect-bg: #FDECEC;
            --defect-border: #C62828;
        }

        .stApp {
            background-color: var(--kopi-bg);
            color: var(--kopi-ink);
        }

        .block-container {
            max-width: 920px;
            padding-top: clamp(1.25rem, 3vw, 2.25rem);
            padding-bottom: 2.5rem;
            padding-left: clamp(1rem, 3vw, 1.5rem);
            padding-right: clamp(1rem, 3vw, 1.5rem);
        }

        h1, h2, h3, p, li, label, .stMarkdown {
            color: var(--kopi-ink);
        }

        .kopi-header {
            border-bottom: 2px solid var(--kopi-border);
            padding-bottom: 0.9rem;
            margin-bottom: 1.15rem;
        }

        .kopi-header h1 {
            margin: 0 0 0.35rem 0;
            font-size: clamp(1.6rem, 3.2vw, 2.15rem);
            line-height: 1.2;
            letter-spacing: -0.015em;
            color: var(--kopi-ink);
        }

        .kopi-subjudul {
            margin: 0;
            font-size: 0.98rem;
            color: var(--kopi-muted);
            line-height: 1.45;
        }

        .kopi-petunjuk {
            background-color: var(--kopi-surface);
            border: 1px solid var(--kopi-border);
            border-left: 4px solid var(--kopi-accent);
            border-radius: 6px;
            padding: 0.85rem 1rem;
            margin-bottom: 1.25rem;
            color: var(--kopi-ink);
            font-size: 0.95rem;
            line-height: 1.5;
        }

        .kopi-petunjuk strong {
            color: var(--kopi-ink);
        }

        .hasil-kartu {
            border-radius: 8px;
            padding: 1.15rem 1.25rem;
            margin: 1rem 0 1.25rem 0;
            border: 1.5px solid;
            font-variant-numeric: tabular-nums;
        }

        .hasil-good {
            background-color: var(--good-bg);
            border-color: var(--good-border);
            color: var(--good-fg);
        }

        .hasil-defect {
            background-color: var(--defect-bg);
            border-color: var(--defect-border);
            color: var(--defect-fg);
        }

        .hasil-label-status {
            display: inline-block;
            font-size: 0.8rem;
            font-weight: 700;
            letter-spacing: 0.04em;
            padding: 0.2rem 0.55rem;
            border-radius: 4px;
            border: 1px solid currentColor;
            margin-bottom: 0.5rem;
        }

        .hasil-judul {
            font-size: clamp(1.5rem, 3.4vw, 2.1rem);
            font-weight: 700;
            line-height: 1.2;
            margin: 0 0 0.35rem 0;
        }

        .hasil-rincian {
            font-size: 1rem;
            font-weight: 500;
            margin: 0;
            line-height: 1.45;
        }

        .kosong-box {
            background-color: var(--kopi-surface);
            border: 1px dashed var(--kopi-accent);
            border-radius: 8px;
            padding: 1.25rem;
            margin-top: 0.75rem;
            color: var(--kopi-ink);
        }

        .kosong-box p {
            margin: 0.25rem 0;
            color: var(--kopi-muted);
        }

        [data-testid="stFileUploader"] button,
        [data-testid="stBaseButton-secondary"] {
            min-height: 44px;
            cursor: pointer;
        }

        [data-testid="stFileUploader"] button:focus-visible,
        button:focus-visible,
        [tabindex]:focus-visible {
            outline: 3px solid var(--kopi-accent) !important;
            outline-offset: 2px !important;
        }

        [data-testid="stImage"] img {
            border-radius: 6px;
            border: 1px solid var(--kopi-border);
            max-width: 100%;
            height: auto;
        }

        .tabel-prob {
            width: 100%;
            border-collapse: collapse;
            margin-top: 0.5rem;
            font-variant-numeric: tabular-nums;
            background-color: #FFFFFF;
            border: 1px solid var(--kopi-border);
        }

        .tabel-prob th,
        .tabel-prob td {
            text-align: left;
            padding: 0.6rem 0.8rem;
            border-bottom: 1px solid var(--kopi-border);
            color: var(--kopi-ink);
            font-size: 0.94rem;
        }

        .tabel-prob th {
            background-color: var(--kopi-surface);
            font-weight: 600;
        }

        .tabel-prob td.angka,
        .tabel-prob th.angka {
            text-align: right;
        }

        @media (max-width: 640px) {
            .hasil-kartu {
                padding: 1rem;
            }
            .tabel-prob th,
            .tabel-prob td {
                padding: 0.5rem 0.6rem;
                font-size: 0.88rem;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                animation-duration: 0.001ms !important;
                transition-duration: 0.001ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _tampilkan_grafik_probabilitas(daftar_kelas: list[dict]) -> None:
    urut = sorted(daftar_kelas, key=lambda x: x["probabilitas"], reverse=True)
    df = pd.DataFrame(
        [
            {
                "Kelas": item["nama_tampil"],
                "Kategori": item["kategori"],
                "Persen": round(item["probabilitas"] * 100.0, 2),
                "LabelPersen": f"{item['probabilitas'] * 100.0:.2f}%",
            }
            for item in urut
        ]
    )

    skala_warna = alt.Scale(
        domain=[KATEGORI_GOOD, KATEGORI_DEFECT],
        range=["#2E7D32", "#C62828"],
    )

    batang = (
        alt.Chart(df)
        .mark_bar(cornerRadiusEnd=4, height=28)
        .encode(
            x=alt.X(
                "Persen:Q",
                title="Probabilitas (%)",
                scale=alt.Scale(domain=[0, 100]),
            ),
            y=alt.Y("Kelas:N", sort=None, title=None),
            color=alt.Color("Kategori:N", scale=skala_warna, legend=None),
            tooltip=[
                alt.Tooltip("Kelas:N", title="Kelas"),
                alt.Tooltip("Kategori:N", title="Kategori"),
                alt.Tooltip("LabelPersen:N", title="Probabilitas"),
            ],
        )
    )

    teks = (
        alt.Chart(df)
        .mark_text(align="left", baseline="middle", dx=6, color="#1F1813", fontSize=12)
        .encode(
            x="Persen:Q",
            y=alt.Y("Kelas:N", sort=None),
            text="LabelPersen:N",
        )
    )

    grafik = (batang + teks).properties(height=max(140, 48 * len(df))).configure_view(
        strokeWidth=0
    ).configure_axis(
        labelColor="#1F1813",
        titleColor="#5A4A3F",
        gridColor="#E7DEC8",
    )

    st.altair_chart(grafik, width="stretch")

    baris_html = "".join(
        (
            f"<tr>"
            f"<td>{html.escape(item['nama_tampil'])}</td>"
            f"<td>{html.escape(item['kategori'])}</td>"
            f"<td class='angka'>{item['probabilitas'] * 100:.2f}%</td>"
            f"</tr>"
        )
        for item in urut
    )
    st.markdown(
        f"""
        <table class="tabel-prob" aria-label="Rincian probabilitas tiap kelas">
            <thead>
                <tr>
                    <th>Kelas rinci</th>
                    <th>Kategori mutu</th>
                    <th class="angka">Probabilitas</th>
                </tr>
            </thead>
            <tbody>{baris_html}</tbody>
        </table>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(
        page_title="Klasifikasi Kualitas Biji Kopi",
        layout="centered",
    )
    _terapkan_gaya_antarmuka()

    st.markdown(
        """
        <div class="kopi-header">
            <h1>Klasifikasi Kualitas Biji Kopi</h1>
            <p class="kopi-subjudul">
                Uji klasifikasi mutu biji kopi ke dalam kategori Good Beans atau Defect Beans dari satu foto biji.
            </p>
        </div>
        <div class="kopi-petunjuk">
            <strong>Petunjuk foto:</strong> satu biji, latar polos terang, cahaya merata.
        </div>
        """,
        unsafe_allow_html=True,
    )

    try:
        with st.spinner("Memuat model dan konfigurasi..."):
            model, konfig = muat_model_dan_konfigurasi()
    except (FileNotFoundError, ValueError, RuntimeError, json.JSONDecodeError) as err:
        st.error(f"Gagal memuat model: {err}")
        return
    except Exception as err:
        st.error(f"Terjadi kesalahan saat menyiapkan model: {err}")
        return

    sumber = st.radio(
        "Sumber foto",
        ["Kamera", "Unggah file"],
        horizontal=True,
        help="Kamera memotret langsung dari browser. Unggah file memakai foto yang sudah ada.",
    )
    if sumber == "Kamera":
        berkas = st.camera_input(
            "Arahkan kamera ke satu biji, lalu ambil foto",
            help="Foto diproses langsung di memori dan tidak disimpan ke disk.",
        )
        st.caption(
            "Foto dari kamera browser beresolusi lebih rendah daripada foto data latih. "
            "Bila hasilnya kurang yakin, potret dengan aplikasi kamera ponsel, lalu pilih "
            "'Unggah file' (di ponsel tersedia opsi 'Ambil foto')."
        )
    else:
        berkas = st.file_uploader(
            "Unggah foto biji kopi (JPG, JPEG, PNG, WEBP, atau HEIC)",
            type=["jpg", "jpeg", "png", "webp", "heic"],
            help="Foto diproses langsung di memori dan tidak disimpan ke disk. "
                 "Di ponsel, pilih 'Ambil foto' untuk memotret dengan kamera bawaan (resolusi penuh).",
        )

    if berkas is None:
        st.markdown(
            """
            <div class="kosong-box">
                <strong>Belum ada foto.</strong>
                <p>Ambil atau pilih satu foto biji kopi di atas untuk melihat hasil pemotongan masukan model, kategori mutu, dan probabilitas tiap kelas.</p>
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
    except (ValueError, RuntimeError) as err:
        st.error(str(err))
        return
    except Exception as err:
        st.error(f"Terjadi kesalahan saat memproses foto: {err}")
        return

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

    kelas_kartu = "hasil-good" if hasil["adalah_good"] else "hasil-defect"
    label_status = "MUTU BAIK" if hasil["adalah_good"] else "CACAT MUTU"
    st.markdown(
        f"""
        <div class="hasil-kartu {kelas_kartu}" role="status" aria-live="polite">
            <div class="hasil-label-status">{label_status}</div>
            <div class="hasil-judul">{html.escape(hasil['kategori'])} {hasil['prob_kategori'] * 100:.0f}%</div>
            <p class="hasil-rincian">{html.escape(hasil['ringkasan_teks'])}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if hasil["prob_kategori"] < BATAS_KEYAKINAN_RENDAH:
        st.warning("Keyakinan rendah, coba foto ulang")
    if konfig["crop_objek"] and crop_gagal:
        st.warning("Biji tidak terdeteksi, dipakai potongan tengah foto")

    st.subheader("Rincian kelas dan probabilitas")
    kelas_teratas = max(hasil["daftar_kelas"], key=lambda x: x["probabilitas"])
    st.write(
        f"Kelas rinci tertinggi: **{kelas_teratas['nama_tampil']}** "
        f"({kelas_teratas['probabilitas'] * 100:.2f}%)"
    )
    _tampilkan_grafik_probabilitas(hasil["daftar_kelas"])


if __name__ == "__main__":
    main()
