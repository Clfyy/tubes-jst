"""Membangun laporan Word Tugas Besar JST dari hasil eksperimen.

Laporan hanya memakai angka yang benar-benar dihasilkan train.py
(results/summary.json dan results/experiments_*.csv). Nama anggota
kedua kelompok belum diketahui, sehingga disediakan placeholder yang
jelas untuk diisi sebelum pengumpulan.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
REPORT_DIR = ROOT / "report"
REPORT_PATH = REPORT_DIR / "Laporan_Tugas_Besar_JST_Hafizd_Ammar_Buana.docx"


def fmt(x: float, digits: int = 4) -> str:
    return f"{x:.{digits}f}".replace(".", ",")


def pct(x: float, digits: int = 2) -> str:
    return f"{x * 100:.{digits}f}%".replace(".", ",")


def ribuan(n: int) -> str:
    """Format bilangan bulat dengan pemisah ribuan titik."""
    return f"{n:,}".replace(",", ".")


def set_cell_shading(cell, color: str) -> None:
    shading = OxmlElement("w:shd")
    shading.set(qn("w:fill"), color)
    shading.set(qn("w:val"), "clear")
    cell._tc.get_or_add_tcPr().append(shading)


def add_table(doc: Document, headers: list[str], rows: list[list[str]],
              font_size: int = 9) -> None:
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    # Ulangi baris judul bila tabel terpotong halaman.
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    table.rows[0]._tr.get_or_add_trPr().append(tbl_header)
    for i, header in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = header
        set_cell_shading(cell, "D9E2F3")
        for paragraph in cell.paragraphs:
            paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
            for run in paragraph.runs:
                run.bold = True
                run.font.size = Pt(font_size)
                run.font.name = "Times New Roman"
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            for paragraph in cells[i].paragraphs:
                for run in paragraph.runs:
                    run.font.size = Pt(font_size)
                    run.font.name = "Times New Roman"
    doc.add_paragraph()


def add_caption(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(text)
    run.font.size = Pt(10)
    run.font.name = "Times New Roman"
    run.italic = True


def add_image(doc: Document, path: Path, caption: str,
              width_cm: float = 13.5) -> None:
    if not path.exists():
        return
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.add_run().add_picture(str(path), width=Cm(width_cm))
    add_caption(doc, caption)


def add_page_number_footer(doc: Document) -> None:
    section = doc.sections[0]
    footer = section.footer
    paragraph = footer.paragraphs[0]
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run()
    field_begin = OxmlElement("w:fldChar")
    field_begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = "PAGE"
    field_end = OxmlElement("w:fldChar")
    field_end.set(qn("w:fldCharType"), "end")
    run._r.append(field_begin)
    run2 = paragraph.add_run()
    run2._r.append(instr)
    run3 = paragraph.add_run()
    run3._r.append(field_end)
    for r in paragraph.runs:
        r.font.size = Pt(10)
        r.font.name = "Times New Roman"


def draw_architecture_diagram(path: Path) -> None:
    """Diagram MLP 11-64-32-1 (neuron digambar sebagian)."""
    layers = [("Input\n11 fitur", 11, 7), ("Hidden 1\nDense 64\nBatchNorm, ReLU\nDropout 0,30", 64, 8),
              ("Hidden 2\nDense 32\nBatchNorm, ReLU\nDropout 0,20", 32, 7),
              ("Output\n1 neuron\nsigmoid", 1, 1)]
    fig, ax = plt.subplots(figsize=(8.6, 4.8))
    ax.axis("off")
    positions = []
    for li, (label, total, shown) in enumerate(layers):
        x = li * 2.4
        ys = np.linspace(0, 6, shown) if shown > 1 else np.array([3.0])
        positions.append([(x, y) for y in ys])
        for y in ys:
            circle = plt.Circle((x, y), 0.24, color="#3b6ea5", ec="white", zorder=3)
            ax.add_patch(circle)
        if total > shown:
            ax.text(x, 6.55, "⋮", ha="center", va="center", fontsize=16)
        ax.text(x, -0.85, label, ha="center", va="top", fontsize=9)
    for li in range(len(layers) - 1):
        for x1, y1 in positions[li]:
            for x2, y2 in positions[li + 1]:
                ax.plot([x1 + 0.24, x2 - 0.24], [y1, y2],
                        color="#b8c7dd", linewidth=0.45, zorder=1)
    ax.set_xlim(-0.8, 8.0)
    ax.set_ylim(-2.1, 7.1)
    ax.set_title("Arsitektur MLP utama pada dataset Fitness (11-64-32-1)\n"
                 "Dataset Body Performance: input 12 fitur, output softmax 4 kelas",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=170)
    plt.close(fig)


def draw_class_distribution(path: Path, summary: dict) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.2))
    for ax, key in zip(axes, ["fitness", "body"]):
        dist = summary[key]["class_distribution"]
        ax.bar(list(dist.keys()), list(dist.values()), color="#3b6ea5")
        ax.set_title(summary[key]["label"], fontsize=9)
        ax.set_ylabel("Jumlah data")
        ax.tick_params(axis="x", rotation=18)
        ax.grid(axis="y", alpha=0.3)
        for i, value in enumerate(dist.values()):
            ax.text(i, value, f"{value:,}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def experiment_rows(df: pd.DataFrame) -> list[list[str]]:
    rows = []
    for _, r in df.iterrows():
        rows.append([
            r["stage"], r["config"],
            f"{fmt(r['selection_f1_mean'])} ± {fmt(r['selection_f1_std'])}",
            fmt(r["accuracy_mean"]), fmt(r["roc_auc_mean"]),
            f"{int(r['params_total']):,}".replace(",", "."),
            fmt(r["train_time_s_mean"], 2),
        ])
    return rows


def best_in_stage(df: pd.DataFrame, stage: str) -> pd.Series:
    return df[df["stage"] == stage].sort_values(
        "selection_f1_mean", ascending=False).iloc[0]


def main() -> None:
    summary = json.loads((RESULTS / "summary.json").read_text(encoding="utf-8"))
    exp = {key: pd.read_csv(RESULTS / f"experiments_{key}.csv")
           for key in ["fitness", "body"]}
    fit, body = summary["fitness"], summary["body"]
    draw_architecture_diagram(RESULTS / "architecture_diagram.png")
    draw_class_distribution(RESULTS / "class_distribution.png", summary)
    REPORT_DIR.mkdir(exist_ok=True)

    doc = Document()
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.5)
    section.bottom_margin = Cm(2.5)
    section.left_margin = Cm(3.0)
    section.right_margin = Cm(2.5)
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)
    style.paragraph_format.line_spacing = 1.5
    style.paragraph_format.space_after = Pt(6)
    style.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size in [("Heading 1", 14), ("Heading 2", 12), ("Heading 3", 12)]:
        heading = doc.styles[name]
        heading.font.name = "Times New Roman"
        heading.font.size = Pt(size)
        heading.font.bold = True
        heading.font.color.rgb = RGBColor(0, 0, 0)
    add_page_number_footer(doc)

    # ---------------- Sampul ----------------
    for _ in range(3):
        doc.add_paragraph()
    for text, size, bold in [
            ("TUGAS BESAR", 16, True),
            ("JARINGAN SYARAF TIRUAN", 16, True),
            ("", 12, False),
            ("Implementasi Arsitektur Multilayer Perceptron untuk Klasifikasi "
             "Kebugaran dan Performa Tubuh", 13, True),
            ("", 12, False),
            ("IFB-351 Jaringan Syaraf Tiruan Kelas AA", 12, False),
            ("Dosen Pengampu: Dr. Jasman Pardede", 12, False)]:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(text)
        run.font.size = Pt(size)
        run.font.name = "Times New Roman"
        run.bold = bold
    for _ in range(2):
        doc.add_paragraph()
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = paragraph.add_run(
        "Disusun oleh:\n"
        "1. Hafizd Ammar Buana (15-2023-094)\n"
        "2. [Nama anggota kedua] ([NIM anggota kedua])")
    run.font.size = Pt(12)
    run.font.name = "Times New Roman"
    for _ in range(3):
        doc.add_paragraph()
    for text in ["Program Studi S1 Informatika",
                 "Fakultas Teknologi Industri",
                 "Institut Teknologi Nasional Bandung",
                 "2026"]:
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = paragraph.add_run(text)
        run.font.size = Pt(12)
        run.font.name = "Times New Roman"
        run.bold = True
    doc.add_page_break()

    # ---------------- Bab I ----------------
    doc.add_heading("BAB I PENDAHULUAN", level=1)
    doc.add_heading("1.1 Latar Belakang", level=2)
    doc.add_paragraph(
        "Jaringan Syaraf Tiruan (JST) merupakan model komputasi yang "
        "terinspirasi dari cara kerja jaringan saraf biologis dan mampu "
        "mempelajari hubungan non-linear antara variabel masukan dan "
        "keluaran melalui proses pelatihan. Salah satu arsitektur JST yang "
        "paling mendasar adalah Multilayer Perceptron (MLP), yaitu jaringan "
        "feedforward dengan satu atau lebih hidden layer yang dilatih "
        "menggunakan algoritma backpropagation. MLP sesuai untuk data "
        "tabular karena setiap fitur diperlakukan sebagai masukan numerik "
        "dan hubungan antarfitur dipelajari melalui bobot pada setiap layer.")
    doc.add_paragraph(
        "Tugas Besar ini dikerjakan oleh kelompok beranggotakan dua orang "
        "dengan dua dataset publik dari Kaggle. Dataset pertama adalah "
        "Fitness Classification Dataset (Synthetic), yaitu data kesehatan "
        "dan gaya hidup sintetis untuk klasifikasi biner status kebugaran "
        "(is_fit). Dataset kedua adalah Body Performance Data, yaitu data "
        "pengukuran fisik dan hasil tes kebugaran untuk klasifikasi kelas "
        "performa tubuh A, B, C, dan D. Laporan ini membahas arsitektur "
        "MLP yang menjadi tanggung jawab penulis pertama dan mengujinya "
        "pada kedua dataset kelompok, sedangkan arsitektur anggota kedua "
        "dibahas pada bagian kelompok dan digabungkan pada pembahasan "
        "akhir.")
    doc.add_paragraph(
        "Permasalahan utama yang dikaji adalah bagaimana menentukan "
        "konfigurasi arsitektur MLP yang memberikan performa terbaik, "
        "serta bagaimana fungsi aktivasi, optimizer, fungsi loss, dan "
        "regularisasi memengaruhi performa tersebut. Selain akurasi, "
        "penelitian ini juga memperhatikan jumlah parameter dan waktu "
        "eksekusi karena arsitektur yang baik tidak hanya akurat, tetapi "
        "juga efisien. Aplikasi akhir dilengkapi antarmuka GUI berbasis "
        "Streamlit agar model dapat digunakan untuk prediksi secara "
        "interaktif.")
    doc.add_heading("1.2 Rumusan Masalah", level=2)
    for text in [
            "Bagaimana arsitektur MLP yang paling sesuai untuk klasifikasi "
            "pada dataset Fitness dan Body Performance?",
            "Bagaimana pengaruh ukuran hidden layer, fungsi aktivasi, "
            "optimizer, regularisasi, dan label smoothing pada loss "
            "terhadap performa model?",
            "Bagaimana pengaruh arsitektur terhadap jumlah parameter dan "
            "waktu eksekusi?",
            "Bagaimana model yang telah dilatih dapat disajikan dalam "
            "aplikasi GUI berbasis Streamlit?"]:
        doc.add_paragraph(text, style="List Number")
    doc.add_heading("1.3 Tujuan", level=2)
    for text in [
            "Mengimplementasikan arsitektur MLP dan mengujinya pada kedua "
            "dataset kelompok.",
            "Menentukan konfigurasi terbaik berdasarkan eksperimen "
            "cross-validation yang terukur.",
            "Menganalisis pengaruh aktivasi, optimizer, loss, dan "
            "regularisasi terhadap performa, jumlah parameter, dan waktu "
            "eksekusi.",
            "Membangun aplikasi Streamlit untuk prediksi kebugaran dan "
            "kelas performa tubuh."]:
        doc.add_paragraph(text, style="List Number")
    doc.add_heading("1.4 Batasan Masalah", level=2)
    for text in [
            "Kelompok beranggotakan dua orang dan menggunakan dua dataset "
            "publik, sesuai penyesuaian jumlah anggota kelompok.",
            "Laporan ini berfokus pada arsitektur MLP penulis pertama; "
            "arsitektur anggota kedua menjadi bahan pembahasan kelompok "
            "pada Subbab 4.6.",
            "Dataset Fitness bersifat sintetis, sehingga modelnya tidak "
            "dimaksudkan sebagai alat diagnosis atau penilaian medis.",
            "Implementasi JST ditulis langsung dengan NumPy agar tahapan "
            "forward propagation, backpropagation, BatchNormalization, "
            "Dropout, dan optimizer dapat diperiksa secara eksplisit."]:
        doc.add_paragraph(text, style="List Number")

    # ---------------- Bab II ----------------
    doc.add_heading("BAB II TINJAUAN PUSTAKA", level=1)
    doc.add_heading("2.1 Multilayer Perceptron", level=2)
    doc.add_paragraph(
        "Multilayer Perceptron (MLP) adalah jaringan saraf feedforward "
        "yang terdiri atas input layer, satu atau lebih hidden layer, dan "
        "output layer. Setiap neuron menghitung kombinasi linear dari "
        "keluaran layer sebelumnya, menambahkan bias, lalu menerapkan "
        "fungsi aktivasi non-linear. Tanpa fungsi aktivasi non-linear, "
        "tumpukan layer linear hanya setara dengan satu transformasi "
        "linear sehingga tidak mampu memodelkan hubungan yang kompleks. "
        "Pelatihan dilakukan dengan backpropagation, yaitu menghitung "
        "gradien fungsi loss terhadap setiap bobot menggunakan aturan "
        "rantai, kemudian memperbarui bobot berlawanan arah gradien.")
    doc.add_heading("2.2 Fungsi Aktivasi", level=2)
    doc.add_paragraph(
        "Penelitian ini membandingkan tiga fungsi aktivasi pada hidden "
        "layer. ReLU, f(x) = max(0, x), sederhana dan membantu mengurangi "
        "masalah vanishing gradient. Tanh menghasilkan keluaran pada "
        "rentang -1 sampai 1 dan berpusat di nol, tetapi dapat jenuh pada "
        "nilai masukan yang besar. Sigmoid menghasilkan keluaran 0 sampai "
        "1 dan dahulu banyak digunakan, tetapi turunan maksimumnya hanya "
        "0,25 sehingga gradien mudah mengecil pada jaringan yang dalam. "
        "Pada output layer digunakan sigmoid untuk klasifikasi biner dan "
        "softmax untuk klasifikasi multikelas agar keluaran dapat "
        "diinterpretasikan sebagai probabilitas.")
    doc.add_heading("2.3 BatchNormalization dan Dropout", level=2)
    doc.add_paragraph(
        "BatchNormalization menormalisasi aktivasi setiap mini-batch "
        "menggunakan rata-rata dan varians batch, kemudian menggeser dan "
        "menskalakannya dengan parameter gamma dan beta yang dipelajari. "
        "Teknik ini membuat pelatihan lebih stabil dan tidak terlalu "
        "sensitif terhadap skala fitur maupun inisialisasi bobot. Dropout "
        "mematikan sebagian neuron secara acak selama pelatihan sehingga "
        "jaringan tidak bergantung berlebihan pada neuron tertentu dan "
        "risiko overfitting berkurang. Pada saat inferensi Dropout tidak "
        "digunakan dan BatchNormalization memakai statistik berjalan yang "
        "terkumpul selama pelatihan.")
    doc.add_heading("2.4 Optimizer AdamW", level=2)
    doc.add_paragraph(
        "Adam menggabungkan momentum dan penyesuaian learning rate "
        "adaptif berdasarkan momen pertama dan kedua gradien. AdamW "
        "memperbaiki cara Adam menangani regularisasi bobot dengan "
        "memisahkan weight decay dari pembaruan berbasis gradien "
        "(decoupled weight decay), sehingga penyusutan bobot terjadi "
        "secara seragam dan tidak ikut diskalakan oleh gradien adaptif. "
        "Penelitian ini membandingkan AdamW dengan Adam dan SGD "
        "momentum untuk melihat pengaruh optimizer terhadap performa dan "
        "kecepatan pelatihan.")
    doc.add_heading("2.5 Fungsi Loss dan Metrik Evaluasi", level=2)
    doc.add_paragraph(
        "Untuk klasifikasi biner digunakan binary cross-entropy, "
        "sedangkan untuk klasifikasi multikelas digunakan categorical "
        "cross-entropy. Keduanya menghukum prediksi probabilitas yang "
        "jauh dari label sebenarnya. Sebagai variasi loss diuji pula "
        "label smoothing, yaitu melunakkan target 0 dan 1 agar model "
        "tidak terlalu percaya diri. Performa diukur dengan akurasi, "
        "precision, recall, F1-score, ROC-AUC, dan log loss. F1-score "
        "dijadikan kriteria utama pemilihan konfigurasi karena "
        "mempertimbangkan precision dan recall sekaligus; pada dataset "
        "Body Performance digunakan F1 makro agar keempat kelas "
        "diperlakukan setara.")

    # ---------------- Bab III ----------------
    doc.add_heading("BAB III DATASET DAN METODOLOGI", level=1)
    doc.add_heading("3.1 Dataset", level=2)
    doc.add_paragraph(
        "Kedua dataset merupakan dataset publik dari Kaggle dan "
        "berlisensi CC0. Ringkasannya ditunjukkan pada Tabel 3.1 dan "
        "distribusi kelasnya pada Gambar 3.1.")
    add_table(doc,
              ["Dataset", "Jumlah data", "Fitur awal", "Target", "Jenis tugas"],
              [["Fitness Classification (Synthetic)", "2.000", "10",
                "is_fit (0/1)", "Klasifikasi biner"],
               ["Body Performance", "13.393", "11", "class (A/B/C/D)",
                "Klasifikasi multikelas"]])
    add_caption(doc, "Tabel 3.1 Ringkasan dataset kelompok")
    add_image(doc, RESULTS / "class_distribution.png",
              "Gambar 3.1 Distribusi kelas kedua dataset", 14.5)
    doc.add_paragraph(
        "Dataset Fitness berisi umur, tinggi badan, berat badan, detak "
        "jantung istirahat, tekanan darah sistolik, jam tidur, kualitas "
        "nutrisi, indeks aktivitas, status merokok, dan jenis kelamin. "
        "Target is_fit bernilai 1 untuk fit dan 0 untuk tidak fit, "
        "dengan distribusi 799 data fit (39,95%) dan 1.201 data tidak "
        "fit (60,05%). Dataset ini sengaja dibuat menyerupai data nyata "
        "yang berantakan: kolom smokes memiliki tipe campur (0, 1, "
        "\"yes\", \"no\"), sleep_hours memiliki 160 nilai kosong (8%), "
        "dan weight_kg mengandung outlier sampai 250 kg.")
    doc.add_paragraph(
        "Dataset Body Performance berisi umur, jenis kelamin, tinggi "
        "badan, berat badan, persentase lemak tubuh, tekanan darah "
        "diastolik dan sistolik, kekuatan genggaman, sit and bend "
        "forward, jumlah sit-up, dan broad jump. Targetnya adalah kelas "
        "performa A (terbaik) sampai D dengan distribusi yang hampir "
        "seimbang, masing-masing sekitar 3.348 data. Terdapat nilai 0 "
        "yang tidak masuk akal secara fisiologis pada tekanan darah, "
        "kekuatan genggaman, dan broad jump, sehingga diperlakukan "
        "sebagai nilai hilang.")
    doc.add_heading("3.2 Preprocessing", level=2)
    doc.add_paragraph(
        "Tahapan preprocessing yang diterapkan adalah sebagai berikut. "
        "Pertama, kolom smokes diseragamkan menjadi biner dan jenis "
        "kelamin di-encode menjadi gender_m (1 untuk laki-laki, 0 untuk "
        "perempuan). Kedua, ditambahkan fitur BMI dari tinggi dan berat "
        "badan sebagai feature engineering, sehingga dataset Fitness "
        "memiliki 11 fitur masukan dan Body Performance 12 fitur "
        "masukan. Ketiga, nilai kosong diimputasi dengan median. "
        "Keempat, outlier fitur numerik dibatasi (clipping) pada "
        "persentil 1 dan 99. Kelima, fitur numerik distandardisasi "
        "menggunakan mean dan standar deviasi. Seluruh statistik "
        "preprocessing hanya dihitung dari data training, kemudian "
        "diterapkan ke data validation dan test, sehingga tidak terjadi "
        "kebocoran informasi (data leakage). Statistik yang sama disimpan "
        "dalam berkas JSON dan dipakai kembali oleh aplikasi Streamlit.")
    doc.add_heading("3.3 Arsitektur yang Diusulkan", level=2)
    doc.add_paragraph(
        "Arsitektur utama yang diusulkan adalah MLP dua hidden layer "
        "dengan 64 dan 32 neuron, BatchNormalization, aktivasi ReLU, dan "
        "Dropout 0,30 pada hidden layer pertama serta 0,20 pada hidden "
        "layer kedua. Diagramnya ditunjukkan pada Gambar 3.2 dan "
        "rincian setiap layer pada Tabel 3.2.")
    add_image(doc, RESULTS / "architecture_diagram.png",
              "Gambar 3.2 Diagram arsitektur MLP utama", 15.0)
    add_table(doc,
              ["Layer", "Keluaran", "Parameter", "Keterangan"],
              [["Input", "11 fitur", "0",
                "Fitur hasil preprocessing dataset Fitness"],
               ["Dense 64", "64", "768",
                "(11 + 1) x 64 bobot dan bias"],
               ["BatchNormalization", "64", "256",
                "128 terlatih (gamma, beta), 128 statistik berjalan"],
               ["ReLU + Dropout 0,30", "64", "0",
                "Aktivasi non-linear dan regularisasi"],
               ["Dense 32", "32", "2.080", "(64 + 1) x 32 bobot dan bias"],
               ["BatchNormalization", "32", "128",
                "64 terlatih, 64 statistik berjalan"],
               ["ReLU + Dropout 0,20", "32", "0",
                "Aktivasi non-linear dan regularisasi"],
               ["Dense output sigmoid", "1", "33",
                "Probabilitas kelas fit"],
               ["Total", "-", "3.265", "3.073 parameter terlatih"]])
    add_caption(doc, "Tabel 3.2 Rincian layer MLP 64-32 pada dataset Fitness")
    doc.add_paragraph(
        "Pada dataset Body Performance arsitektur yang sama diadaptasi "
        "menjadi 12 fitur masukan dan 4 neuron output softmax, dengan "
        "total 3.428 parameter (3.236 terlatih). Ukuran 64-32 dipilih "
        "sebagai titik tengah: cukup besar untuk mempelajari interaksi "
        "antarfitur, tetapi tidak sebesar 128-64 yang parameternya "
        "berlebihan untuk 2.000 data Fitness yang ber-noise. CNN tidak "
        "dipilih karena data tabular tidak memiliki pola spasial seperti "
        "gambar, dan RNN/LSTM tidak dipilih karena data tidak berbentuk "
        "urutan waktu. Perceptron satu layer juga tidak memadai karena "
        "hubungan fitur terhadap target bersifat non-linear.")
    doc.add_heading("3.4 Alur Program dan Desain Eksperimen", level=2)
    doc.add_paragraph(
        "Program bekerja dalam alur berikut: membaca dataset CSV, "
        "melakukan feature engineering dan encoding, membagi data secara "
        "stratified menjadi 80% training dan 20% test, menjalankan "
        "eksperimen cross-validation pada data training, melatih model "
        "final dari konfigurasi terbaik, mengevaluasinya satu kali pada "
        "data test, lalu menyimpan model, preprocessor, tabel hasil, dan "
        "grafik. Aplikasi Streamlit memuat model dan preprocessor "
        "tersebut untuk melakukan prediksi dari masukan pengguna.")
    doc.add_paragraph(
        "Eksperimen dilakukan secara bertahap dengan stratified 5-fold "
        "cross-validation pada data training. Pada setiap fold, 15% data "
        "fold-training digunakan sebagai validation untuk early stopping. "
        "Faktor yang diubah satu per satu adalah ukuran hidden layer "
        "(perceptron linear, 16, 32-16, 64-32, 128-64), fungsi aktivasi "
        "(ReLU, tanh, sigmoid), optimizer (AdamW, Adam, SGD momentum), "
        "regularisasi (tanpa Dropout, tanpa BatchNorm, tanpa keduanya), "
        "dan label smoothing 0,05 pada loss. Konfigurasi dengan F1-score "
        "cross-validation tertinggi dipilih sebagai model final. "
        "Pemilihan tidak menggunakan data test agar hasil test tetap "
        "menjadi ukuran generalisasi yang jujur. Bobot kelas dibuat "
        "seimbang (class weight balanced) untuk mengurangi bias terhadap "
        "kelas mayoritas pada dataset Fitness.")

    # ---------------- Bab IV ----------------
    doc.add_heading("BAB IV HASIL DAN PEMBAHASAN", level=1)
    for key, number in [("fitness", "4.1"), ("body", "4.2")]:
        result = summary[key]
        df = exp[key]
        doc.add_heading(f"{number} Hasil Eksperimen {result['label']}", level=2)
        doc.add_paragraph(
            f"Data training berjumlah {ribuan(result['n_train'])} data dan "
            f"data test {ribuan(result['n_test'])} data. Hasil "
            "cross-validation seluruh konfigurasi ditunjukkan pada tabel "
            "berikut. F1-score adalah kriteria utama pemilihan "
            "konfigurasi terbaik.")
        add_table(doc,
                  ["Tahap", "Konfigurasi", "F1 CV ± std", "Akurasi CV",
                   "ROC-AUC CV", "Parameter", "Waktu (s)"],
                  experiment_rows(df), font_size=8)
        add_caption(doc, f"Tabel {number} Hasil cross-validation "
                         f"{result['label']}")
        add_image(doc, RESULTS / f"experiment_f1_{key}.png",
                  f"Gambar {number} Perbandingan F1-score antar konfigurasi",
                  14.5)
        best = result["best_config"]["name"]
        main_cv = result["main_config_cv"]
        doc.add_paragraph(
            f"Konfigurasi terbaik berdasarkan cross-validation adalah "
            f"{best} dengan F1-score {fmt(result['best_cv']['f1_mean'])} "
            f"± {fmt(result['best_cv']['f1_std'])} dan akurasi "
            f"{pct(result['best_cv']['accuracy_mean'])}. Sebagai "
            f"pembanding, arsitektur utama MLP 64-32 memperoleh F1-score "
            f"{fmt(main_cv['f1_mean'])} ± {fmt(main_cv['f1_std'])} dengan "
            f"{ribuan(main_cv['params_total'])} parameter dan waktu "
            f"training rata-rata {fmt(main_cv['train_time_s_mean'], 2)} "
            "detik per fold.")

    fit_arch = best_in_stage(exp["fitness"], "Arsitektur")
    fit_act_rows = exp["fitness"][exp["fitness"]["stage"].isin(
        ["Arsitektur", "Aktivasi"])]
    body_arch = best_in_stage(exp["body"], "Arsitektur")
    doc.add_heading("4.3 Pengaruh Ukuran Arsitektur, Parameter, dan Waktu", level=2)
    doc.add_paragraph(
        f"Pada dataset Fitness, konfigurasi arsitektur terbaik adalah "
        f"{fit_arch['config']} dengan F1-score "
        f"{fmt(fit_arch['selection_f1_mean'])}. Seluruh ukuran MLP "
        "memberikan hasil yang berdekatan dan simpangan bakunya saling "
        "tumpang tindih, yang menunjukkan bahwa 2.000 data sintetis "
        "ber-noise memiliki batas performa yang tidak dapat dilewati "
        "hanya dengan memperbesar jaringan. Memperbesar hidden layer "
        "dari 32-16 menjadi 128-64 menambah parameter dan waktu "
        "training tanpa kenaikan F1 yang berarti, sehingga model yang "
        "lebih kecil lebih efisien dan lebih kecil risiko overfitting-nya. "
        f"Pada dataset Body Performance yang datanya jauh lebih banyak, "
        f"konfigurasi arsitektur terbaik adalah {body_arch['config']} "
        f"dengan F1 makro {fmt(body_arch['selection_f1_mean'])}, dan "
        "MLP secara jelas mengungguli perceptron linear karena hubungan "
        "pengukuran fisik terhadap kelas performa bersifat non-linear.")
    doc.add_heading("4.4 Pengaruh Aktivasi, Optimizer, Loss, dan Regularisasi",
                    level=2)
    for key in ["fitness", "body"]:
        df = exp[key]
        label = summary[key]["label"]
        relu = df[df["config"] == "MLP 64-32 (utama)"].iloc[0]
        tanh = df[df["config"] == "MLP 64-32 tanh"].iloc[0]
        sigmoid = df[df["config"] == "MLP 64-32 sigmoid"].iloc[0]
        adam = df[df["config"] == "MLP 64-32 Adam"].iloc[0]
        sgd = df[df["config"] == "MLP 64-32 SGD momentum"].iloc[0]
        no_dropout = df[df["config"] == "MLP 64-32 tanpa Dropout"].iloc[0]
        no_bn = df[df["config"] == "MLP 64-32 tanpa BatchNorm"].iloc[0]
        no_both = df[df["config"] ==
                     "MLP 64-32 tanpa Dropout & BatchNorm"].iloc[0]
        smoothing = df[df["config"] ==
                       "MLP 64-32 label smoothing 0,05"].iloc[0]
        doc.add_paragraph(
            f"Pada dataset {label}, aktivasi ReLU memperoleh F1 "
            f"{fmt(relu['selection_f1_mean'])}, tanh "
            f"{fmt(tanh['selection_f1_mean'])}, dan sigmoid "
            f"{fmt(sigmoid['selection_f1_mean'])}. Dari sisi optimizer, "
            f"AdamW memperoleh F1 {fmt(relu['selection_f1_mean'])}, Adam "
            f"{fmt(adam['selection_f1_mean'])}, dan SGD momentum "
            f"{fmt(sgd['selection_f1_mean'])}. Menghilangkan Dropout "
            f"mengubah F1 menjadi {fmt(no_dropout['selection_f1_mean'])}, "
            f"menghilangkan BatchNorm menjadi "
            f"{fmt(no_bn['selection_f1_mean'])}, dan menghilangkan "
            f"keduanya menjadi {fmt(no_both['selection_f1_mean'])}, "
            f"sedangkan label smoothing 0,05 menghasilkan F1 "
            f"{fmt(smoothing['selection_f1_mean'])}.")
    doc.add_paragraph(
        "Secara umum perbedaan aktivasi dan optimizer pada kedua dataset "
        "relatif kecil dibandingkan simpangan baku antar-fold, dan early "
        "stopping menghentikan pelatihan sebelum overfitting berlebihan. "
        "Pengaruh regularisasi berbeda pada kedua dataset. Pada dataset "
        "Fitness yang kecil dan ber-noise, menghilangkan Dropout atau "
        "BatchNorm menurunkan F1-score, sehingga kombinasi keduanya "
        "membantu generalisasi. Sebaliknya, pada dataset Body "
        "Performance yang jauh lebih besar, konfigurasi terbaik justru "
        "MLP 64-32 tanpa BatchNorm tetapi tetap memakai Dropout, "
        "sedangkan menghilangkan keduanya sekaligus menurunkan performa "
        "secara nyata. Temuan ini menunjukkan adanya interaksi "
        "regularisasi: pada data yang besar, BatchNorm dan Dropout "
        "bersamaan dapat menjadi regularisasi yang berlebihan, tetapi "
        "setidaknya satu mekanisme penstabil atau regularisasi tetap "
        "diperlukan. Label smoothing juga tidak konsisten: membantu "
        "pada Body Performance, tetapi menurunkan performa pada "
        "Fitness, sehingga loss standar tanpa label smoothing "
        "dipertahankan sebagai pilihan yang lebih sederhana. AdamW "
        "tetap dipilih sebagai optimizer utama karena performanya "
        "kompetitif dan weight decay-nya yang terpisah memberikan "
        "regularisasi bobot yang lebih terkendali.")

    doc.add_heading("4.5 Evaluasi Model Final pada Data Test", level=2)
    rows = []
    for key in ["fitness", "body"]:
        r = summary[key]
        m = r["test_metrics"]
        rows.append([r["label"], r["best_config"]["name"],
                     pct(m["accuracy"]), fmt(m["precision_macro"]),
                     fmt(m["recall_macro"]), fmt(m["selection_f1"]),
                     fmt(m["roc_auc"]), ribuan(r["params_total"]),
                     fmt(r["train_time_s"], 1)])
    add_table(doc,
              ["Dataset", "Konfigurasi final", "Akurasi", "Precision",
               "Recall", "F1", "ROC-AUC", "Parameter", "Training (s)"],
              rows, font_size=8)
    add_caption(doc, "Tabel 4.5 Hasil evaluasi model final pada data test")
    doc.add_paragraph(
        f"Log loss model final Fitness adalah "
        f"{fmt(fit['test_metrics']['log_loss'])} dengan waktu inferensi "
        f"{fmt(fit['inference_ms_per_1000'], 1)} ms per 1.000 data, "
        f"sedangkan log loss model final Body Performance adalah "
        f"{fmt(body['test_metrics']['log_loss'])} dengan waktu inferensi "
        f"{fmt(body['inference_ms_per_1000'], 1)} ms per 1.000 data. "
        "Kedua model sangat ringan untuk dijalankan pada aplikasi GUI.")
    for key in ["fitness", "body"]:
        r = summary[key]
        add_image(doc, RESULTS / f"training_curve_{key}.png",
                  f"Gambar 4.5 Kurva loss model final {r['label']}", 13.5)
        add_image(doc, RESULTS / f"confusion_matrix_{key}.png",
                  f"Gambar 4.6 Confusion matrix data test {r['label']}", 10.5)
    doc.add_paragraph(
        f"Model final Fitness mencapai akurasi test "
        f"{pct(fit['test_metrics']['accuracy'])} dengan F1-score "
        f"{fmt(fit['test_metrics']['selection_f1'])} dan ROC-AUC "
        f"{fmt(fit['test_metrics']['roc_auc'])}. Hasil ini berada pada "
        "kisaran wajar untuk dataset sintetis tersebut, yang memang "
        "dirancang ber-noise sehingga akurasi sempurna tidak realistis. "
        f"Model final Body Performance mencapai akurasi test "
        f"{pct(body['test_metrics']['accuracy'])} dengan F1 makro "
        f"{fmt(body['test_metrics']['selection_f1'])}. Kesalahan "
        "klasifikasi pada Body Performance umumnya terjadi pada kelas "
        "yang berdekatan, misalnya B tertukar dengan A atau C, karena "
        "kelas performa merupakan tingkatan yang berurutan dan batas "
        "antarkelas tidak tajam.")
    doc.add_heading("4.6 Aplikasi GUI Streamlit", level=2)
    doc.add_paragraph(
        "Aplikasi GUI dibangun dengan Streamlit dan terdiri atas empat "
        "halaman. Halaman Prediksi Fitness menerima masukan umur, tinggi, "
        "berat, detak jantung, tekanan darah, jam tidur, kualitas "
        "nutrisi, indeks aktivitas, status merokok, dan jenis kelamin, "
        "menghitung BMI secara otomatis, lalu menampilkan label fit atau "
        "tidak fit beserta probabilitasnya. Halaman Prediksi Body "
        "Performance menerima pengukuran fisik dan hasil tes kebugaran, "
        "lalu menampilkan kelas A-D beserta probabilitas setiap kelas. "
        "Halaman Arsitektur dan Hasil Eksperimen menampilkan konfigurasi "
        "final, metrik test, tabel cross-validation, dan grafik hasil. "
        "Halaman Dataset menampilkan sumber dan contoh isi kedua "
        "dataset. Model dan statistik preprocessing yang dimuat GUI sama "
        "persis dengan yang dihasilkan proses training.")
    doc.add_heading("4.7 Pembahasan Kelompok", level=2)
    doc.add_paragraph(
        "Bagian ini menggabungkan hasil arsitektur penulis pertama "
        "(MLP) dengan arsitektur anggota kedua. Tabel berikut diisi "
        "setelah hasil anggota kedua tersedia, kemudian dibahas "
        "arsitektur mana yang memberikan performa terbaik pada setiap "
        "dataset dan faktor apa yang paling memengaruhinya.")
    add_table(doc,
              ["Anggota", "Arsitektur", "F1 Fitness", "F1 Body Performance",
               "Parameter", "Waktu training"],
              [["Hafizd Ammar Buana", fit["best_config"]["name"] + " / " +
                body["best_config"]["name"],
                fmt(fit["test_metrics"]["selection_f1"]),
                fmt(body["test_metrics"]["selection_f1"]),
                f"{fit['params_total']:,} / {body['params_total']:,}"
                .replace(",", "."),
                f"{fmt(fit['train_time_s'], 1)} s / "
                f"{fmt(body['train_time_s'], 1)} s"],
               ["[Nama anggota kedua]", "[Arsitektur anggota kedua]",
                "[diisi]", "[diisi]", "[diisi]", "[diisi]"]],
              font_size=8)
    add_caption(doc, "Tabel 4.7 Perbandingan arsitektur kedua anggota kelompok")

    # ---------------- Bab V ----------------
    doc.add_heading("BAB V KESIMPULAN DAN SARAN", level=1)
    doc.add_heading("5.1 Kesimpulan", level=2)
    conclusions = [
        "Arsitektur yang paling sesuai untuk kedua dataset tabular "
        "kelompok adalah Multilayer Perceptron teregularisasi dengan "
        "Dropout dan optimizer AdamW. Arsitektur utama yang diusulkan "
        "adalah MLP 64-32 dengan BatchNormalization, dan konfigurasi "
        "final setiap dataset ditentukan dari hasil cross-validation: "
        "MLP 32-16 dengan BatchNorm dan Dropout untuk Fitness, serta "
        "MLP 64-32 dengan Dropout tanpa BatchNorm untuk Body "
        "Performance.",
        f"Pada dataset Fitness, konfigurasi terbaik adalah "
        f"{fit['best_config']['name']} dengan akurasi test "
        f"{pct(fit['test_metrics']['accuracy'])}, F1-score "
        f"{fmt(fit['test_metrics']['selection_f1'])}, dan ROC-AUC "
        f"{fmt(fit['test_metrics']['roc_auc'])}. Perbedaan antarukuran "
        "jaringan kecil karena data yang kecil dan ber-noise, sehingga "
        "model yang lebih ringkas lebih efisien.",
        f"Pada dataset Body Performance, konfigurasi terbaik adalah "
        f"{body['best_config']['name']} dengan akurasi test "
        f"{pct(body['test_metrics']['accuracy'])} dan F1 makro "
        f"{fmt(body['test_metrics']['selection_f1'])}. Data yang lebih "
        "banyak membuat keunggulan MLP atas model linear terlihat jelas.",
        "Fungsi aktivasi dan optimizer memengaruhi performa, tetapi "
        "perbedaannya relatif kecil pada penelitian ini. Kombinasi "
        "Dropout dan BatchNormalization membantu pada dataset Fitness "
        "yang kecil, sedangkan pada Body Performance yang besar "
        "Dropout saja memberikan hasil terbaik. Label smoothing tidak "
        "memberikan keuntungan yang konsisten pada kedua dataset.",
        "Memperbesar arsitektur menambah jumlah parameter dan waktu "
        "training, tetapi tidak selalu menaikkan performa. Oleh karena "
        "itu pemilihan arsitektur harus mempertimbangkan akurasi, "
        "jumlah parameter, dan waktu eksekusi secara bersamaan.",
        "Model final telah disajikan dalam aplikasi GUI Streamlit untuk "
        "prediksi kebugaran dan kelas performa tubuh secara interaktif.",
    ]
    for text in conclusions:
        doc.add_paragraph(text, style="List Number")
    doc.add_heading("5.2 Saran", level=2)
    for text in [
            "Menggunakan dataset kebugaran nyata yang lebih besar agar "
            "model dapat digeneralisasikan di luar data sintetis.",
            "Mencoba arsitektur tabular lain, misalnya residual MLP atau "
            "TabNet, serta membandingkannya dengan model non-JST seperti "
            "gradient boosting sebagai pembanding di luar cakupan JST.",
            "Melakukan pencarian hyperparameter yang lebih luas, termasuk "
            "learning rate, weight decay, dan tingkat Dropout, dengan "
            "cross-validation berulang untuk mengurangi varians hasil.",
            "Menambahkan penjelasan fitur yang paling berpengaruh pada "
            "GUI agar pengguna memahami alasan di balik prediksi."]:
        doc.add_paragraph(text, style="List Number")

    # ---------------- Daftar pustaka ----------------
    doc.add_heading("DAFTAR PUSTAKA", level=1)
    references = [
        "Darrige, M. (2025). Fitness Classification Dataset (Synthetic). "
        "Kaggle. https://www.kaggle.com/datasets/muhammedderric/"
        "fitness-classification-dataset-synthetic",
        "kukuroo3. (2022). Body Performance Data. Kaggle. "
        "https://www.kaggle.com/datasets/kukuroo3/body-performance-data",
        "Goodfellow, I., Bengio, Y., & Courville, A. (2016). Deep "
        "Learning. MIT Press.",
        "Ioffe, S., & Szegedy, C. (2015). Batch Normalization: "
        "Accelerating Deep Network Training by Reducing Internal "
        "Covariate Shift. Proceedings of the 32nd International "
        "Conference on Machine Learning, 448-456.",
        "Kingma, D. P., & Ba, J. (2015). Adam: A Method for Stochastic "
        "Optimization. Proceedings of the 3rd International Conference "
        "on Learning Representations.",
        "Loshchilov, I., & Hutter, F. (2019). Decoupled Weight Decay "
        "Regularization. Proceedings of the 7th International Conference "
        "on Learning Representations.",
        "Rumelhart, D. E., Hinton, G. E., & Williams, R. J. (1986). "
        "Learning Representations by Back-Propagating Errors. Nature, "
        "323, 533-536.",
        "Srivastava, N., Hinton, G., Krizhevsky, A., Sutskever, I., & "
        "Salakhutdinov, R. (2014). Dropout: A Simple Way to Prevent "
        "Neural Networks from Overfitting. Journal of Machine Learning "
        "Research, 15, 1929-1958.",
    ]
    for reference in references:
        paragraph = doc.add_paragraph(reference)
        paragraph.paragraph_format.left_indent = Cm(1.0)
        paragraph.paragraph_format.first_line_indent = Cm(-1.0)

    # ---------------- Lampiran ----------------
    doc.add_heading("LAMPIRAN", level=1)
    doc.add_heading("Lampiran 1. Cara Menjalankan Program", level=2)
    doc.add_paragraph(
        "Program dijalankan dari folder proyek dengan perintah berikut. "
        "Model final dan hasil eksperimen sudah disertakan, sehingga GUI "
        "dapat langsung dijalankan tanpa training ulang.")
    code = doc.add_paragraph()
    run = code.add_run(
        "python -m venv .venv\n"
        "pip install -r requirements.txt\n"
        "python train.py        # eksperimen dan training final\n"
        "streamlit run app.py   # menjalankan GUI")
    run.font.name = "Consolas"
    run.font.size = Pt(10)
    doc.add_heading("Lampiran 2. Struktur Berkas Pengumpulan", level=2)
    add_table(doc, ["Berkas/folder", "Keterangan"],
              [["data/", "Kedua dataset yang digunakan (CSV)"],
               ["src/data.py", "Pemuatan data dan preprocessing"],
               ["src/mlp.py",
                "Implementasi MLP: forward, backpropagation, BatchNorm, "
                "Dropout, optimizer"],
               ["train.py",
                "Eksperimen cross-validation dan training model final"],
               ["app.py", "GUI Streamlit"],
               ["models/",
                "Model final (.npz) dan statistik preprocessing (.json)"],
               ["results/",
                "Tabel eksperimen, grafik, dan ringkasan metrik"],
               ["report/", "Laporan Tugas Besar ini"],
               ["README.md", "Petunjuk menjalankan program"]])
    doc.add_paragraph(
        "Catatan pengumpulan: ganti placeholder nama dan NIM anggota "
        "kedua pada sampul serta lengkapi Tabel 4.7 dengan hasil "
        "arsitektur anggota kedua sebelum laporan dikumpulkan melalui "
        "tautan Google Drive masing-masing anggota.")

    doc.save(REPORT_PATH)
    print(f"Laporan tersimpan: {REPORT_PATH}")


if __name__ == "__main__":
    main()
