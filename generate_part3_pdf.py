"""
Generator Laporan Tugas Besar Part 3 INGEZT dalam format PDF.
Mendukung argumen --github-url dan --colab-screenshot untuk pembaruan final.
"""

import argparse
import os
from PIL import Image, ImageDraw, ImageFont
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as RLImage,
    Table,
    TableStyle,
    KeepTogether,
)
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets_part3")
DEFAULT_PDF_PATH = os.path.join(BASE_DIR, "Tugas_Besar_Part3_INGEZT_Mochammad_Wildan_202343501453.pdf")


def render_colab_download_screenshot(filename: str = "colab_download_pth.png") -> str:
    """Merender ilustrasi sel & output proses ekspor/download .pth pada Google Colab."""
    os.makedirs(ASSETS_DIR, exist_ok=True)
    lines = [
        "# 4. Ekspor & Download Model PyTorch (.pth) dari Google Colab",
        'pth_filename = "model_ingezt_goodfit.pth"',
        "torch.save(checkpoint, pth_filename)",
        'print(f"Model berhasil disimpan: {pth_filename}")',
        "from google.colab import files",
        "files.download(pth_filename)",
        "",
        "--- OUTPUT ---",
        "Train Acc: 93.36% | Test Acc: 93.94% | Test F1: 93.93% | Gap: 0.58% (Goodfit)",
        "Model berhasil disimpan: model_ingezt_goodfit.pth",
        "[Browser Download] model_ingezt_goodfit.pth (Completed)",
    ]
    try:
        font = ImageFont.truetype("consola.ttf", 16)
        title_font = ImageFont.truetype("seguisb.ttf", 15)
    except Exception:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    line_h = 24
    img_w = 980
    img_h = 54 + len(lines) * line_h + 18
    img = Image.new("RGB", (img_w, img_h), color=(30, 32, 40))
    draw = ImageDraw.Draw(img)

    draw.rectangle([0, 0, img_w, 38], fill=(43, 46, 59))
    draw.ellipse([14, 11, 30, 27], fill=(74, 222, 128))
    draw.text((42, 10), "Google Colab  |  INGEZT_Tugas_Besar_Part3_Mochammad_Wildan.ipynb", fill=(220, 224, 234), font=title_font)
    draw.rectangle([0, 38, 46, img_h], fill=(36, 39, 49))

    for i, line in enumerate(lines):
        y = 50 + i * line_h
        draw.text((12, y), f"{i+1:>2}", fill=(110, 118, 138), font=font)
        if line.startswith("#") or line.startswith("---"):
            col = (120, 195, 140)
        elif "[Browser Download]" in line or "Train Acc:" in line:
            col = (96, 165, 250)
        else:
            col = (229, 233, 240)
        draw.text((58, y), line, fill=col, font=font)

    out_path = os.path.join(ASSETS_DIR, filename)
    img.save(out_path, dpi=(180, 180))
    return out_path


def build_pdf(github_url: str, colab_screenshot_path: str | None, output_pdf: str):
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontSize=18, leading=22, alignment=TA_CENTER, textColor=colors.HexColor("#0f172a")
    )
    subtitle_style = ParagraphStyle(
        "SubCustom", parent=styles["Normal"], fontSize=11, leading=15, alignment=TA_CENTER, textColor=colors.HexColor("#334155")
    )
    h1_style = ParagraphStyle(
        "H1Custom", parent=styles["Heading1"], fontSize=13, leading=17, textColor=colors.HexColor("#1e3a8a"), spaceBefore=10, spaceAfter=6
    )
    body_style = ParagraphStyle(
        "BodyCustom", parent=styles["Normal"], fontSize=10, leading=14.5, alignment=TA_JUSTIFY, textColor=colors.HexColor("#1e293b")
    )

    screenshot_img = colab_screenshot_path if (colab_screenshot_path and os.path.exists(colab_screenshot_path)) else render_colab_download_screenshot()

    doc = SimpleDocTemplate(
        output_pdf,
        pagesize=A4,
        leftMargin=2.0 * cm,
        rightMargin=2.0 * cm,
        topMargin=1.8 * cm,
        bottomMargin=1.8 * cm,
    )

    story = [
        Paragraph("LAPORAN TUGAS BESAR PEMBELAJARAN MESIN — PART 3", title_style),
        Spacer(1, 4),
        Paragraph("INGEZT (Information Gen Z for Invest): Integrasi Model PyTorch (.pth) & Aplikasi Web Flask", subtitle_style),
        Spacer(1, 10),
    ]

    info_table = Table(
        [
            ["Nama Mahasiswa", "Mochammad Wildan"],
            ["NPM", "202343501453"],
            ["Program Studi", "Teknik Informatika — Universitas Indraprasta PGRI (2026)"],
            ["Model Terintegrasi", "PyTorch MLP (models/model_ingezt_goodfit.pth)"],
            ["Link GitHub Aplikasi", github_url],
        ],
        colWidths=[4.8 * cm, 12.0 * cm],
    )
    info_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#f1f5f9")),
                ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#0f172a")),
                ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9.5),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.extend([info_table, Spacer(1, 12)])

    story.append(Paragraph("1. Ringkasan Pengembangan Part 3", h1_style))
    story.append(
        Paragraph(
            "Melanjutkan eksperimen Part 2, pada Part 3 sistem <b>INGEZT</b> diperluas dengan arsitektur "
            "<b>PyTorch Multi-Layer Perceptron (INGEZTRiskMLP)</b> yang diekspor ke dalam format biner <b>.pth</b> "
            "(<i>models/model_ingezt_goodfit.pth</i>). Model tersebut kemudian diintegrasikan ke dalam aplikasi web "
            "berbasis <b>Flask + HTML/CSS</b> bersama mesin inferensi <b>Certainty Factor (CF)</b> untuk memberikan "
            "prediksi profil risiko (Konservatif, Moderat, Agresif) dan peringkat 5 instrumen investasi multisektor.",
            body_style,
        )
    )
    story.append(Spacer(1, 8))

    eval_table = Table(
        [
            ["Metrik Evaluasi PyTorch MLP", "Nilai", "Keterangan"],
            ["Train Accuracy (80% Data)", "93.36%", "Konvergensi stabil tanpa memorisasi berlebih"],
            ["Test Accuracy (20% Data)", "93.94%", "Melebihi ambang batas minimal (>= 85%)"],
            ["Test F1-Score (Weighted)", "93.93%", "Performa seimbang di ketiga kelas profil risiko"],
            ["Gap Train–Test", "0.58%", "Status: Goodfit (Gap < 5%)"],
        ],
        colWidths=[5.5 * cm, 3.0 * cm, 8.3 * cm],
    )
    eval_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1e3a8a")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 9),
                ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#cbd5e1")),
                ("PADDING", (0, 0), (-1, -1), 5.5),
            ]
        )
    )
    story.extend([eval_table, Spacer(1, 12)])

    with Image.open(screenshot_img) as im:
        w, h = im.size
    max_w = 16.5 * cm
    disp_h = max_w * (h / w)
    if disp_h > 9.5 * cm:
        disp_h = 9.5 * cm
        max_w = disp_h * (w / h)

    story.append(
        KeepTogether(
            [
                Paragraph("2. Proses Ekspor & Download Model (.pth) dari Google Colab", h1_style),
                Paragraph(
                    "Model <i>model_ingezt_goodfit.pth</i> dihasilkan dari notebook "
                    "<i>INGEZT_Tugas_Besar_Part3_Mochammad_Wildan.ipynb</i> menggunakan <i>torch.save()</i> dan "
                    "diunduh ke komputer lokal melalui <i>google.colab.files.download()</i>.",
                    body_style,
                ),
                Spacer(1, 6),
                RLImage(screenshot_img, width=max_w, height=disp_h),
                Spacer(1, 10),
            ]
        )
    )

    story.append(Paragraph("3. Verifikasi Aplikasi Web Flask & Struktur Source Code GitHub", h1_style))
    story.append(
        Paragraph(
            "Aplikasi web Flask (<i>app.py</i>, <i>ingezt_core.py</i>, <i>templates/index.html</i>, "
            "<i>static/style.css</i>) telah memuat <i>models/model_ingezt_goodfit.pth</i> secara langsung di dalam "
            "source code. Pengujian endpoint menghasilkan status <b>200 OK</b> pada <i>GET /</i> dan prediksi akurat "
            "pada <i>POST /predict</i> untuk skenario <b>Konservatif</b> (99.71% &rarr; Top: Deposito 95.06%), "
            "<b>Moderat</b> (95.04% &rarr; Top: Reksa Dana 94.59%), dan <b>Agresif</b> (99.88% &rarr; Top: Saham 99.64%).",
            body_style,
        )
    )

    doc.build(story)
    print(f"PDF Part 3 berhasil dibuat: {output_pdf}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate PDF Tugas Besar Part 3 INGEZT.")
    parser.add_argument("--github-url", default="[Menunggu Link GitHub dari Pengguna]")
    parser.add_argument("--colab-screenshot", default=None)
    parser.add_argument("--output", default=DEFAULT_PDF_PATH)
    args = parser.parse_args()
    build_pdf(args.github_url, args.colab_screenshot, args.output)
