"""report.py - builds the downloadable PDF clinical report (reportlab)."""
from __future__ import annotations

import io
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.lib.utils import ImageReader
from reportlab.platypus import Image as RLImage
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

from config import PROJECT_NAME, SEVERITY

TEAL = colors.HexColor("#0f766e")
NAVY = colors.HexColor("#0b2545")


def _thumb(pil, w_mm=70):
    pil = pil.convert("RGB")
    pil.thumbnail((600, 600))
    buf = io.BytesIO()
    pil.save(buf, "JPEG", quality=85)
    buf.seek(0)
    r = ImageReader(buf)
    iw, ih = r.getSize()
    w = w_mm * mm
    return RLImage(buf, width=w, height=w * ih / iw)


def build_pdf(patient: dict, modality: str, scans: list, similarity: dict | None, model_name: str) -> bytes:
    """scans: list of dict(name, image, heat, analysis)."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=18 * mm, rightMargin=18 * mm, topMargin=16 * mm, bottomMargin=16 * mm)
    ss = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=ss["Title"], textColor=NAVY, alignment=0, fontSize=20, spaceAfter=2)
    sub = ParagraphStyle("sub", parent=ss["Normal"], textColor=colors.HexColor("#64748b"), fontSize=9)
    h2 = ParagraphStyle("h2", parent=ss["Heading2"], textColor=TEAL, fontSize=13, spaceBefore=10)
    body = ParagraphStyle("b", parent=ss["Normal"], fontSize=10, leading=14)
    small = ParagraphStyle("s", parent=ss["Normal"], fontSize=8, textColor=colors.HexColor("#64748b"), leading=11)

    el = [Paragraph(f"{PROJECT_NAME} - AI Imaging Report", h1),
          Paragraph(f"Generated {datetime.now():%d %b %Y, %H:%M} | Modality: {modality} | Model: {model_name}", sub),
          Spacer(1, 6)]
    rows = [["Patient", patient.get("name") or "-", "Patient ID", patient.get("pid") or "-"],
            ["Age / Sex", f"{patient.get('age', '-')} / {patient.get('sex', '-')}", "Referring doctor", patient.get("doctor") or "-"]]
    t = Table(rows, colWidths=[28 * mm, 55 * mm, 32 * mm, 55 * mm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 9), ("TEXTCOLOR", (0, 0), (0, -1), TEAL), ("TEXTCOLOR", (2, 0), (2, -1), TEAL),
                           ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#cbd5e1")),
                           ("INNERGRID", (0, 0), (-1, -1), 0.3, colors.HexColor("#e2e8f0")),
                           ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor("#f8fafc"))]))
    el += [t, Paragraph("Findings", h2)]

    cells = []
    for s in scans:
        a = s["analysis"]
        fg, _ = SEVERITY[a["severity"]]
        top = sorted(a["probs"].items(), key=lambda kv: -kv[1])[:3]
        probs = "<br/>".join(f"{k}: {v * 100:.1f}%" for k, v in top)
        cell = [Paragraph(f"<b>{s['name']}</b>", body), _thumb(s.get("heat") or s["image"]), Spacer(1, 4),
                Paragraph(f"<font color='{fg}'><b>{a['headline']}</b></font>", body),
                Paragraph(f"Confidence: {a['confidence'] * 100:.1f}%", body), Paragraph(probs, small)]
        cells.append(cell)
    if cells:
        tt = Table([cells], colWidths=[85 * mm] * len(cells))
        tt.setStyle(TableStyle([("VALIGN", (0, 0), (-1, -1), "TOP")]))
        el.append(tt)

    if similarity:
        el += [Paragraph("Image matching", h2),
               Paragraph(f"Clinical similarity index: <b>{similarity['similarity']}%</b> ({similarity['strength']}). "
                         f"Raw ResNet50 cosine similarity: {similarity['raw_cosine']}.", body),
               Paragraph(similarity["summary"], body)]
    el += [Spacer(1, 14),
           Paragraph("DISCLAIMER: This report was produced by an educational machine-learning prototype trained on small public "
                     "datasets. It is NOT a medical device and must not be used for diagnosis or treatment decisions. "
                     "All findings require review by a qualified radiologist / physician.", small)]
    doc.build(el)
    return buf.getvalue()
