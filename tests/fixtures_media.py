"""Generate realistic test media (invoices, screenshots, PDFs) at test time, so the
OCR tests exercise real Tesseract output rather than mocked text."""
from __future__ import annotations

import io

from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONT_PATHS = ["/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"]


def _font(size: int):
    for p in FONT_PATHS:
        try:
            return ImageFont.truetype(p, size)
        except OSError:
            continue
    return ImageFont.load_default()


def text_image(lines: list[str], size=(1400, 900), font_size=34, blur: float = 0.0, fmt="PNG") -> bytes:
    img = Image.new("RGB", size, "white")
    d = ImageDraw.Draw(img)
    f = _font(font_size)
    y = 40
    for line in lines:
        d.text((50, y), line, fill="black", font=f)
        y += int(font_size * 1.6)
    if blur:
        img = img.filter(ImageFilter.GaussianBlur(blur))
    buf = io.BytesIO()
    img.save(buf, fmt)
    return buf.getvalue()


def invoice_lines(order="VLT-2026-10452", date="12/10/2026", total="4,999.00", product="GW3-101 Samsung Galaxy Watch 3"):
    return ["VOLT ELECTRONICS PVT LTD - TAX INVOICE", f"Invoice Date: {date}", f"Order ID: {order}",
            f"Item: {product}", "Customer: Priya Sharma", f"Grand Total: Rs {total}", "Payment: Card ending 1111"]


def invoice_png(**kw) -> bytes:
    blur = kw.pop("blur", 0.0)
    return text_image(invoice_lines(**kw), blur=blur)


def invoice_pdf(order="VLT-2026-10452", date="12/10/2026", total="4,999.00") -> bytes:
    from reportlab.lib.pagesizes import A4
    from reportlab.pdfgen import canvas
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    y = 800
    for line in invoice_lines(order, date, total):
        c.drawString(60, y, line)
        y -= 24
    c.save()
    return buf.getvalue()
