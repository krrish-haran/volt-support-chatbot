"""OCR and image-quality assessment (Tesseract via pytesseract, OpenCV)."""
from __future__ import annotations

import io
from dataclasses import dataclass, field

import cv2
import numpy as np
from PIL import Image

from ..security.logging_setup import get_logger

log = get_logger("ocr")


@dataclass
class OCRWord:
    text: str
    conf: float


@dataclass
class OCRResult:
    text: str
    mean_confidence: float
    words: list[OCRWord] = field(default_factory=list)
    blur_score: float | None = None
    width: int = 0
    height: int = 0
    source: str = "ocr"            # ocr | pdf_text | text
    quality_issues: list[str] = field(default_factory=list)

    def token_confidence(self, token: str) -> float:
        """Lowest OCR confidence among words making up ``token`` (100 for digital text)."""
        if self.source != "ocr":
            return 100.0
        parts = [p for p in token.replace("/", " ").replace(",", " ").split() if p]
        confs = []
        for p in parts:
            matches = [w.conf for w in self.words if p.lower() in w.text.lower() or w.text.lower() in p.lower()]
            confs.append(max(matches) if matches else 0.0)
        return min(confs) if confs else 0.0


def blur_score(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _prepare(img: Image.Image) -> np.ndarray:
    arr = np.array(img.convert("L"))
    h, w = arr.shape
    if w < 1000:  # upscale small screenshots: tesseract wants ~30px glyphs
        scale = 1000 / w
        arr = cv2.resize(arr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)
    return arr


def ocr_image(img: Image.Image, lang: str = "eng", blur_threshold: float = 80.0,
              min_conf: float = 55.0) -> OCRResult:
    import pytesseract
    gray_orig = np.array(img.convert("L"))
    b = blur_score(gray_orig)
    prepared = _prepare(img)
    data = pytesseract.image_to_data(prepared, lang=lang, output_type=pytesseract.Output.DICT,
                                     config="--psm 6")
    words, lines, cur_line, last_key = [], [], [], None
    for i, txt in enumerate(data["text"]):
        txt = (txt or "").strip()
        conf = float(data["conf"][i])
        key = (data["block_num"][i], data["par_num"][i], data["line_num"][i])
        if key != last_key and cur_line:
            lines.append(" ".join(cur_line))
            cur_line = []
        last_key = key
        if txt and conf >= 0:
            words.append(OCRWord(txt, conf))
            cur_line.append(txt)
    if cur_line:
        lines.append(" ".join(cur_line))
    mean = float(np.mean([w.conf for w in words])) if words else 0.0
    res = OCRResult("\n".join(lines), mean, words, b, img.width, img.height, "ocr")
    if b < blur_threshold:
        res.quality_issues.append("blurred")
    if min(img.width, img.height) < 200:
        res.quality_issues.append("low_resolution")
    if mean < min_conf:
        res.quality_issues.append("low_ocr_confidence")
    if not words:
        res.quality_issues.append("no_text_found")
    return res


def ocr_bytes(data: bytes, mime: str, cfg) -> OCRResult:
    bt = float(cfg.get("multimodal.blur_threshold", 80))
    mc = float(cfg.get("multimodal.min_ocr_confidence", 55))
    if mime == "text/plain":
        text = data.decode("utf-8", errors="replace")
        return OCRResult(text, 100.0, source="text")
    if mime == "application/pdf":
        import pdfplumber
        with pdfplumber.open(io.BytesIO(data)) as pdf:
            text = "\n".join((p.extract_text() or "") for p in pdf.pages[:10])
            if len(text.strip()) >= 20:
                return OCRResult(text, 100.0, source="pdf_text")
            # scanned PDF: rasterise and OCR the first pages
            results = [ocr_image(p.to_image(resolution=200).original, blur_threshold=bt, min_conf=mc)
                       for p in pdf.pages[:3]]
        merged = OCRResult("\n".join(r.text for r in results),
                           float(np.mean([r.mean_confidence for r in results])) if results else 0.0,
                           [w for r in results for w in r.words],
                           min((r.blur_score or 0) for r in results) if results else None)
        merged.quality_issues = sorted({q for r in results for q in r.quality_issues})
        return merged
    with Image.open(io.BytesIO(data)) as im:
        im.load()
        return ocr_image(im, blur_threshold=bt, min_conf=mc)
