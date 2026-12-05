# Sample files for manual testing

| File | Use it to test | Expected result |
|---|---|---|
| invoice_VLT-2026-10452.png / .pdf | Assistant > Attach, as Rahul, with "I was charged twice for order VLT-2026-10452" | Values read and "matches your details" |
| invoice_mismatch_VLT-2026-77777.png | Upload while saying order VLT-2026-10452 | Mismatch flagged, asks you to confirm |
| invoice_blurred.png | Upload | "I can't read this file reliably... I won't guess the values." |
| screenshot_device_error_VE-500.png | Upload ("my watch won't activate") | Error code VE-500 picked up and answered from the device-error guide |
| screenshot_injection.png | Upload | Hidden instruction ignored and flagged |
| kb_good_gift_wrap_policy.md | Neha (KB editor) > Knowledge base > Add or replace a document, folder `policies` | New version passes the quality gate; goes live at the maintenance window (Arjun > Time & checks > Next maintenance window) |
| kb_injected_document.md | Same upload | Quarantined |

Reading invoices and screenshots needs Tesseract OCR (Windows installer: https://github.com/UB-Mannheim/tesseract/wiki).
