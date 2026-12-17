"""Test helpers: a tiny PDF writer and a scripted LLM."""

from __future__ import annotations


def make_pdf(pages: list[str]) -> bytes:
    """Build a valid PDF with one Helvetica text block per page."""

    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")

    objects: list[bytes] = []
    n_pages = len(pages)
    # 1: catalog, 2: pages, 3: font, then (page, content) pairs
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n_pages))
    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {n_pages} >>".encode())
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>")
    for i, text in enumerate(pages):
        lines = [text[j:j + 90] for j in range(0, len(text), 90)] or [""]
        body = "BT /F1 10 Tf 40 800 Td 12 TL " + " ".join(f"({esc(l)}) Tj T*" for l in lines) + " ET"
        stream = body.encode("latin-1")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 842] /Resources << /Font << /F1 3 0 R >> >> /Contents {5 + 2 * i} 0 R >>".encode()
        )
        objects.append(b"<< /Length " + str(len(stream)).encode() + b" >>\nstream\n" + stream + b"\nendstream")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for num, obj in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{num} 0 obj\n".encode() + obj + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


class ScriptedLLM:
    """Returns canned replies and records every call."""

    model = "fake-model"

    def __init__(self, answer: str = "", expand: str = "", error: Exception | None = None):
        self.answer = answer
        self.expand = expand
        self.error = error
        self.calls: list[tuple[str, str]] = []

    def generate(self, system: str, prompt: str, max_tokens: int = 2048) -> str:
        self.calls.append((system, prompt))
        if self.error:
            raise self.error
        return self.expand if system.startswith("Rewrite") else self.answer


LEAVE_PAGE = (
    "Annual leave. An employee shall be entitled to paid annual leave of eight days for every twelve months "
    "of continuous service with the same employer if he has been employed by that employer for a period of "
    "less than two years. The employee shall be entitled to twelve days if employed for two years or more but "
    "less than five years, and sixteen days if employed for five years or more."
)
HOURS_PAGE = (
    "Hours of work. An employee shall not be required under his contract of service to work more than eight "
    "hours in one day or more than forty-five hours in one week. An employee shall not work more than five "
    "consecutive hours without a period of leisure of not less than thirty minutes."
)
MALAY_PAGE = (
    "Hak untuk mengakses data peribadi. Seseorang individu berhak untuk diberitahu oleh seorang pengguna data "
    "sama ada data peribadi yang mengenai individu itu sedang diproses oleh atau bagi pihak pengguna data itu."
)
