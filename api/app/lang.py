"""Tell Bahasa Malaysia from English with common function words. Good enough for
choosing the reply language; the model is also told to mirror the question."""

from __future__ import annotations

import re

MALAY = set(
    "yang dan untuk apa apakah berapa bagaimana adakah boleh saya kami kita kepada dalam ini itu tidak "
    "tak ke di dengan bila bilakah siapa mana manakah kenapa mengapa perlu perlukah hari ada akan atau "
    "jika kalau oleh pada dari daripada sebagai lagi juga hanya sahaja sudah telah masih seorang semua "
    "mereka dia ialah adalah iaitu bagi tentang mengenai cuti pekerja majikan gaji hak berhak layak "
    "dibenarkan apabila setiap sekiranya maksud ertinya".split()
)
ENGLISH = set(
    "the what how is are can could do does did of to in for an a when who whom which why should would "
    "will be been being has have had my our your their his her it its this that these those there from "
    "with by on at about into than then if or and not any all each many much long".split()
)
_WORD = re.compile(r"[a-zA-Z]+")


def detect(text: str) -> str:
    words = [w.lower() for w in _WORD.findall(text)]
    ms = sum(w in MALAY for w in words)
    en = sum(w in ENGLISH for w in words)
    return "ms" if ms > en else "en"
