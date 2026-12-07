"""Sözleşmelere girecek metinleri ve metin hash'lerini hazırlar."""

import hashlib
import unicodedata

# mesela üstünde çizgi olan harf 2 indeks sarıyor normalize etmek lazım
def normalize_text(text: str) -> str:
    """Baş ve son boşlukları koruyarak metni NFC ve LF biçimine getirir."""
    return unicodedata.normalize("NFC", text.replace("\r\n", "\n").replace("\r", "\n"))

# bunun amacı metinleir normalize etmek ve hashlemek . Böylece sözleşme metinleri aynı olur
def sha256_hex(text: str) -> str:
    """Metnin değişmemiş UTF-8 baytlarından 64 karakterlik SHA-256 hex üretir."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()
