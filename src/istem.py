"""İstem (prompt) ve SFT hedef metni şablonları.

Tek bir yerde tanımlanır; eğitim, değerlendirme ve OPD aynı şablonu kullanır.
Base model düz metin şablonuyla, talimatlı model sohbet şablonuyla çalışır.
"""
from __future__ import annotations

ETIKETLER = {
    "en": {"soru": "Problem", "secenek": "Options", "cozum": "Solution", "cevap": "Answer",
           "talimat": ("Solve the following math problem. Write a short step-by-step solution, "
                       "then write the final answer on the last line as 'Answer: X'.")},
    "tr": {"soru": "Soru", "secenek": "Şıklar", "cozum": "Çözüm", "cevap": "Cevap",
           "talimat": ("Aşağıdaki matematik sorusunu çöz. Kısa ve adım adım bir çözüm yaz, "
                       "son satıra yalnızca 'Cevap: X' yaz.")},
}


def soru_govdesi(k: dict) -> str:
    e = ETIKETLER[k.get("dil", "en")]
    metin = k["soru"].strip()
    if k.get("secenekler"):
        satirlar = [f"{h}) {v}" for h, v in k["secenekler"].items()]
        metin += f"\n\n{e['secenek']}:\n" + "\n".join(satirlar)
    return metin


def duz_istem(k: dict) -> str:
    """Base model ve SFT için düz metin istemi (sonunda 'Solution:' / 'Çözüm:')."""
    e = ETIKETLER[k.get("dil", "en")]
    return f"{e['soru']}:\n{soru_govdesi(k)}\n\n{e['cozum']}:"


def hedef(k: dict) -> str:
    """SFT hedefi: çözüm + son satırda sabit biçimli cevap. İstemin hemen ardına eklenir."""
    e = ETIKETLER[k.get("dil", "en")]
    cozum = (k.get("cozum") or "").strip()
    return f" {cozum}\n{e['cevap']}: {k['cevap']}"


def az_atisli_istem(k: dict, ornekler: list[dict]) -> str:
    """Base modelin biçimi görmesi için n örnekli (few-shot) istem. Örnekler train'den gelir."""
    parcalar = [duz_istem(o) + hedef(o) for o in ornekler]
    return "\n\n\n".join(parcalar + [duz_istem(k)])


def sohbet_istem(k: dict) -> list[dict]:
    """Talimatlı model için sohbet mesajları."""
    e = ETIKETLER[k.get("dil", "en")]
    return [{"role": "user", "content": f"{e['talimat']}\n\n{soru_govdesi(k)}"}]


def durdurma_dizileri(dil: str = "en") -> list[str]:
    e = ETIKETLER[dil]
    return [f"\n{e['soru']}:", "\n\n\n"]
