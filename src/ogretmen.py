"""Öğretmen modelle doğrulanmış çözüm üretimi (B-06/B-15).

Akış (yalnız TRAIN sorularında; dev/test öğretmene hiç gösterilmez):
  1. Aşama: düşünmesiz, k örnek (T>0). Cevap anahtarıyla uyuşanlar aday.
  2. Aşama: 1. aşamada hiç doğru çıkmayan sorular için düşünme açık, k2 örnek; yalnız
     </think> sonrası temiz çözüm alınır.
  3. Seçim: doğru adaylardan en kısası (çok kısa olanlar hariç). Hiç doğru yoksa
     politika gereği insan çözümü (varsa) ya da soru eğitimden düşer.

Kayıt biçimi (cozumler.jsonl): {"id", "cozum", "cozum_kaynagi", "dogru_orani", "asama"}
"""
from __future__ import annotations

import re
from collections import Counter, defaultdict

try:
    from .istem import soru_govdesi
    from .puanlama import cevap_cikar, dogru_mu
except ImportError:  # pragma: no cover
    from istem import soru_govdesi
    from puanlama import cevap_cikar, dogru_mu

# Not: EXP-003 "no more than about 8 short steps" ifadesiyle üretildi; model 8'i hedef sanıp dolgu
# adımları ekledi. Sonraki üretimler için talimat düzeltildi (TALIMAT_V2).
TALIMAT_V1 = {
    "en": ("Solve the following multiple-choice math problem. Write a concise step-by-step solution "
           "that a student can follow (no more than about 8 short steps, no restating of the question). "
           "On the last line write only 'Answer: X' where X is the letter of the correct option."),
    "tr": ("Aşağıdaki çoktan seçmeli matematik sorusunu çöz. Bir öğrencinin takip edebileceği kısa ve "
           "adım adım bir çözüm yaz (en fazla 8 kısa adım, soruyu tekrar etme). "
           "Son satıra yalnızca 'Cevap: X' yaz; X doğru şıkkın harfi."),
}
TALIMAT_V2 = {
    "en": ("Solve the following multiple-choice math problem. Write a short step-by-step solution that a "
           "student can follow: use only as many steps as needed and show every calculation with its result. "
           "Do not restate the question and do not add steps about comparing options. "
           "On the last line write only 'Answer: X' where X is the letter of the correct option."),
    "tr": ("Aşağıdaki çoktan seçmeli matematik sorusunu çöz. Bir öğrencinin takip edebileceği kısa, adım adım "
           "bir çözüm yaz: yalnızca gerektiği kadar adım kullan ve her hesabı sonucuyla göster. Soruyu tekrar "
           "etme, şıkları karşılaştırma adımı ekleme. Son satıra yalnızca 'Cevap: X' yaz; X doğru şıkkın harfi."),
}
TALIMAT = TALIMAT_V2
EN_KISA_COZUM = 12  # karakter; "Answer: C" gibi boş çözümleri eler


def ogretmen_mesaji(k: dict) -> list[dict]:
    return [{"role": "user", "content": f"{TALIMAT[k.get('dil', 'en')]}\n\n{soru_govdesi(k)}"}]


def dusunceyi_ayikla(metin: str, dusunme_acik: bool = False) -> tuple[str, bool]:
    """Düşünme bölümünü atar. (temiz_metin, düşünme_kapandı_mı).

    DİKKAT (EXP-003 hatası): Qwen3.5 sohbet şablonu düşünme açıkken '<think>' etiketini İSTEME koyar;
    çıktıda yalnızca '</think>' görünür. Bu yüzden düşünme açıkken '</think>' yoksa düşünme kesilmiştir.
    """
    if "</think>" in metin:
        return metin.split("</think>", 1)[1].strip(), True
    if dusunme_acik or "<think>" in metin:
        return "", False
    return metin.strip(), True


_DOLGU = re.compile(
    r"(?i)^\s*(\d+[.)]\s*)?\**\s*(compare|match|select|choose|identify|find|check|look at|locate)\b"
    r".{0,80}\b(option|options|choice|choices|answer choices)\b[^0-9=]*$")


_DOLGU_SONUC = [
    re.compile(r"(?i)^\s*(\d+[.)]\s*)?\**\s*(the\s+)?correct\s+(option|choice|answer)\s+is\s*\(?[A-H]\)?\s*\**\.?\s*$"),
    re.compile(r"(?i)^\s*(\d+[.)]\s*)?.{0,60}\b(matches|corresponds to|is equal to)\s+(option|choice)\s*\(?[A-H]\)?\.?\s*$"),
    re.compile(r"(?i)^\s*(\d+[.)]\s*)?\**\s*(option|choice)\s*\(?[A-H]\)?\**\s*(matches|corresponds|is correct|is the correct)\b[^0-9=]*$"),
]
_SON_CUMLE_DOLGU = re.compile(r"(?i)\s*(this|which|it)\s+(matches|corresponds to|is)\s+(option|choice)\s*\(?[A-H]\)?\.?\s*$")


def _dolgu_mu(satir: str) -> bool:
    return bool(_DOLGU.match(satir)) or any(d.match(satir) for d in _DOLGU_SONUC)


def cozum_govdesi(metin: str) -> str:
    """Son 'Answer:/Cevap:' satırını ve sonrasını atar; SONDAKİ şık eşleştirme dolgu satırlarını
    ("Compare with the given options.", "Select option B.") atar. Ortadaki satırlara dokunmaz."""
    m = list(re.finditer(r"(?im)^\s*\**\s*(final answer|answer|cevap)\s*[:：]", metin))
    govde = (metin[:m[-1].start()] if m else metin).rstrip()
    satirlar = govde.split("\n")
    while satirlar and (not satirlar[-1].strip() or _dolgu_mu(satirlar[-1])):
        satirlar.pop()
    if satirlar:
        satirlar[-1] = _SON_CUMLE_DOLGU.sub("", satirlar[-1]).rstrip()
    return "\n".join(satirlar).strip()


def _normal_metin(s: str) -> str:
    return re.sub(r"[\s${}\\,]", "", s or "").lower()


def deger_iceriyor(govde: str, k: dict) -> bool | None:
    """Çözüm, doğru şıkkın DEĞERİNİ içeriyor mu? (hesabı yapmadan 'plan' yazan çözümleri ayırt eder).
    Doğru şık sayısal/kısa değilse (ör. 'None of the above') None döner (karar verilemez)."""
    sec = (k.get("secenekler") or {}).get(k.get("cevap"))
    if not sec:
        return None
    try:
        from .puanlama import _secenek_normal, _sayiya
    except ImportError:  # pragma: no cover
        from puanlama import _secenek_normal, _sayiya
    d = _secenek_normal(sec)
    if not d or len(d) > 15 or (_sayiya(d) is None and not re.search(r"\d", d)):
        return None
    return _normal_metin(d) in _normal_metin(govde)


def adaylari_degerlendir(k: dict, ciktilar: list[str], dusunme_acik: bool = False) -> list[dict]:
    adaylar = []
    for c in ciktilar:
        temiz, kapandi = dusunceyi_ayikla(c, dusunme_acik)
        if not kapandi:
            adaylar.append({"dogru": False, "sebep": "dusunme_kesildi"})
            continue
        cevap = cevap_cikar(temiz, k["cevap_turu"])
        govde = cozum_govdesi(temiz)
        adaylar.append({"dogru": dogru_mu(cevap, k) and len(govde) >= EN_KISA_COZUM,
                        "cevap": cevap, "govde": govde, "deger": deger_iceriyor(govde, k),
                        "sebep": None if cevap else "cevap_yok"})
    return adaylar


def sec(adaylar: list[dict]) -> dict | None:
    """Doğru adaylardan: önce doğru şıkkın değerini içerenler (hesabı gerçekten yapanlar),
    sonra en kısası. (EXP-003'te salt 'en kısa' kuralı hesap yapmayan plan-çözümleri seçiyordu.)"""
    dogrular = [a for a in adaylar if a["dogru"]]
    if not dogrular:
        return None
    return min(dogrular, key=lambda a: (a.get("deger") is False, len(a["govde"]), a["govde"]))


def cozum_kaydi(k: dict, adaylar1: list[dict], adaylar2: list[dict] | None,
                insan_yedegi: bool = True) -> dict:
    s1, s2 = sec(adaylar1), sec(adaylar2 or [])
    tum = adaylar1 + (adaylar2 or [])
    oran = sum(a["dogru"] for a in tum) / max(1, len(tum))
    if s1:
        return {"id": k["id"], "cozum": s1["govde"], "cozum_kaynagi": "ogretmen", "asama": 1, "dogru_orani": oran}
    if s2:
        return {"id": k["id"], "cozum": s2["govde"], "cozum_kaynagi": "ogretmen", "asama": 2, "dogru_orani": oran}
    if insan_yedegi and k.get("cozum"):
        return {"id": k["id"], "cozum": k["cozum"], "cozum_kaynagi": "insan", "asama": None, "dogru_orani": oran}
    return {"id": k["id"], "cozum": None, "cozum_kaynagi": None, "asama": None, "dogru_orani": oran}


def ham_ciktilardan_cozumler(train: list[dict], ham1: dict[str, list[str]],
                             ham2: dict[str, list[str]], insan_yedegi: bool = True) -> list[dict]:
    """Kaydedilmiş öğretmen çıktılarından (GPU gerekmeden) çözümleri yeniden seçer."""
    cikti = []
    for k in train:
        a1 = adaylari_degerlendir(k, ham1.get(k["id"], []), dusunme_acik=False)
        a2 = adaylari_degerlendir(k, ham2[k["id"]], dusunme_acik=True) if k["id"] in ham2 else None
        r = cozum_kaydi(k, a1, a2, insan_yedegi)
        secilen = sec(a1) or sec(a2 or [])
        r["deger_iceriyor"] = secilen.get("deger") if secilen else None
        cikti.append(r)
    return cikti


def sft_kumesi(train: list[dict], cozumler: list[dict]) -> tuple[list[dict], dict]:
    """Train kayıtlarına seçilen çözümü yazar; çözümsüz kalanları çıkarır. (kayıtlar, rapor)."""
    c = {x["id"]: x for x in cozumler}
    cikti, rapor = [], defaultdict(Counter)
    for k in train:
        x = c.get(k["id"])
        kaynak = (x or {}).get("cozum_kaynagi")
        rapor[k.get("konu")][kaynak or "dustu"] += 1
        if x and x["cozum"]:
            cikti.append({**k, "cozum": x["cozum"], "cozum_kaynagi": kaynak, "insan_cozumu": k.get("cozum")})
    return cikti, {kk: dict(v) for kk, v in sorted(rapor.items())}
