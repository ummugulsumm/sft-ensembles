"""Ortak veri biçimi ve kaynak adaptörleri.

Her kaynak (TAL-SCQ5K, MATH, özel CSV) aynı kayıt biçimine çevrilir.
Projenin geri kalanı yalnızca bu biçimi bilir; veri kaynağı değişince
yalnızca adaptör değişir.

Kayıt alanları (JSONL, satır başına bir soru):
    id            : str   — kaynağa özgü benzersiz kimlik
    kaynak        : str   — "tal_scq5k_en", "math", "ozel", ...
    dil           : str   — "en" | "tr"
    soru          : str   — soru metni (seçenekler hariç)
    secenekler    : dict | None — {"A": "...", "B": "..."}; sayısal sorularda None
    cevap         : str   — çoktan seçmelide şık harfi, sayısalda normalize edilmemiş cevap
    cevap_turu    : str   — "coktan_secmeli" | "sayisal"
    konu_yolu     : list[str] — kökten yaprağa konu hiyerarşisi
    cozum         : str | None — insan yazımı (ya da sonradan doğrulanmış) çözüm metni
    zorluk        : str | None
    grup_id       : str | None — ikiz / ortak öncül grubu (aynı grup aynı bölmeye düşer)
    gorsel_var    : bool  — soru bir görsele/şekle dayanıyor mu
    orijinal_bolum: str | None — kaynağın kendi bölmesi ("train" / "test")
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Iterable, Iterator

ZORUNLU_ALANLAR = ("id", "kaynak", "dil", "soru", "cevap", "cevap_turu", "konu_yolu")
CEVAP_TURLERI = ("coktan_secmeli", "sayisal")

# Görsel bağımlılığını yakalamak için kaba işaretler (inceleme defterinde elle kontrol edilir)
_GORSEL_DESENLERI = re.compile(
    r"(<img|\[img|\.png|\.jpg|\.jpeg|\.gif|\\includegraphics|\[asy\]|figure below|"
    r"shown below|as shown|in the figure|in the diagram|şekilde|şekildeki|görselde|grafikte)",
    re.IGNORECASE,
)


_YER_TUTUCU_COZUM = re.compile(r"^\s*(n\s*/\s*a|none|null|-|—)?\s*[.．。]?\s*($|revise from|adapted from|source)", re.IGNORECASE)


def gercek_cozum(metin: str | None) -> str | None:
    """'N/A', 'N/A．', 'N/A. Revise from ...' gibi yer tutucuları ve boşları None yapar."""
    if not metin or not metin.strip():
        return None
    return None if _YER_TUTUCU_COZUM.match(metin.strip()) else metin.strip()


def soru_bos_mu(metin: str, en_az: int = 3) -> bool:
    """Boşluk/altı çizili boşluk/LaTeX dolgusundan arındırınca neredeyse hiçbir şey kalmayan sorular
    (çoğunlukla metni görselde kalmış bozuk kayıtlar)."""
    m = re.sub(r"\\uline\{[^}]*\}|\\underline\{[^}]*\}|\\(quad|qquad|,|;|!)|[~$\s．。]", "", metin or "")
    return len(m) < en_az


def gorsel_suphesi(metin: str) -> bool:
    return bool(_GORSEL_DESENLERI.search(metin or ""))


def dogrula(kayit: dict) -> list[str]:
    """Bir kaydın biçim hatalarını döndürür (boş liste = geçerli)."""
    hatalar = []
    for alan in ZORUNLU_ALANLAR:
        if kayit.get(alan) in (None, "", []):
            hatalar.append(f"eksik alan: {alan}")
    if kayit.get("cevap_turu") not in CEVAP_TURLERI:
        hatalar.append(f"geçersiz cevap_turu: {kayit.get('cevap_turu')}")
    if kayit.get("cevap_turu") == "coktan_secmeli":
        sec = kayit.get("secenekler") or {}
        if len(sec) < 2:
            hatalar.append("çoktan seçmeli soruda seçenek yok")
        elif kayit.get("cevap") not in sec:
            hatalar.append(f"cevap ({kayit.get('cevap')}) seçeneklerde yok")
    return hatalar


# ---------------------------------------------------------------- JSONL yardımcıları
def jsonl_oku(yol: str | Path) -> list[dict]:
    with open(yol, encoding="utf-8") as f:
        return [json.loads(s) for s in f if s.strip()]


def jsonl_yaz(kayitlar: Iterable[dict], yol: str | Path) -> int:
    Path(yol).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(yol, "w", encoding="utf-8") as f:
        for k in kayitlar:
            f.write(json.dumps(k, ensure_ascii=False) + "\n")
            n += 1
    return n


def _json_ya_da_jsonl(yol: str | Path) -> list[dict]:
    metin = Path(yol).read_text(encoding="utf-8").strip()
    if metin.startswith("["):
        return json.loads(metin)
    return [json.loads(s) for s in metin.splitlines() if s.strip()]


# ---------------------------------------------------------------- TAL-SCQ5K
def tal_scq5k(yol: str | Path, bolum: str, dil: str = "en") -> Iterator[dict]:
    """TAL-SCQ5K-EN/CN dosyasını ortak biçime çevirir.

    Beklenen alanlar: queId, problem, answer_option_list, answer_value,
    knowledge_point_routes, answer_analysis, difficulty, qtype.
    """
    for i, r in enumerate(_json_ya_da_jsonl(yol)):
        secenekler = {}
        for oge in r.get("answer_option_list") or []:
            for s in (oge if isinstance(oge, list) else [oge]):
                secenekler[str(s["aoVal"]).strip()] = str(s["content"]).strip()
        rotalar = r.get("knowledge_point_routes") or []
        konu_yolu = [p.strip() for p in rotalar[0].split("->")] if rotalar else []
        analiz = r.get("answer_analysis")
        cozum = "\n".join(analiz) if isinstance(analiz, list) else analiz
        soru = str(r.get("problem", "")).strip()
        yield {
            "id": f"tal_{dil}_{bolum}_{r.get('queId') or i}",
            "kaynak": f"tal_scq5k_{dil}",
            "dil": dil,
            "soru": soru,
            "secenekler": secenekler or None,
            "cevap": str(r.get("answer_value", "")).strip(),
            "cevap_turu": "coktan_secmeli",
            "konu_yolu": konu_yolu,
            "tum_konu_yollari": [[p.strip() for p in x.split("->")] for x in rotalar],
            "cozum": gercek_cozum(cozum),
            "zorluk": str(r.get("difficulty")) if r.get("difficulty") is not None else None,
            "grup_id": None,
            "gorsel_var": gorsel_suphesi(soru) or gorsel_suphesi(" ".join(secenekler.values())),
            "orijinal_bolum": bolum,
        }


# ---------------------------------------------------------------- MATH (Hendrycks)
def kutulu_cevap(cozum: str) -> str | None:
    """Çözümdeki son \\boxed{...} içeriğini iç içe parantezleri sayarak çıkarır."""
    i = cozum.rfind("\\boxed")
    if i < 0:
        return None
    j = cozum.find("{", i)
    if j < 0:
        return None
    derinlik = 0
    for k in range(j, len(cozum)):
        if cozum[k] == "{":
            derinlik += 1
        elif cozum[k] == "}":
            derinlik -= 1
            if derinlik == 0:
                return cozum[j + 1:k].strip()
    return None


def math_hendrycks(kayitlar: Iterable[dict], bolum: str) -> Iterator[dict]:
    """HF 'EleutherAI/hendrycks_math' satırlarını (problem, level, type, solution) çevirir."""
    for i, r in enumerate(kayitlar):
        cevap = kutulu_cevap(r["solution"])
        if cevap is None:
            continue
        yield {
            "id": f"math_{bolum}_{r.get('type', 'x').replace(' ', '_')}_{i}",
            "kaynak": "math",
            "dil": "en",
            "soru": r["problem"].strip(),
            "secenekler": None,
            "cevap": cevap,
            "cevap_turu": "sayisal",
            "konu_yolu": [r.get("type", "Bilinmiyor")],
            "cozum": r["solution"].strip(),
            "zorluk": r.get("level"),
            "grup_id": None,
            "gorsel_var": "[asy]" in r["problem"],
            "orijinal_bolum": bolum,
        }


# ---------------------------------------------------------------- Özel CSV
VARSAYILAN_CSV_SUTUNLARI = {
    "id": "soru_id",
    "soru": "soru_metni",
    "cevap": "dogru_cevap",
    "secenek_onekleri": ["A", "B", "C", "D", "E"],  # sütun adları: secenek_A, ...
    "secenek_sablonu": "secenek_{harf}",
    "konu_sutunlari": ["unite", "konu", "alt_konu", "surec_bileseni"],
    "cozum": None,
    "zorluk": None,
    "grup": "grup_id",
    "gorsel": "gorsel_var",
}


def ozel_csv(yol: str | Path, sutunlar: dict | None = None, dil: str = "tr") -> Iterator[dict]:
    """Özel bir CSV dışa aktarımını çevirir. Sütun adları veri gelince `sutunlar` ile eşlenir."""
    s = {**VARSAYILAN_CSV_SUTUNLARI, **(sutunlar or {})}
    with open(yol, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            secenekler = {}
            for h in s["secenek_onekleri"]:
                deger = (r.get(s["secenek_sablonu"].format(harf=h)) or "").strip()
                if deger:
                    secenekler[h] = deger
            soru = (r.get(s["soru"]) or "").strip()
            gorsel_ham = (r.get(s["gorsel"]) or "").strip().lower() if s.get("gorsel") else ""
            yield {
                "id": f"ozel_{r[s['id']]}",
                "kaynak": "ozel",
                "dil": dil,
                "soru": soru,
                "secenekler": secenekler or None,
                "cevap": (r.get(s["cevap"]) or "").strip().upper(),
                "cevap_turu": "coktan_secmeli" if secenekler else "sayisal",
                "konu_yolu": [(r.get(c) or "").strip() for c in s["konu_sutunlari"] if (r.get(c) or "").strip()],
                "cozum": (r.get(s["cozum"]) or "").strip() or None if s.get("cozum") else None,
                "zorluk": (r.get(s["zorluk"]) or None) if s.get("zorluk") else None,
                "grup_id": ((r.get(s["grup"]) or "").strip() or None) if s.get("grup") else None,
                "gorsel_var": gorsel_ham in ("1", "true", "evet", "var") or gorsel_suphesi(soru),
                "orijinal_bolum": None,
            }
