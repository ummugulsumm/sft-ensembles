"""Cevap çıkarma, puanlama ve istatistik (Wilson GA, eşleştirilmiş McNemar).

Tahmin dosyası (JSONL): {"id": ..., "cikti": "<model çıktısı>"} — ek alanlar serbest.

    python src/puanlama.py puanla --veri dev.jsonl --tahmin tahmin.jsonl --cikti sonuc.json
    python src/puanlama.py karsilastir --veri dev.jsonl --a a.jsonl --b b.jsonl
"""
from __future__ import annotations

import argparse
import json
import math
import re
from collections import defaultdict
from fractions import Fraction

try:
    from .veri import jsonl_oku, kutulu_cevap
except ImportError:  # pragma: no cover
    from veri import jsonl_oku, kutulu_cevap

_SON_SATIR = re.compile(r"(?:answer|cevap|the answer is|doğru cevap)\s*(?:is)?\s*[:：]?\s*(.+)", re.IGNORECASE)
_HARF = re.compile(r"^\W*\(?([A-Ea-e])\)?(?:\W|$)")


# ---------------------------------------------------------------- cevap çıkarma
def cevap_cikar(cikti: str, cevap_turu: str, secenekler: dict | None = None) -> str | None:
    """Çıktıdaki son 'Answer:/Cevap:' ifadesini, yoksa son \\boxed{} içeriğini alır.

    Çoktan seçmelide harf bulunamazsa ve `secenekler` verilmişse, cevap içeriği tek bir şıkkın
    içeriğiyle eşleşiyorsa o şıkkın harfi döner (ör. \\boxed{4002} → "4002" olan şık).
    Bu kural tüm modellere aynı biçimde uygulanır (P-001a).
    """
    if not cikti:
        return None
    adaylar = list(_SON_SATIR.finditer(cikti))
    ham = adaylar[-1].group(1).strip() if adaylar else None
    if ham is None or (cevap_turu == "coktan_secmeli" and not _HARF.match(ham)):
        kutu = kutulu_cevap(cikti)
        ham = kutu if kutu is not None else ham
    if ham is None:
        return None
    if cevap_turu == "coktan_secmeli":
        m = _HARF.match(re.sub(r"\\(textbf|text|mathrm)\{", "", ham).replace("$", ""))
        if m:
            return m.group(1).upper()
        return secenek_eslestir(ham, secenekler) if secenekler else None
    ic = kutulu_cevap(ham)
    return (ic if ic is not None else ham).strip().rstrip(".")


def _sayisal_normal(s: str) -> str:
    s = s.strip().strip("$").strip()
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\(left|right|!|,|;|displaystyle)", "", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac").replace("^\\circ", "").replace("^{\\circ}", "")
    s = re.sub(r"\\frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\\frac(\d)(\d)", r"(\1)/(\2)", s)
    s = s.replace(" ", "").replace("{", "").replace("}", "")
    if re.fullmatch(r"-?\d{1,3}(,\d{3})+(\.\d+)?", s):
        s = s.replace(",", "")
    return s


def _sayiya(s: str) -> Fraction | None:
    m = re.fullmatch(r"\(?(-?\d+(?:\.\d+)?)\)?(?:/\(?(-?\d+(?:\.\d+)?)\)?)?", s)
    if not m:
        return None
    try:
        pay = Fraction(m.group(1))
        return pay / Fraction(m.group(2)) if m.group(2) else pay
    except (ValueError, ZeroDivisionError):
        return None


def _secenek_normal(s: str) -> str:
    s = re.sub(r"\\(rm|mathrm|text|textbf)\s*", "", s or "")
    return _sayisal_normal(s).rstrip(".．").lower()


def secenek_eslestir(ham: str, secenekler: dict) -> str | None:
    """Cevap içeriğini şıklarla eşleştirir; yalnızca TEK şık eşleşirse harfini döndürür."""
    ic = kutulu_cevap(ham)
    a = _secenek_normal(ic if ic is not None else ham)
    if not a:
        return None
    fa = _sayiya(a)
    tam, sayisal, onek = [], [], []
    for harf, icerik in secenekler.items():
        b = _secenek_normal(icerik)
        if a == b:
            tam.append(harf)
        elif fa is not None and _sayiya(b) is not None and _sayiya(b) == fa:
            sayisal.append(harf)
        elif fa is not None and re.match(rf"^{re.escape(a)}(?![\d.,/])", b):   # "672" ↔ "672kg"
            onek.append(harf)
    for grup in (tam, sayisal, onek):
        if len(grup) == 1:
            return grup[0]
        if len(grup) > 1:
            return None
    return None


def dogru_mu(tahmin: str | None, kayit: dict) -> bool:
    if tahmin is None:
        return False
    if kayit["cevap_turu"] == "coktan_secmeli":
        return tahmin.upper() == kayit["cevap"].upper()
    a, b = _sayisal_normal(tahmin), _sayisal_normal(kayit["cevap"])
    if a == b:
        return True
    fa, fb = _sayiya(a), _sayiya(b)
    return fa is not None and fb is not None and fa == fb


# ---------------------------------------------------------------- istatistik
def wilson(dogru: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = dogru / n
    payda = 1 + z * z / n
    merkez = (p + z * z / (2 * n)) / payda
    yari = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / payda
    return (max(0.0, merkez - yari), min(1.0, merkez + yari))


def mcnemar_kesin(b: int, c: int) -> float:
    """İki yönlü kesin McNemar p değeri (b: yalnız A doğru, c: yalnız B doğru)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    kuyruk = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * kuyruk)


# ---------------------------------------------------------------- puanlama
def puanla(kayitlar: list[dict], tahminler: list[dict], secenek_eslesme: bool = True) -> dict:
    """Her soru için doğru/yanlış ve özet. Tahmini olmayan soru yanlış sayılır."""
    t = {x["id"]: x for x in tahminler}
    satirlar, konu = [], defaultdict(lambda: [0, 0])
    bos = 0
    for k in kayitlar:
        cikti = t.get(k["id"], {}).get("cikti", "")
        cevap = cevap_cikar(cikti, k["cevap_turu"], k.get("secenekler") if secenek_eslesme else None)
        d = dogru_mu(cevap, k)
        bos += cevap is None
        satirlar.append({"id": k["id"], "konu": k.get("konu"), "tahmin": cevap, "dogru": d})
        konu[k.get("konu")][0] += d
        konu[k.get("konu")][1] += 1
    n = len(satirlar)
    d = sum(s["dogru"] for s in satirlar)
    return {
        "ozet": {"n": n, "dogru": d, "dogruluk": d / n if n else 0.0, "wilson95": wilson(d, n),
                 "cevapsiz": bos, "eksik_tahmin": sum(k["id"] not in t for k in kayitlar)},
        "konu": {kk: {"n": v[1], "dogruluk": v[0] / v[1], "wilson95": wilson(v[0], v[1])}
                 for kk, v in sorted(konu.items(), key=lambda x: str(x[0]))},
        "satirlar": satirlar,
    }


def karsilastir(sonuc_a: dict, sonuc_b: dict) -> dict:
    a = {s["id"]: s["dogru"] for s in sonuc_a["satirlar"]}
    b = {s["id"]: s["dogru"] for s in sonuc_b["satirlar"]}
    ortak = a.keys() & b.keys()
    yalniz_a = sum(a[i] and not b[i] for i in ortak)
    yalniz_b = sum(b[i] and not a[i] for i in ortak)
    return {"n": len(ortak), "yalniz_a": yalniz_a, "yalniz_b": yalniz_b,
            "fark": (sum(b[i] for i in ortak) - sum(a[i] for i in ortak)) / max(1, len(ortak)),
            "mcnemar_p": mcnemar_kesin(yalniz_a, yalniz_b)}


def main():
    ap = argparse.ArgumentParser()
    alt = ap.add_subparsers(dest="komut", required=True)
    p1 = alt.add_parser("puanla")
    p1.add_argument("--veri", required=True)
    p1.add_argument("--tahmin", required=True)
    p1.add_argument("--cikti")
    p2 = alt.add_parser("karsilastir")
    p2.add_argument("--veri", required=True)
    p2.add_argument("--a", required=True)
    p2.add_argument("--b", required=True)
    a = ap.parse_args()
    veri = jsonl_oku(a.veri)
    if a.komut == "puanla":
        s = puanla(veri, jsonl_oku(a.tahmin))
        print(json.dumps({"ozet": s["ozet"], "konu": s["konu"]}, ensure_ascii=False, indent=1))
        if a.cikti:
            with open(a.cikti, "w", encoding="utf-8") as f:
                json.dump(s, f, ensure_ascii=False, indent=1)
    else:
        sa, sb = puanla(veri, jsonl_oku(a.a)), puanla(veri, jsonl_oku(a.b))
        print(json.dumps(karsilastir(sa, sb), ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
