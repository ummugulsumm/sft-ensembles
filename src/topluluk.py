"""Uzman topluluğu analizleri (P-005) — ek üretim gerektirmez, kaydedilmiş *_puan.json dosyalarından hesaplanır.

    python -m src.topluluk --dizin sonuclar/EXP-006 --tum tum_t0

  yonlendirilmis : her soruyu kendi konusunun uzmanı yanıtlar (konu etiketi bilinir varsayılır)
  cogunluk       : 5 uzmanın çoğunluk oyu; cevapsızlar oy vermez, eşitlikte ONCELIK sırasındaki ilk uzman belirler
  en_az_biri     : en az bir uzman doğru (ulaşılabilir üst sınır; gerçek bir sistem değildir)
  konu_disi_ort  : aynı soruları DİĞER konuların uzmanları yanıtlarsa ortalama doğruluk
                   yonlendirilmis − konu_disi_ort = uzmanlaşma kazancı
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.ozet import topla  # noqa: E402
from src.puanlama import karsilastir, wilson  # noqa: E402

# Eşitlik bozma sırası: dev'deki genel doğruluk (EXP-004), test görülmeden sabitlendi.
ONCELIK = ["calculation", "number", "word", "counting", "combinatorics"]


def _slug(konu: str) -> str:
    return re.sub(r"[^a-z]", "", konu.split()[0].lower())


def _uzmanlar(sonuclar: dict) -> dict[str, dict]:
    """{'calculation': {id: satir}, ...}"""
    return {m.group(1): {s["id"]: s for s in v["satirlar"]}
            for ad, v in sonuclar.items() if (m := re.match(r"uzman_([a-z]+)_t\d+$", ad))}


def analiz(sonuclar: dict, tum: str, referans: str = "base_3ornek") -> dict:
    uz = _uzmanlar(sonuclar)
    satirlar = sonuclar[tum]["satirlar"]
    eksik = {_slug(s["konu"]) for s in satirlar} - set(uz)
    if eksik:
        raise ValueError(f"uzman sonucu eksik: {sorted(eksik)}")
    sira = sorted(uz, key=lambda a: ONCELIK.index(a) if a in ONCELIK else len(ONCELIK))
    # Doğru şık, doğru yanıtlayan herhangi bir modelden okunur; hiçbiri bilemediyse oy sonucu zaten yanlıştır.
    yon, cog, biri, disi = [], [], 0, 0.0
    for s in satirlar:
        i, kendi = s["id"], _slug(s["konu"])
        yon.append({"id": i, "konu": s["konu"], "dogru": uz[kendi][i]["dogru"]})
        oylar = Counter(uz[a][i]["tahmin"] for a in sira if uz[a][i]["tahmin"] is not None)
        secilen = None
        if oylar:
            en = max(oylar.values())
            secilen = next(uz[a][i]["tahmin"] for a in sira if oylar.get(uz[a][i]["tahmin"], 0) == en)
        dogru = any(uz[a][i]["dogru"] and uz[a][i]["tahmin"] == secilen for a in sira)
        cog.append({"id": i, "konu": s["konu"], "dogru": dogru})
        biri += any(uz[a][i]["dogru"] for a in sira)
        diger = [uz[a][i]["dogru"] for a in sira if a != kendi]
        disi += sum(diger) / len(diger)
    n = len(satirlar)

    def ozet(sat):
        d = sum(x["dogru"] for x in sat)
        r = {"dogru": d, "n": n, "dogruluk": d / n, "wilson95": wilson(d, n)}
        for ad in (referans, tum):
            if ad in sonuclar:
                r[f"karsi_{ad}"] = karsilastir(sonuclar[ad], {"satirlar": sat})
        return r

    y = ozet(yon)
    tekil = {a: sum(x["dogru"] for x in v.values()) / n for a, v in uz.items()}
    return {"yonlendirilmis": y, "cogunluk": ozet(cog), "en_az_biri": biri / n, "konu_disi_ort": disi / n,
            "uzmanlasma_kazanci": y["dogruluk"] - disi / n, "en_iyi_tek_uzman": max(tekil.items(), key=lambda t: t[1])}


def ornek_oyu(sonuclar: dict, onek: str = "tum_ornek") -> dict:
    """P-006: tek modelden alınan N örneğin çoğunluk oyu (cevapsız oy vermez; eşitlikte ilk örnek belirler)."""
    adlar = sorted(a for a in sonuclar if re.match(re.escape(onek) + r"_s\d+$", a))
    S = [{s["id"]: s for s in sonuclar[a]["satirlar"]} for a in adlar]
    satirlar = []
    for s in sonuclar[adlar[0]]["satirlar"]:
        i = s["id"]
        oylar = Counter(x[i]["tahmin"] for x in S if x[i]["tahmin"] is not None)
        secilen = None
        if oylar:
            en = max(oylar.values())
            secilen = next(x[i]["tahmin"] for x in S if oylar.get(x[i]["tahmin"], 0) == en)
        satirlar.append({"id": i, "konu": s["konu"], "tahmin": secilen,
                         "dogru": any(x[i]["dogru"] and x[i]["tahmin"] == secilen for x in S)})
    d, n = sum(x["dogru"] for x in satirlar), len(satirlar)
    return {"ornek_sayisi": len(adlar), "dogru": d, "n": n, "dogruluk": d / n, "wilson95": wilson(d, n), "satirlar": satirlar}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dizin", required=True)
    ap.add_argument("--tum", default="tum_t0")
    a = ap.parse_args()
    r = analiz(topla(a.dizin), a.tum)
    Path(a.dizin, "topluluk.json").write_text(json.dumps(r, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(r, ensure_ascii=False, indent=1))
