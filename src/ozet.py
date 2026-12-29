"""Değerlendirme sonuçlarını toplar: model × konu tablosu, referansa karşı McNemar, kural denetimi."""
from __future__ import annotations

import glob
import json
import os

try:
    from .puanlama import karsilastir
except ImportError:  # pragma: no cover
    from puanlama import karsilastir


def topla(dizin: str) -> dict[str, dict]:
    return {os.path.basename(y)[:-len("_puan.json")]: json.load(open(y, encoding="utf-8"))
            for y in sorted(glob.glob(f"{dizin}/*_puan.json"))}


def _konu_alt(sonuc: dict, konu: str) -> dict:
    return {"satirlar": [s for s in sonuc["satirlar"] if s["konu"] == konu]}


def rapor(sonuclar: dict[str, dict], referans: str, uzman_konu: dict[str, str]) -> dict:
    """uzman_konu: {"uzman_calculation_t0": "Calculation Modules", ...}

    Kural denetimi (ödev: her eğitimde test başarısı artmalı):
      - uzman olmayan eğitilmiş modeller: genel doğrulukta referansı geçmeli
      - uzmanlar: KENDİ konularında referansı geçmeli
    """
    ref = sonuclar[referans]
    tablo, denetim = {}, {}
    for ad, s in sonuclar.items():
        tablo[ad] = {"genel": round(s["ozet"]["dogruluk"], 4), **{k: round(v["dogruluk"], 4) for k, v in s["konu"].items()}}
        if ad == referans or ad.startswith("base") or ad.startswith("talimatli"):
            continue
        if ad in uzman_konu:
            konu = uzman_konu[ad]
            c = karsilastir(_konu_alt(ref, konu), _konu_alt(s, konu))
            denetim[ad] = {"olcut": f"kendi konusu: {konu}", "fark": round(c["fark"], 4),
                           "mcnemar_p": round(c["mcnemar_p"], 4), "artis": c["fark"] > 0}
        else:
            c = karsilastir(ref, s)
            denetim[ad] = {"olcut": "genel", "fark": round(c["fark"], 4),
                           "mcnemar_p": round(c["mcnemar_p"], 4), "artis": c["fark"] > 0}
    return {"referans": referans, "tablo": tablo, "kural_denetimi": denetim}


def tablo_yazdir(r: dict):
    satirlar = r["tablo"]
    konular = sorted({k for v in satirlar.values() for k in v if k != "genel"})
    kisa = {k: k.replace(" Modules", "")[:12] for k in konular}
    print(f"{'model':32s} {'genel':>7s} " + " ".join(f"{kisa[k]:>12s}" for k in konular))
    for ad, v in satirlar.items():
        print(f"{ad:32s} {v['genel']:7.3f} " + " ".join(f"{v.get(k, float('nan')):12.3f}" for k in konular))
    print("\nKural denetimi (referans:", r["referans"], ")")
    for ad, d in r["kural_denetimi"].items():
        print(f"  {'✓' if d['artis'] else '✗'} {ad:32s} {d['olcut']:40s} fark {d['fark']:+.3f}  p={d['mcnemar_p']:.4f}")
