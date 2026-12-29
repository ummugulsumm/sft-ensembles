"""Drive kullanmadan çalışmak için: veriyi her oturumda indirip aynı bölmeyi yeniden üretir.

Bölme tohumla belirlenimli olduğundan kalıcı depolamaya gerek yoktur. Her oturumda
`bolme_parmak_izi` yazdırılır; çalışma dosyasındaki değerle aynı olmalıdır.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
from pathlib import Path

try:
    from . import bolme, veri
except ImportError:  # pragma: no cover
    import bolme
    import veri


def bolme_parmak_izi(s: dict) -> str:
    """Bölmelerin içeriğinden kısa bir özet (id + konu). Aynı bölme → aynı parmak izi."""
    h = hashlib.sha256()
    for ad in ("train", "dev", "test"):
        for k in sorted(s[ad], key=lambda x: x["id"]):
            h.update(f"{ad}|{k['id']}|{k['konu']}\n".encode())
    return h.hexdigest()[:12]


def tal_indir(hedef: str | Path) -> tuple[str, str]:
    from huggingface_hub import snapshot_download  # yalnız Colab'da gerekir
    snapshot_download("math-eval/TAL-SCQ5K", repo_type="dataset", local_dir=str(hedef))
    en = [y for y in glob.glob(f"{hedef}/TAL-SCQ5K-EN/*") if os.path.isfile(y)]
    train = next(y for y in en if "train" in os.path.basename(y).lower())
    test = next(y for y in en if "test" in os.path.basename(y).lower())
    return train, test


def tal_hazirla(calisma: str | Path, konu_seviyesi: int, min_konu: int, dev_orani: float = 0.15,
                tohum: int = 0, birlestir: dict | None = None, test_orani: float = 0.2, **ayarlar) -> dict:
    """ayarlar: bolme.bol'un ek bayrakları (resmi_testi_kullan, tekille, digeri_at, kopya_esigi)."""
    calisma = Path(calisma)
    tr, te = tal_indir(calisma / "ham" / "TAL-SCQ5K")
    kayitlar = list(veri.tal_scq5k(tr, "train")) + list(veri.tal_scq5k(te, "test"))
    s = bolme.bol(kayitlar, konu_seviyesi, min_konu, dev_orani, test_orani, tohum=tohum, birlestir=birlestir, **ayarlar)
    s["parmak_izi"] = bolme_parmak_izi(s)
    s["kaynak_dosyalar"] = [tr, te]
    s["tum_kayitlar"] = kayitlar
    cikti = calisma / "bolme"
    for ad in ("train", "dev", "test"):
        veri.jsonl_yaz(s[ad], cikti / f"{ad}.jsonl")
    (cikti / "uzman_bolmeleri.json").write_text(json.dumps(s["uzman"], ensure_ascii=False, indent=1), encoding="utf-8")
    (cikti / "bolme_raporu.json").write_text(
        json.dumps({**s["rapor"], "parmak_izi": s["parmak_izi"]}, ensure_ascii=False, indent=1), encoding="utf-8")
    return s


def paketle_ve_indir(klasor: str | Path, ad: str) -> str:
    """Bir klasörü zip'leyip tarayıcıya indirir (Colab). Küçük tutulmalı."""
    yol = shutil.make_archive(f"/content/{ad}", "zip", str(klasor))
    try:
        from google.colab import files
        files.download(yol)
    except ImportError:  # pragma: no cover
        pass
    return yol
