"""Konu belirleme, eğitim/dev/test bölmesi, sızıntı taraması ve uzman bölmeleri.

Kullanım (Colab'da ya da yerelde):
    python src/bolme.py --girdi veri/normal/tal_en.jsonl --cikti veri/bolmeler/tal_en \
        --konu-seviyesi 2 --min-konu 150 --dev-orani 0.17 --tohum 0

Çıktılar:
    train.jsonl, dev.jsonl, test.jsonl     — her kayda "konu" alanı eklenmiş hâlde
    uzman_bolmeleri.json                   — {"konu": {konu: [train id'leri]}, "rastgele": {...}}
    bolme_raporu.json                      — konu × bölme sayıları, elenenler, sızıntı bulguları
"""
from __future__ import annotations

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

try:  # hem paket hem betik olarak çalışsın
    from .veri import jsonl_oku, jsonl_yaz, dogrula, soru_bos_mu
except ImportError:  # pragma: no cover
    from veri import jsonl_oku, jsonl_yaz, dogrula, soru_bos_mu

DIGER = "Diger"


# ---------------------------------------------------------------- konu ataması
def konu_ata(kayitlar: list[dict], seviye: int, min_konu: int, birlestir: dict | None = None) -> dict:
    """Her kayda `konu` alanı yazar. Küçük konular DIGER altında toplanır.

    seviye: konu_yolu içindeki indeks (yol kısaysa son eleman alınır).
    birlestir: {"eski konu": "yeni konu"} elle birleştirme haritası.
    Yalnızca orijinal train bölmesindeki sayılar eşiği belirler (test sızmasın diye).
    """
    birlestir = birlestir or {}

    def ham(k):
        yol = k.get("konu_yolu") or ["Bilinmiyor"]
        ad = yol[min(seviye, len(yol) - 1)]
        return birlestir.get(ad, ad)

    sayim = Counter(ham(k) for k in kayitlar if k.get("orijinal_bolum") != "test")
    buyukler = {ad for ad, n in sayim.items() if n >= min_konu}
    for k in kayitlar:
        ad = ham(k)
        k["konu"] = ad if ad in buyukler else DIGER
    return {"ham_sayim": dict(sayim.most_common()), "tutulan_konular": sorted(buyukler)}


# ---------------------------------------------------------------- yakın kopya taraması
def _normal(metin: str) -> str:
    metin = metin.lower()
    metin = re.sub(r"\s+", " ", metin)
    return re.sub(r"[^\w ]", "", metin)


def _parcalar(metin: str, n: int = 5) -> set[str]:
    m = _normal(metin)
    return {m[i:i + n] for i in range(max(1, len(m) - n + 1))}


def yakin_kopyalar(a: list[dict], b: list[dict], esik: float = 0.8, n: int = 5,
                   seyrek_oran: float = 0.02) -> list[dict]:
    """a ile b arasında karakter n-gram Jaccard benzerliği eşik üstü olan çiftler.

    Aday üretimi yalnız seyrek parçalarla (b'nin en çok %2'sinde geçen) yapılır; Jaccard
    tam kümelerle hesaplanır. a ile b aynı listeyse her çift bir kez ve kendisiyle eşleşmeden döner.
    """
    ayni = a is b
    b_parca = [_parcalar(k["soru"], n) for k in b]
    df = Counter(p for ps in b_parca for p in ps)
    sinir = max(2, int(len(b) * seyrek_oran))
    indeks = defaultdict(list)
    for j, ps in enumerate(b_parca):
        for p in ps:
            if df[p] <= sinir:
                indeks[p].append(j)
    bulgular = []
    for i, k in enumerate(a):
        ps = b_parca[i] if ayni else _parcalar(k["soru"], n)
        seyrek = [p for p in ps if p in indeks]
        if seyrek:
            adaylar = {j for p in seyrek for j in indeks[p]}
        else:  # tamamen sık parçalardan oluşan çok kısa soru: kaba ama güvenli yol
            adaylar = {j for j, q in enumerate(b_parca) if len(ps & q) >= 0.8 * len(ps)}
        for j in adaylar:
            if ayni and j <= i:
                continue
            kes = len(ps & b_parca[j])
            birlesim = len(ps) + len(b_parca[j]) - kes
            jac = kes / birlesim if birlesim else 0.0
            if jac >= esik:
                bulgular.append({"a": k["id"], "b": b[j]["id"], "jaccard": round(jac, 3)})
    return bulgular


def kopyalari_tekille(kayitlar: list[dict], esik: float = 0.8) -> tuple[list[dict], list[list[str]]]:
    """Yakın kopya kümelerini (birleşim-bul) bulur, her kümeden tek temsilci bırakır.

    Temsilci: çözümü olan, sonra en uzun çözümlü, sonra en küçük id. Kümeler raporlanır.
    """
    ebeveyn = {k["id"]: k["id"] for k in kayitlar}

    def bul(x):
        while ebeveyn[x] != x:
            ebeveyn[x] = ebeveyn[ebeveyn[x]]
            x = ebeveyn[x]
        return x

    for c in yakin_kopyalar(kayitlar, kayitlar, esik=esik):
        ra, rb = bul(c["a"]), bul(c["b"])
        if ra != rb:
            ebeveyn[max(ra, rb)] = min(ra, rb)
    kumeler = defaultdict(list)
    for k in kayitlar:
        kumeler[bul(k["id"])].append(k)
    tutulan, coklu = [], []
    for uyeler in kumeler.values():
        uyeler.sort(key=lambda k: (not k.get("cozum"), -len(k.get("cozum") or ""), k["id"]))
        tutulan.append(uyeler[0])
        if len(uyeler) > 1:
            coklu.append([k["id"] for k in uyeler])
    tutulan.sort(key=lambda k: k["id"])
    return tutulan, coklu


# ---------------------------------------------------------------- bölme
def _gruplar(kayitlar: list[dict]) -> dict[str, list[dict]]:
    g = defaultdict(list)
    for k in kayitlar:
        g[k.get("grup_id") or k["id"]].append(k)
    return g


def katmanli_ayir(kayitlar: list[dict], oran: float, rng: random.Random) -> tuple[list, list]:
    """Konuya göre katmanlı, grup korumalı ayırma: (kalan, ayrilan)."""
    konuya_gore = defaultdict(list)
    for gid, uyeler in _gruplar(kayitlar).items():
        konuya_gore[uyeler[0]["konu"]].append(uyeler)
    kalan, ayrilan = [], []
    for konu in sorted(konuya_gore):
        gruplar = konuya_gore[konu]
        rng.shuffle(gruplar)
        hedef = round(sum(len(g) for g in gruplar) * oran)
        sayac = 0
        for g in gruplar:
            if sayac < hedef:
                ayrilan.extend(g)
                sayac += len(g)
            else:
                kalan.extend(g)
    return kalan, ayrilan


def rastgele_uzman_bolmeleri(train: list[dict], konu_bolmeleri: dict[str, list[str]],
                             rng: random.Random) -> dict[str, list[str]]:
    """B-07 kontrolü: konu bölmeleriyle aynı büyüklükte, rastgele atanmış bölmeler."""
    ids = [k["id"] for k in train]
    rng.shuffle(ids)
    sonuc, i = {}, 0
    for j, (konu, uyeler) in enumerate(sorted(konu_bolmeleri.items())):
        sonuc[f"rastgele_{j}"] = ids[i:i + len(uyeler)]
        i += len(uyeler)
    return sonuc


def bol(kayitlar: list[dict], konu_seviyesi: int, min_konu: int, dev_orani: float,
        test_orani: float, tohum: int, gorselleri_cikar: bool = True,
        kopya_esigi: float = 0.8, birlestir: dict | None = None,
        resmi_testi_kullan: bool = False, tekille: bool = True, digeri_at: bool = True) -> dict:
    """Ana bölme işlevi.

    resmi_testi_kullan: kaynağın kendi test bölmesini koru (False → tüm veri havuzlanıp konuya göre
        katmanlı yeniden bölünür; TAL'da resmî test konu dağılımı eğitimden çok farklı olduğu için gerekli).
    tekille: bölmeden ÖNCE yakın kopya kümelerinden tek temsilci bırak (kopyalar iki tarafa düşemez).
    digeri_at: eşik altı küçük konuları ("Diger") tamamen çıkar; uzmanı olmayan konu kalmaz.
    """
    rng = random.Random(tohum)
    rapor = {"girdi": len(kayitlar), "elenen": Counter()}

    temiz = []
    for k in kayitlar:
        if dogrula(k):
            rapor["elenen"]["bicim_hatasi"] += 1
        elif soru_bos_mu(k["soru"]):
            rapor["elenen"]["bos_soru"] += 1
        elif gorselleri_cikar and k.get("gorsel_var"):
            rapor["elenen"]["gorsel"] += 1
        else:
            temiz.append(k)
    if tekille:
        once = len(temiz)
        temiz, kumeler = kopyalari_tekille(temiz, esik=kopya_esigi)
        rapor["elenen"]["yakin_kopya_tekilleme"] = once - len(temiz)
        rapor["kopya_kumeleri_ornek"] = kumeler[:20]
        rapor["kopya_kume_sayisi"] = len(kumeler)
    if not resmi_testi_kullan:
        for k in temiz:
            k["orijinal_bolum_kaynak"] = k.get("orijinal_bolum")
            k["orijinal_bolum"] = None
    rapor["konu"] = konu_ata(temiz, konu_seviyesi, min_konu, birlestir)
    if digeri_at:
        rapor["elenen"]["kucuk_konu_diger"] = sum(k["konu"] == DIGER for k in temiz)
        temiz = [k for k in temiz if k["konu"] != DIGER]

    if resmi_testi_kullan and any(k.get("orijinal_bolum") == "test" for k in temiz):
        test = [k for k in temiz if k.get("orijinal_bolum") == "test"]
        havuz = [k for k in temiz if k.get("orijinal_bolum") != "test"]
    else:
        havuz, test = katmanli_ayir(temiz, test_orani, rng)
    train, dev = katmanli_ayir(havuz, dev_orani, rng)

    # Güvenlik ağı: test/dev sorusuna çok benzeyen eğitim soruları eğitimden çıkarılır
    # (tekilleme açıksa 0 çıkması beklenir).
    kopya = yakin_kopyalar(train, test + dev, esik=kopya_esigi)
    supheli = {c["a"] for c in kopya}
    train = [k for k in train if k["id"] not in supheli]
    rapor["elenen"]["egitim_test_yakin_kopya"] = len(supheli)
    rapor["yakin_kopya_ornekleri"] = kopya[:50]

    konu_bolmeleri = defaultdict(list)
    for k in train:
        konu_bolmeleri[k["konu"]].append(k["id"])
    uzman = {"konu": dict(konu_bolmeleri),
             "rastgele": rastgele_uzman_bolmeleri(train, konu_bolmeleri, rng)}

    tablo = defaultdict(lambda: Counter())
    for ad, parca in (("train", train), ("dev", dev), ("test", test)):
        for k in parca:
            tablo[k["konu"]][ad] += 1
    rapor["konu_x_bolme"] = {k: dict(v) for k, v in sorted(tablo.items())}
    rapor["boyutlar"] = {"train": len(train), "dev": len(dev), "test": len(test)}
    rapor["elenen"] = dict(rapor["elenen"])
    rapor["ayarlar"] = {"konu_seviyesi": konu_seviyesi, "min_konu": min_konu, "dev_orani": dev_orani,
                        "test_orani": test_orani, "tohum": tohum, "gorselleri_cikar": gorselleri_cikar,
                        "kopya_esigi": kopya_esigi, "birlestir": birlestir or {},
                        "resmi_testi_kullan": resmi_testi_kullan, "tekille": tekille, "digeri_at": digeri_at}
    rapor["cozumlu_train"] = dict(Counter(k["konu"] for k in train if k.get("cozum")))
    cogunluk = Counter(k["cevap"] for k in dev).most_common(1)
    rapor["dev_cogunluk_sinifi"] = {"harf": cogunluk[0][0], "oran": round(cogunluk[0][1] / max(1, len(dev)), 3)} if cogunluk else None
    return {"train": train, "dev": dev, "test": test, "uzman": uzman, "rapor": rapor}


def kurallari_denetle(rapor: dict, min_egitim: int = 2000, min_test: int = 500) -> list[str]:
    """Dersin genel kurallarına uygunluk uyarıları."""
    u = []
    if rapor["boyutlar"]["train"] < min_egitim:
        u.append(f"EĞİTİM {rapor['boyutlar']['train']} < {min_egitim} (ders kuralı)")
    if rapor["boyutlar"]["test"] < min_test:
        u.append(f"TEST {rapor['boyutlar']['test']} < {min_test} (ders kuralı)")
    return u


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--girdi", required=True, nargs="+")
    ap.add_argument("--cikti", required=True)
    ap.add_argument("--konu-seviyesi", type=int, default=0)
    ap.add_argument("--min-konu", type=int, default=150)
    ap.add_argument("--dev-orani", type=float, default=0.15)
    ap.add_argument("--test-orani", type=float, default=0.2)
    ap.add_argument("--tohum", type=int, default=0)
    ap.add_argument("--gorselleri-tut", action="store_true")
    ap.add_argument("--birlestir", default=None, help="JSON dosyası: {eski: yeni}")
    a = ap.parse_args()

    kayitlar = [k for g in a.girdi for k in jsonl_oku(g)]
    birlestir = json.loads(Path(a.birlestir).read_text(encoding="utf-8")) if a.birlestir else None
    s = bol(kayitlar, a.konu_seviyesi, a.min_konu, a.dev_orani, a.test_orani, a.tohum,
            gorselleri_cikar=not a.gorselleri_tut, birlestir=birlestir)
    out = Path(a.cikti)
    for ad in ("train", "dev", "test"):
        jsonl_yaz(s[ad], out / f"{ad}.jsonl")
    (out / "uzman_bolmeleri.json").write_text(json.dumps(s["uzman"], ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "bolme_raporu.json").write_text(json.dumps(s["rapor"], ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({"boyutlar": s["rapor"]["boyutlar"], "elenen": s["rapor"]["elenen"],
                      "konu_x_bolme": s["rapor"]["konu_x_bolme"]}, ensure_ascii=False, indent=1))
    for uyari in kurallari_denetle(s["rapor"]):
        print("UYARI:", uyari)


if __name__ == "__main__":
    main()
